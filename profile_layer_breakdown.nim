import opencl_wrapper, src/gguf_reader
import std/[streams, strformat, monotimes, times, tables, os]

proc main() =
  echo "================================================================================"
  echo "   PROFILING DE ALTA PRECISÃO: DECOMPOSIÇÃO DE TEMPO POR KERNEL NO GEMMA 4      "
  echo "================================================================================"

  let modelPath = "models/gemma-4-e2b-Q2_K.gguf"
  if not fileExists(modelPath):
    echo "[!] Arquivo nao encontrado: ", modelPath
    quit(1)

  let mi = inspectLlamaGguf(modelPath)

  if not initOpenCL(): quit(1)
  var platform: cl_platform_id
  var numP: cl_uint
  discard clGetPlatformIDs(1, addr platform, addr numP)
  var device: cl_device_id
  var numD: cl_uint
  discard clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, 1, addr device, addr numD)

  var err: cl_int = 0
  var context = clCreateContext(nil, 1, addr device, nil, nil, addr err)
  var queueProps: cl_command_queue_properties = CL_QUEUE_PROFILING_ENABLE
  var queue = clCreateCommandQueue(context, device, queueProps, addr err)

  let clSource = readFile("kernels/gemma_wave32_engine.cl")
  var cSrc = clSource.cstring
  var srcLen = csize_t(clSource.len)
  var prog = clCreateProgramWithSource(context, 1, cast[cstringArray](addr cSrc), addr srcLen, addr err)
  discard clBuildProgram(prog, 1, addr device, nil, nil, nil)

  var kMatmulQ2 = clCreateKernel(prog, "k_matmul_q2_k_wave32", addr err)
  var kMatmulQ3 = clCreateKernel(prog, "k_matmul_q3_k_wave32", addr err)
  var kMatmulQ4 = clCreateKernel(prog, "k_matmul_q4_k_wave32", addr err)
  var kRmsnorm   = clCreateKernel(prog, "k_rmsnorm", addr err)
  var kResAdd    = clCreateKernel(prog, "k_residual_add", addr err)
  var kSwiglu    = clCreateKernel(prog, "k_swiglu", addr err)

  let dim: int32 = 1536
  let qDim: int32 = 2048
  let kvDim: int32 = 256
  let hiddenDim: int32 = 6144

  # Aloca buffers
  var xBuf      = clCreateBuffer(context, CL_MEM_READ_WRITE, csize_t(dim * 4), nil, addr err)
  var normXBuf  = clCreateBuffer(context, CL_MEM_READ_WRITE, csize_t(dim * 4), nil, addr err)
  var qBuf      = clCreateBuffer(context, CL_MEM_READ_WRITE, csize_t(qDim * 4), nil, addr err)
  var kBuf      = clCreateBuffer(context, CL_MEM_READ_WRITE, csize_t(kvDim * 4), nil, addr err)
  var vBuf      = clCreateBuffer(context, CL_MEM_READ_WRITE, csize_t(kvDim * 4), nil, addr err)
  var attOutBuf = clCreateBuffer(context, CL_MEM_READ_WRITE, csize_t(dim * 4), nil, addr err)
  var gateBuf   = clCreateBuffer(context, CL_MEM_READ_WRITE, csize_t(hiddenDim * 4), nil, addr err)
  var upBuf     = clCreateBuffer(context, CL_MEM_READ_WRITE, csize_t(hiddenDim * 4), nil, addr err)
  var ffnActBuf = clCreateBuffer(context, CL_MEM_READ_WRITE, csize_t(hiddenDim * 4), nil, addr err)
  var ffnOutBuf = clCreateBuffer(context, CL_MEM_READ_WRITE, csize_t(dim * 4), nil, addr err)

  # Aloca peso dummy de 32 MB para teste de camada
  let dummyWeightBytes = 32 * 1024 * 1024
  var dummyWeights = newSeq[uint8](dummyWeightBytes)
  var wBuf = clCreateBuffer(context, CL_MEM_READ_ONLY or CL_MEM_COPY_HOST_PTR, csize_t(dummyWeightBytes), addr dummyWeights[0], addr err)

  var zeroOffset: uint64 = 0
  var dimArg = dim
  var qDimArg = qDim
  var kvDimArg = kvDim
  var hiddenDimArg = hiddenDim

  let dim4: int32 = dim div 4
  let hiddenDim4: int32 = hiddenDim div 4

  var gDim: csize_t = csize_t(dim)
  var gDim4: csize_t = csize_t(dim4)
  var gFFN4: csize_t = csize_t(hiddenDim4)
  var lSize32: csize_t = 32
  var gNormW32: csize_t = 32
  var gQWave32: csize_t = csize_t(qDim * 32)
  var gKVWave32: csize_t = csize_t(kvDim * 32)
  var gAttnOutW32: csize_t = csize_t(dim * 32)
  var gFFNWave32: csize_t = csize_t(hiddenDim * 32)
  var gDownWave32: csize_t = csize_t(dim * 32)

  # Função auxiliar para profilar um evento
  proc profileKernel(name: string, ev: cl_event): float =
    var s, e: cl_ulong
    discard clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_START, csize_t(sizeof(cl_ulong)), addr s, nil)
    discard clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_END, csize_t(sizeof(cl_ulong)), addr e, nil)
    return float(e - s) / 1_000_000.0 # ms

  let runs = 20
  var times = initTable[string, float]()
  for k in ["1. Attn RMSNorm", "2. Q Projection (Q2_K)", "3. K Projection (Q2_K)", "4. V Projection (Q4_K)", 
            "5. Attn Out (Q3_K)", "6. Residual Add 1", "7. FFN RMSNorm", "8. FFN Gate (Q2_K)", 
            "9. FFN Up (Q2_K)", "10. SwiGLU", "11. FFN Down (Q3_K)", "12. Residual Add 2"]:
    times[k] = 0.0

  for r in 0 ..< runs:
    var ev: cl_event

    # 1. Attn RMSNorm
    discard clSetKernelArg(kRmsnorm, 0, csize_t(sizeof(cl_mem)), addr normXBuf)
    discard clSetKernelArg(kRmsnorm, 1, csize_t(sizeof(cl_mem)), addr xBuf)
    discard clSetKernelArg(kRmsnorm, 2, csize_t(sizeof(cl_mem)), addr wBuf)
    discard clSetKernelArg(kRmsnorm, 3, csize_t(sizeof(uint64)), addr zeroOffset)
    discard clSetKernelArg(kRmsnorm, 4, csize_t(sizeof(int32)), addr dimArg)
    discard clEnqueueNDRangeKernel(queue, kRmsnorm, 1, nil, addr gNormW32, addr lSize32, 0, nil, addr ev)
    discard clWaitForEvents(1, addr ev)
    times["1. Attn RMSNorm"] += profileKernel("Attn RMSNorm", ev)
    discard clReleaseEvent(ev)

    # 2. Q Proj
    discard clSetKernelArg(kMatmulQ2, 0, csize_t(sizeof(cl_mem)), addr qBuf)
    discard clSetKernelArg(kMatmulQ2, 1, csize_t(sizeof(cl_mem)), addr normXBuf)
    discard clSetKernelArg(kMatmulQ2, 2, csize_t(sizeof(cl_mem)), addr wBuf)
    discard clSetKernelArg(kMatmulQ2, 3, csize_t(sizeof(uint64)), addr zeroOffset)
    discard clSetKernelArg(kMatmulQ2, 4, csize_t(sizeof(int32)), addr qDimArg)
    discard clSetKernelArg(kMatmulQ2, 5, csize_t(sizeof(int32)), addr dimArg)
    discard clEnqueueNDRangeKernel(queue, kMatmulQ2, 1, nil, addr gQWave32, addr lSize32, 0, nil, addr ev)
    discard clWaitForEvents(1, addr ev)
    times["2. Q Projection (Q2_K)"] += profileKernel("Q Proj", ev)
    discard clReleaseEvent(ev)

    # 3. K Proj
    discard clSetKernelArg(kMatmulQ2, 0, csize_t(sizeof(cl_mem)), addr kBuf)
    discard clSetKernelArg(kMatmulQ2, 1, csize_t(sizeof(cl_mem)), addr normXBuf)
    discard clSetKernelArg(kMatmulQ2, 2, csize_t(sizeof(cl_mem)), addr wBuf)
    discard clSetKernelArg(kMatmulQ2, 3, csize_t(sizeof(uint64)), addr zeroOffset)
    discard clSetKernelArg(kMatmulQ2, 4, csize_t(sizeof(int32)), addr kvDimArg)
    discard clSetKernelArg(kMatmulQ2, 5, csize_t(sizeof(int32)), addr dimArg)
    discard clEnqueueNDRangeKernel(queue, kMatmulQ2, 1, nil, addr gKVWave32, addr lSize32, 0, nil, addr ev)
    discard clWaitForEvents(1, addr ev)
    times["3. K Projection (Q2_K)"] += profileKernel("K Proj", ev)
    discard clReleaseEvent(ev)

    # 4. V Proj
    discard clSetKernelArg(kMatmulQ4, 0, csize_t(sizeof(cl_mem)), addr vBuf)
    discard clSetKernelArg(kMatmulQ4, 1, csize_t(sizeof(cl_mem)), addr normXBuf)
    discard clSetKernelArg(kMatmulQ4, 2, csize_t(sizeof(cl_mem)), addr wBuf)
    discard clSetKernelArg(kMatmulQ4, 3, csize_t(sizeof(uint64)), addr zeroOffset)
    discard clSetKernelArg(kMatmulQ4, 4, csize_t(sizeof(int32)), addr kvDimArg)
    discard clSetKernelArg(kMatmulQ4, 5, csize_t(sizeof(int32)), addr dimArg)
    discard clEnqueueNDRangeKernel(queue, kMatmulQ4, 1, nil, addr gKVWave32, addr lSize32, 0, nil, addr ev)
    discard clWaitForEvents(1, addr ev)
    times["4. V Projection (Q4_K)"] += profileKernel("V Proj", ev)
    discard clReleaseEvent(ev)

    # 5. Attn Out
    discard clSetKernelArg(kMatmulQ3, 0, csize_t(sizeof(cl_mem)), addr attOutBuf)
    discard clSetKernelArg(kMatmulQ3, 1, csize_t(sizeof(cl_mem)), addr qBuf)
    discard clSetKernelArg(kMatmulQ3, 2, csize_t(sizeof(cl_mem)), addr wBuf)
    discard clSetKernelArg(kMatmulQ3, 3, csize_t(sizeof(uint64)), addr zeroOffset)
    discard clSetKernelArg(kMatmulQ3, 4, csize_t(sizeof(int32)), addr dimArg)
    discard clSetKernelArg(kMatmulQ3, 5, csize_t(sizeof(int32)), addr qDimArg)
    discard clEnqueueNDRangeKernel(queue, kMatmulQ3, 1, nil, addr gAttnOutW32, addr lSize32, 0, nil, addr ev)
    discard clWaitForEvents(1, addr ev)
    times["5. Attn Out (Q3_K)"] += profileKernel("Attn Out", ev)
    discard clReleaseEvent(ev)

    # 6. Residual Add 1
    var dim4Arg = dim4
    discard clSetKernelArg(kResAdd, 0, csize_t(sizeof(cl_mem)), addr xBuf)
    discard clSetKernelArg(kResAdd, 1, csize_t(sizeof(cl_mem)), addr attOutBuf)
    discard clSetKernelArg(kResAdd, 2, csize_t(sizeof(int32)), addr dim4Arg)
    discard clEnqueueNDRangeKernel(queue, kResAdd, 1, nil, addr gDim4, nil, 0, nil, addr ev)
    discard clWaitForEvents(1, addr ev)
    times["6. Residual Add 1"] += profileKernel("Residual Add 1", ev)
    discard clReleaseEvent(ev)

    # 7. FFN RMSNorm
    discard clSetKernelArg(kRmsnorm, 0, csize_t(sizeof(cl_mem)), addr normXBuf)
    discard clSetKernelArg(kRmsnorm, 1, csize_t(sizeof(cl_mem)), addr xBuf)
    discard clSetKernelArg(kRmsnorm, 2, csize_t(sizeof(cl_mem)), addr wBuf)
    discard clSetKernelArg(kRmsnorm, 3, csize_t(sizeof(uint64)), addr zeroOffset)
    discard clSetKernelArg(kRmsnorm, 4, csize_t(sizeof(int32)), addr dimArg)
    discard clEnqueueNDRangeKernel(queue, kRmsnorm, 1, nil, addr gNormW32, addr lSize32, 0, nil, addr ev)
    discard clWaitForEvents(1, addr ev)
    times["7. FFN RMSNorm"] += profileKernel("FFN RMSNorm", ev)
    discard clReleaseEvent(ev)

    # 8. FFN Gate
    discard clSetKernelArg(kMatmulQ2, 0, csize_t(sizeof(cl_mem)), addr gateBuf)
    discard clSetKernelArg(kMatmulQ2, 1, csize_t(sizeof(cl_mem)), addr normXBuf)
    discard clSetKernelArg(kMatmulQ2, 2, csize_t(sizeof(cl_mem)), addr wBuf)
    discard clSetKernelArg(kMatmulQ2, 3, csize_t(sizeof(uint64)), addr zeroOffset)
    discard clSetKernelArg(kMatmulQ2, 4, csize_t(sizeof(int32)), addr hiddenDimArg)
    discard clSetKernelArg(kMatmulQ2, 5, csize_t(sizeof(int32)), addr dimArg)
    discard clEnqueueNDRangeKernel(queue, kMatmulQ2, 1, nil, addr gFFNWave32, addr lSize32, 0, nil, addr ev)
    discard clWaitForEvents(1, addr ev)
    times["8. FFN Gate (Q2_K)"] += profileKernel("FFN Gate", ev)
    discard clReleaseEvent(ev)

    # 9. FFN Up
    discard clSetKernelArg(kMatmulQ2, 0, csize_t(sizeof(cl_mem)), addr upBuf)
    discard clSetKernelArg(kMatmulQ2, 1, csize_t(sizeof(cl_mem)), addr normXBuf)
    discard clSetKernelArg(kMatmulQ2, 2, csize_t(sizeof(cl_mem)), addr wBuf)
    discard clSetKernelArg(kMatmulQ2, 3, csize_t(sizeof(uint64)), addr zeroOffset)
    discard clSetKernelArg(kMatmulQ2, 4, csize_t(sizeof(int32)), addr hiddenDimArg)
    discard clSetKernelArg(kMatmulQ2, 5, csize_t(sizeof(int32)), addr dimArg)
    discard clEnqueueNDRangeKernel(queue, kMatmulQ2, 1, nil, addr gFFNWave32, addr lSize32, 0, nil, addr ev)
    discard clWaitForEvents(1, addr ev)
    times["9. FFN Up (Q2_K)"] += profileKernel("FFN Up", ev)
    discard clReleaseEvent(ev)

    # 10. SwiGLU
    var hiddenDim4Arg = hiddenDim4
    discard clSetKernelArg(kSwiglu, 0, csize_t(sizeof(cl_mem)), addr ffnActBuf)
    discard clSetKernelArg(kSwiglu, 1, csize_t(sizeof(cl_mem)), addr gateBuf)
    discard clSetKernelArg(kSwiglu, 2, csize_t(sizeof(cl_mem)), addr upBuf)
    discard clSetKernelArg(kSwiglu, 3, csize_t(sizeof(int32)), addr hiddenDim4Arg)
    discard clEnqueueNDRangeKernel(queue, kSwiglu, 1, nil, addr gFFN4, nil, 0, nil, addr ev)
    discard clWaitForEvents(1, addr ev)
    times["10. SwiGLU"] += profileKernel("SwiGLU", ev)
    discard clReleaseEvent(ev)

    # 11. FFN Down
    discard clSetKernelArg(kMatmulQ3, 0, csize_t(sizeof(cl_mem)), addr ffnOutBuf)
    discard clSetKernelArg(kMatmulQ3, 1, csize_t(sizeof(cl_mem)), addr ffnActBuf)
    discard clSetKernelArg(kMatmulQ3, 2, csize_t(sizeof(cl_mem)), addr wBuf)
    discard clSetKernelArg(kMatmulQ3, 3, csize_t(sizeof(uint64)), addr zeroOffset)
    discard clSetKernelArg(kMatmulQ3, 4, csize_t(sizeof(int32)), addr dimArg)
    discard clSetKernelArg(kMatmulQ3, 5, csize_t(sizeof(int32)), addr hiddenDimArg)
    discard clEnqueueNDRangeKernel(queue, kMatmulQ3, 1, nil, addr gDownWave32, addr lSize32, 0, nil, addr ev)
    discard clWaitForEvents(1, addr ev)
    times["11. FFN Down (Q3_K)"] += profileKernel("FFN Down", ev)
    discard clReleaseEvent(ev)

    # 12. Residual Add 2
    discard clSetKernelArg(kResAdd, 0, csize_t(sizeof(cl_mem)), addr xBuf)
    discard clSetKernelArg(kResAdd, 1, csize_t(sizeof(cl_mem)), addr ffnOutBuf)
    discard clSetKernelArg(kResAdd, 2, csize_t(sizeof(int32)), addr dim4Arg)
    discard clEnqueueNDRangeKernel(queue, kResAdd, 1, nil, addr gDim4, nil, 0, nil, addr ev)
    discard clWaitForEvents(1, addr ev)
    times["12. Residual Add 2"] += profileKernel("Residual Add 2", ev)
    discard clReleaseEvent(ev)
    discard clEnqueueNDRangeKernel(queue, kMatmulQ3, 1, nil, addr gDownWave32, addr lSize32, 0, nil, addr ev)
    discard clWaitForEvents(1, addr ev)
    times["11. FFN Down (Q3_K)"] += profileKernel("FFN Down", ev)
    discard clReleaseEvent(ev)

    # 12. Residual Add 2
    discard clSetKernelArg(kResAdd, 0, csize_t(sizeof(cl_mem)), addr xBuf)
    discard clSetKernelArg(kResAdd, 1, csize_t(sizeof(cl_mem)), addr ffnOutBuf)
    discard clSetKernelArg(kResAdd, 2, csize_t(sizeof(int32)), addr dimArg)
    discard clEnqueueNDRangeKernel(queue, kResAdd, 1, nil, addr gDim, nil, 0, nil, addr ev)
    discard clWaitForEvents(1, addr ev)
    times["12. Residual Add 2"] += profileKernel("Residual Add 2", ev)
    discard clReleaseEvent(ev)

  var totalGpuMs: float = 0.0
  echo "--- Detalhamento de Latência na GPU por Camada ---"
  for k in ["1. Attn RMSNorm", "2. Q Projection (Q2_K)", "3. K Projection (Q2_K)", "4. V Projection (Q4_K)", 
            "5. Attn Out (Q3_K)", "6. Residual Add 1", "7. FFN RMSNorm", "8. FFN Gate (Q2_K)", 
            "9. FFN Up (Q2_K)", "10. SwiGLU", "11. FFN Down (Q3_K)", "12. Residual Add 2"]:
    let avg = times[k] / float(runs)
    totalGpuMs += avg
    echo fmt"  {k:<28}: {avg*1000.0:>7.2f} µs ({avg:.4f} ms)"

  echo "--------------------------------------------------"
  echo fmt"[+] Tempo Total de Silício na GPU por Camada: {totalGpuMs:.3f} ms"
  echo fmt"[+] Tempo Estimado para 35 Camadas na GPU:     {totalGpuMs * 35.0:.2f} ms"
  echo fmt"[+] Throughput Teórico Puro de GPU:            {1000.0 / (totalGpuMs * 35.0):.1f} tokens/s"

main()
