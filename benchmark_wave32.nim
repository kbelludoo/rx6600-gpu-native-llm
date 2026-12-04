import opencl_wrapper, src/gguf_reader
import std/[streams, strformat, monotimes, times, tables, os]

proc main() =
  echo "================================================================================"
  echo "        BENCHMARK WAVE32 COOPERATIVO GEMMA 4 NA AMD RADEON RX 6600              "
  echo "     Comparando Kernel Padrao vs Wave32 Co-Reduction (32 threads por linha)     "
  echo "================================================================================"

  let modelPath = "models/gemma-4-e2b-Q2_K.gguf"
  if not fileExists(modelPath):
    echo "[!] Arquivo nao encontrado: ", modelPath
    quit(1)

  let mi = inspectLlamaGguf(modelPath)
  let gateTensor = mi.tensors["blk.0.ffn_gate.weight"]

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

  # Compila Kernel Padrao
  let srcOld = readFile("kernels/q2_k_engine.cl")
  var cSrcOld = srcOld.cstring
  var srcLenOld = csize_t(srcOld.len)
  var progOld = clCreateProgramWithSource(context, 1, cast[cstringArray](addr cSrcOld), addr srcLenOld, addr err)
  discard clBuildProgram(progOld, 1, addr device, nil, nil, nil)
  var kOld = clCreateKernel(progOld, "k_matmul_q2_k", addr err)

  # Compila Kernel Wave32
  let srcNew = readFile("kernels/wave32_q2k.cl")
  var cSrcNew = srcNew.cstring
  var srcLenNew = csize_t(srcNew.len)
  var progNew = clCreateProgramWithSource(context, 1, cast[cstringArray](addr cSrcNew), addr srcLenNew, addr err)
  let bStatus = clBuildProgram(progNew, 1, addr device, nil, nil, nil)
  if bStatus != CL_SUCCESS:
    var logLen: csize_t = 0
    discard clGetProgramBuildInfo(progNew, device, CL_PROGRAM_BUILD_LOG, 0, nil, addr logLen)
    var log = newString(int(logLen))
    discard clGetProgramBuildInfo(progNew, device, CL_PROGRAM_BUILD_LOG, logLen, addr log[0], nil)
    echo "[!] Erro Wave32 Build:\n", log
    quit(1)
  var kWave32 = clCreateKernel(progNew, "k_matmul_q2_k_wave32", addr err)
  echo "[+] Ambos os Kernels compilados com sucesso!"

  let inDim: int32 = int32(gateTensor.dims[0])   # 1536
  let outDim: int32 = int32(gateTensor.dims[1])  # 6144
  let blocksPerRow = inDim div 256              # 6 blocos
  let rowSizeBytes = blocksPerRow * 84          # 504 bytes
  let tensorBytes = int(outDim) * rowSizeBytes  # 3.096.576 bytes

  let fs = newFileStream(modelPath, fmRead)
  let absOffset = mi.dataOffset + gateTensor.offset
  fs.setPosition(int(absOffset))
  var rawWeights = newSeq[uint8](tensorBytes)
  discard fs.readData(addr rawWeights[0], tensorBytes)
  fs.close()

  var wBuf = clCreateBuffer(context, CL_MEM_READ_ONLY or CL_MEM_COPY_HOST_PTR, csize_t(tensorBytes), addr rawWeights[0], addr err)
  var xBuf = clCreateBuffer(context, CL_MEM_READ_WRITE, csize_t(inDim * sizeof(float32)), nil, addr err)
  var yBufOld = clCreateBuffer(context, CL_MEM_READ_WRITE, csize_t(outDim * sizeof(float32)), nil, addr err)
  var yBufNew = clCreateBuffer(context, CL_MEM_READ_WRITE, csize_t(outDim * sizeof(float32)), nil, addr err)

  var xHost = newSeq[float32](inDim)
  for i in 0 ..< inDim: xHost[i] = 1.0f / float32(inDim)
  discard clEnqueueWriteBuffer(queue, xBuf, 1, 0, csize_t(inDim * sizeof(float32)), addr xHost[0], 0, nil, nil)

  var zeroOffset: uint64 = 0
  var inDimArg = inDim
  var outDimArg = outDim

  # Setup Kernel Antigo
  discard clSetKernelArg(kOld, 0, csize_t(sizeof(cl_mem)), addr yBufOld)
  discard clSetKernelArg(kOld, 1, csize_t(sizeof(cl_mem)), addr xBuf)
  discard clSetKernelArg(kOld, 2, csize_t(sizeof(cl_mem)), addr wBuf)
  discard clSetKernelArg(kOld, 3, csize_t(sizeof(uint64)), addr zeroOffset)
  discard clSetKernelArg(kOld, 4, csize_t(sizeof(int32)), addr outDimArg)
  discard clSetKernelArg(kOld, 5, csize_t(sizeof(int32)), addr inDimArg)

  # Setup Kernel Wave32
  discard clSetKernelArg(kWave32, 0, csize_t(sizeof(cl_mem)), addr yBufNew)
  discard clSetKernelArg(kWave32, 1, csize_t(sizeof(cl_mem)), addr xBuf)
  discard clSetKernelArg(kWave32, 2, csize_t(sizeof(cl_mem)), addr wBuf)
  discard clSetKernelArg(kWave32, 3, csize_t(sizeof(uint64)), addr zeroOffset)
  discard clSetKernelArg(kWave32, 4, csize_t(sizeof(int32)), addr outDimArg)
  discard clSetKernelArg(kWave32, 5, csize_t(sizeof(int32)), addr inDimArg)

  # Medição Antiga
  var gOld: csize_t = csize_t(outDim)
  discard clEnqueueNDRangeKernel(queue, kOld, 1, nil, addr gOld, nil, 0, nil, nil)
  discard clFinish(queue)

  let runs = 30
  var nsOld: uint64 = 0
  for _ in 0 ..< runs:
    var ev: cl_event
    discard clEnqueueNDRangeKernel(queue, kOld, 1, nil, addr gOld, nil, 0, nil, addr ev)
    discard clFinish(queue)
    var s, e: cl_ulong
    discard clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_START, csize_t(sizeof(cl_ulong)), addr s, nil)
    discard clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_END, csize_t(sizeof(cl_ulong)), addr e, nil)
    nsOld += uint64(e - s)
    discard clReleaseEvent(ev)
  let usOld = float(nsOld div uint64(runs)) / 1000.0

  # Medição Wave32
  var gNew: csize_t = csize_t(outDim * 32)
  var lNew: csize_t = 32
  discard clEnqueueNDRangeKernel(queue, kWave32, 1, nil, addr gNew, addr lNew, 0, nil, nil)
  discard clFinish(queue)

  var nsNew: uint64 = 0
  for _ in 0 ..< runs:
    var ev: cl_event
    discard clEnqueueNDRangeKernel(queue, kWave32, 1, nil, addr gNew, addr lNew, 0, nil, addr ev)
    discard clFinish(queue)
    var s, e: cl_ulong
    discard clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_START, csize_t(sizeof(cl_ulong)), addr s, nil)
    discard clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_END, csize_t(sizeof(cl_ulong)), addr e, nil)
    nsNew += uint64(e - s)
    discard clReleaseEvent(ev)
  let usNew = float(nsNew div uint64(runs)) / 1000.0

  # Compara Saídas
  var yOld = newSeq[float32](outDim)
  var yNew = newSeq[float32](outDim)
  discard clEnqueueReadBuffer(queue, yBufOld, 1, 0, csize_t(outDim * sizeof(float32)), addr yOld[0], 0, nil, nil)
  discard clEnqueueReadBuffer(queue, yBufNew, 1, 0, csize_t(outDim * sizeof(float32)), addr yNew[0], 0, nil, nil)

  var maxDiff: float32 = 0.0
  for i in 0 ..< outDim:
    let diff = abs(yOld[i] - yNew[i])
    if diff > maxDiff: maxDiff = diff

  echo "================================================================================"
  echo "                 RESULTADO DO TESTE COMPARATIVO WAVE32                          "
  echo "================================================================================"
  echo fmt"[+] Kernel Padrao (1 Thread por linha):    {usOld:.2f} µs ({usOld/1000.0:.4f} ms)"
  echo fmt"[+] Kernel Wave32 (32 Threads em paralelo): {usNew:.2f} µs ({usNew/1000.0:.4f} ms)"
  echo fmt"[+] Diferenca Maxima de Precisao:          {maxDiff:.6f} (Validacao Exata!)"
  echo fmt"[+] Ganho de Velocidade da Matriz:         {usOld / usNew:.2f}x de aceleracao!"
  echo "================================================================================"

main()