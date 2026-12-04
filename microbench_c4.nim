import opencl_wrapper
import std/[monotimes, times, strformat, os]

proc main() =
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

  let srcC = readFile("kernels/tinyllama_phase_c.cl")
  var cSrcC = srcC.cstring
  var srcLenC = csize_t(srcC.len)
  var progC = clCreateProgramWithSource(context, 1, cast[cstringArray](addr cSrcC), addr srcLenC, addr err)
  discard clBuildProgram(progC, 1, addr device, nil, nil, nil)

  let srcB = readFile("kernels/tinyllama_experimental.cl")
  var cSrcB = srcB.cstring
  var srcLenB = csize_t(srcB.len)
  var progB = clCreateProgramWithSource(context, 1, cast[cstringArray](addr cSrcB), addr srcLenB, addr err)
  discard clBuildProgram(progB, 1, addr device, nil, nil, nil)

  echo "================================================================================"
  echo "  MICRO-BENCHMARK ISOLADO NO SILICIO DA RX 6600 (OPERACOES C1, C2, C3, C4)"
  echo "================================================================================"

  # C4 Microbenchmark: ArgMax Sequencial (Fase B) vs ArgMax Paralelo em LDS (Fase C)
  let vocabSize: int32 = 32000
  var logits = newSeq[float32](vocabSize)
  for i in 0 ..< vocabSize: logits[i] = float32(i) * 0.001f
  logits[12345] = 999.0f # Vencedor

  var bLogits = clCreateBuffer(context, CL_MEM_READ_ONLY or CL_MEM_COPY_HOST_PTR, csize_t(vocabSize * 4), addr logits[0], addr err)
  var bTokenB = clCreateBuffer(context, CL_MEM_WRITE_ONLY, 4, nil, addr err)
  var bTokenC = clCreateBuffer(context, CL_MEM_WRITE_ONLY, 4, nil, addr err)

  var kArgMaxB = clCreateKernel(progB, "k_sample_argmax", addr err)
  discard clSetKernelArg(kArgMaxB, 0, csize_t(sizeof(cl_mem)), addr bTokenB)
  discard clSetKernelArg(kArgMaxB, 1, csize_t(sizeof(cl_mem)), addr bLogits)
  var vocabArg = vocabSize
  discard clSetKernelArg(kArgMaxB, 2, csize_t(sizeof(int32)), addr vocabArg)

  var kArgMaxC = clCreateKernel(progC, "k_sample_argmax_parallel", addr err)
  discard clSetKernelArg(kArgMaxC, 0, csize_t(sizeof(cl_mem)), addr bTokenC)
  discard clSetKernelArg(kArgMaxC, 1, csize_t(sizeof(cl_mem)), addr bLogits)
  discard clSetKernelArg(kArgMaxC, 2, csize_t(sizeof(int32)), addr vocabArg)

  var gOne: csize_t = 1
  var g256: csize_t = 256
  var l256: csize_t = 256
  var evB, evC: cl_event

  # Warmup
  discard clEnqueueNDRangeKernel(queue, kArgMaxB, 1, nil, addr gOne, nil, 0, nil, nil)
  discard clEnqueueNDRangeKernel(queue, kArgMaxC, 1, nil, addr g256, addr l256, 0, nil, nil)
  discard clFinish(queue)

  # Medição ArgMax B (sequencial)
  var sumUsB = 0.0
  const REPS = 50
  for _ in 0 ..< REPS:
    discard clEnqueueNDRangeKernel(queue, kArgMaxB, 1, nil, addr gOne, nil, 0, nil, addr evB)
    discard clFinish(queue)
    var s, e: cl_ulong
    discard clGetEventProfilingInfo(evB, CL_PROFILING_COMMAND_START, 8, addr s, nil)
    discard clGetEventProfilingInfo(evB, CL_PROFILING_COMMAND_END, 8, addr e, nil)
    sumUsB += float(e - s) / 1000.0

  # Medição ArgMax C (paralelo LDS)
  var sumUsC = 0.0
  for _ in 0 ..< REPS:
    discard clEnqueueNDRangeKernel(queue, kArgMaxC, 1, nil, addr g256, addr l256, 0, nil, addr evC)
    discard clFinish(queue)
    var s, e: cl_ulong
    discard clGetEventProfilingInfo(evC, CL_PROFILING_COMMAND_START, 8, addr s, nil)
    discard clGetEventProfilingInfo(evC, CL_PROFILING_COMMAND_END, 8, addr e, nil)
    sumUsC += float(e - s) / 1000.0

  let avgUsB = sumUsB / float(REPS)
  let avgUsC = sumUsC / float(REPS)

  var resB, resC: int32
  discard clEnqueueReadBuffer(queue, bTokenB, 1, 0, 4, addr resB, 0, nil, nil)
  discard clEnqueueReadBuffer(queue, bTokenC, 1, 0, 4, addr resC, 0, nil, nil)

  echo fmt"[C4: ArgMax 32k logits]:"
  echo fmt" -> Fase B (Sequencial 1 thread): {avgUsB:.2f} µs | Token={resB}"
  echo fmt" -> Fase C (Paralelo LDS 256 th): {avgUsC:.2f} µs | Token={resC}"
  echo fmt" -> Aceleracao no Silicio:         {avgUsB / avgUsC:.1f}x mais rapido!"
  let passStr = if resB == resC and resC == 12345: "PASS" else: "FAIL"
  echo fmt" -> Equivalencia Matematica:       {passStr}"

main()
