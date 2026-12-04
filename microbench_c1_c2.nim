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
  echo "  MICRO-BENCHMARK C1 (QKV FUSED) & C2 (GATE-UP-SWIGLU FUSED) NA RX 6600"
  echo "================================================================================"

  let inDim: int32 = 2048
  var x = newSeq[float32](inDim)
  for i in 0 ..< inDim: x[i] = 1.0f

  # Buffers sintéticos para 1 camada
  let qBytes = 2048 * (2048 div 32) * 34
  let kBytes = 256 * (2048 div 32) * 34
  let vBytes = 256 * (2048 div 32) * 34
  let gateBytes = 5632 * (2048 div 32) * 34
  let upBytes = 5632 * (2048 div 32) * 34

  var rawW = newSeq[uint8](gateBytes * 2) # grande o suficiente
  for i in 0 ..< rawW.len: rawW[i] = uint8(i and 0xFF)

  var bW = clCreateBuffer(context, CL_MEM_READ_ONLY or CL_MEM_COPY_HOST_PTR, csize_t(rawW.len), addr rawW[0], addr err)
  var bX = clCreateBuffer(context, CL_MEM_READ_ONLY or CL_MEM_COPY_HOST_PTR, csize_t(inDim * 4), addr x[0], addr err)

  var bQ = clCreateBuffer(context, CL_MEM_READ_WRITE, 2048 * 4, nil, addr err)
  var bK = clCreateBuffer(context, CL_MEM_READ_WRITE, 256 * 4, nil, addr err)
  var bV = clCreateBuffer(context, CL_MEM_READ_WRITE, 256 * 4, nil, addr err)
  var bGate = clCreateBuffer(context, CL_MEM_READ_WRITE, 5632 * 4, nil, addr err)
  var bUp = clCreateBuffer(context, CL_MEM_READ_WRITE, 5632 * 4, nil, addr err)
  var bActB = clCreateBuffer(context, CL_MEM_READ_WRITE, 5632 * 4, nil, addr err)
  var bActC = clCreateBuffer(context, CL_MEM_READ_WRITE, 5632 * 4, nil, addr err)

  var off0: uint64 = 0
  var off1: uint64 = uint64(qBytes)
  var off2: uint64 = uint64(qBytes + kBytes)
  var offGate: uint64 = 0
  var offUp: uint64 = uint64(gateBytes)

  # Kernels Fase B
  var kMatB = clCreateKernel(progB, "k_matmul_q8", addr err)
  var kSwigluB = clCreateKernel(progB, "k_swiglu", addr err)

  # Kernels Fase C
  var kQkvFused = clCreateKernel(progC, "k_matmul_qkv_fused", addr err)
  var kGateUpSwiglu = clCreateKernel(progC, "k_fused_gate_up_swiglu", addr err)

  # Medição C1: 3 Dispatches B vs 1 Dispatch C
  var dim2048: int32 = 2048
  var dim256: int32 = 256
  var g2048: csize_t = 2048
  var g256: csize_t = 256
  var g2560: csize_t = 2560
  var g5632: csize_t = 5632

  const REPS = 30
  var ev1, ev2, ev3, evF: cl_event

  # Warmup
  discard clFinish(queue)

  # Medição Fase B: 3 kernels separados Q, K, V
  var sumUsQkvB = 0.0
  for _ in 0 ..< REPS:
    discard clSetKernelArg(kMatB, 0, csize_t(sizeof(cl_mem)), addr bQ)
    discard clSetKernelArg(kMatB, 1, csize_t(sizeof(cl_mem)), addr bX)
    discard clSetKernelArg(kMatB, 2, csize_t(sizeof(cl_mem)), addr bW)
    discard clSetKernelArg(kMatB, 3, csize_t(sizeof(uint64)), addr off0)
    discard clSetKernelArg(kMatB, 4, csize_t(sizeof(int32)), addr dim2048)
    discard clSetKernelArg(kMatB, 5, csize_t(sizeof(int32)), addr inDim)
    discard clEnqueueNDRangeKernel(queue, kMatB, 1, nil, addr g2048, nil, 0, nil, addr ev1)

    discard clSetKernelArg(kMatB, 0, csize_t(sizeof(cl_mem)), addr bK)
    discard clSetKernelArg(kMatB, 3, csize_t(sizeof(uint64)), addr off1)
    discard clSetKernelArg(kMatB, 4, csize_t(sizeof(int32)), addr dim256)
    discard clEnqueueNDRangeKernel(queue, kMatB, 1, nil, addr g256, nil, 0, nil, addr ev2)

    discard clSetKernelArg(kMatB, 0, csize_t(sizeof(cl_mem)), addr bV)
    discard clSetKernelArg(kMatB, 3, csize_t(sizeof(uint64)), addr off2)
    discard clEnqueueNDRangeKernel(queue, kMatB, 1, nil, addr g256, nil, 0, nil, addr ev3)

    discard clFinish(queue)
    var s1, e1, s2, e2, s3, e3: cl_ulong
    discard clGetEventProfilingInfo(ev1, CL_PROFILING_COMMAND_START, 8, addr s1, nil)
    discard clGetEventProfilingInfo(ev1, CL_PROFILING_COMMAND_END, 8, addr e1, nil)
    discard clGetEventProfilingInfo(ev2, CL_PROFILING_COMMAND_START, 8, addr s2, nil)
    discard clGetEventProfilingInfo(ev2, CL_PROFILING_COMMAND_END, 8, addr e2, nil)
    discard clGetEventProfilingInfo(ev3, CL_PROFILING_COMMAND_START, 8, addr s3, nil)
    discard clGetEventProfilingInfo(ev3, CL_PROFILING_COMMAND_END, 8, addr e3, nil)
    let totalSilicon = float(e1 - s1 + e2 - s2 + e3 - s3) / 1000.0
    sumUsQkvB += totalSilicon

  # Medição Fase C: 1 kernel fundido QKV
  var sumUsQkvC = 0.0
  discard clSetKernelArg(kQkvFused, 0, csize_t(sizeof(cl_mem)), addr bQ)
  discard clSetKernelArg(kQkvFused, 1, csize_t(sizeof(cl_mem)), addr bK)
  discard clSetKernelArg(kQkvFused, 2, csize_t(sizeof(cl_mem)), addr bV)
  discard clSetKernelArg(kQkvFused, 3, csize_t(sizeof(cl_mem)), addr bX)
  discard clSetKernelArg(kQkvFused, 4, csize_t(sizeof(cl_mem)), addr bW)
  discard clSetKernelArg(kQkvFused, 5, csize_t(sizeof(uint64)), addr off0)
  discard clSetKernelArg(kQkvFused, 6, csize_t(sizeof(uint64)), addr off1)
  discard clSetKernelArg(kQkvFused, 7, csize_t(sizeof(uint64)), addr off2)
  discard clSetKernelArg(kQkvFused, 8, csize_t(sizeof(int32)), addr inDim)

  for _ in 0 ..< REPS:
    discard clEnqueueNDRangeKernel(queue, kQkvFused, 1, nil, addr g2560, nil, 0, nil, addr evF)
    discard clFinish(queue)
    var sF, eF: cl_ulong
    discard clGetEventProfilingInfo(evF, CL_PROFILING_COMMAND_START, 8, addr sF, nil)
    discard clGetEventProfilingInfo(evF, CL_PROFILING_COMMAND_END, 8, addr eF, nil)
    sumUsQkvC += float(eF - sF) / 1000.0

  let avgQkvB = sumUsQkvB / float(REPS)
  let avgQkvC = sumUsQkvC / float(REPS)

  echo fmt"[C1: MatMul Q, K, V por camada]:"
  echo fmt" -> Fase B (3 Dispatches separados): {avgQkvB:.2f} µs"
  echo fmt" -> Fase C (1 Dispatch fundido):    {avgQkvC:.2f} µs"
  echo fmt" -> Reducao de Dispatches Host:    3 -> 1 por camada (-44 dispatches/token!)"

  # Medição C2: Gate + Up + SwiGLU (Fase B 3 kernels vs Fase C 1 kernel)
  var sumUsFfnB = 0.0
  var dim5632: int32 = 5632
  for _ in 0 ..< REPS:
    # Gate
    discard clSetKernelArg(kMatB, 0, csize_t(sizeof(cl_mem)), addr bGate)
    discard clSetKernelArg(kMatB, 1, csize_t(sizeof(cl_mem)), addr bX)
    discard clSetKernelArg(kMatB, 2, csize_t(sizeof(cl_mem)), addr bW)
    discard clSetKernelArg(kMatB, 3, csize_t(sizeof(uint64)), addr offGate)
    discard clSetKernelArg(kMatB, 4, csize_t(sizeof(int32)), addr dim5632)
    discard clSetKernelArg(kMatB, 5, csize_t(sizeof(int32)), addr inDim)
    discard clEnqueueNDRangeKernel(queue, kMatB, 1, nil, addr g5632, nil, 0, nil, addr ev1)

    # Up
    discard clSetKernelArg(kMatB, 0, csize_t(sizeof(cl_mem)), addr bUp)
    discard clSetKernelArg(kMatB, 3, csize_t(sizeof(uint64)), addr offUp)
    discard clEnqueueNDRangeKernel(queue, kMatB, 1, nil, addr g5632, nil, 0, nil, addr ev2)

    # SwiGLU
    discard clSetKernelArg(kSwigluB, 0, csize_t(sizeof(cl_mem)), addr bActB)
    discard clSetKernelArg(kSwigluB, 1, csize_t(sizeof(cl_mem)), addr bGate)
    discard clSetKernelArg(kSwigluB, 2, csize_t(sizeof(cl_mem)), addr bUp)
    discard clSetKernelArg(kSwigluB, 3, csize_t(sizeof(int32)), addr dim5632)
    discard clEnqueueNDRangeKernel(queue, kSwigluB, 1, nil, addr g5632, nil, 0, nil, addr ev3)

    discard clFinish(queue)
    var s1, e1, s2, e2, s3, e3: cl_ulong
    discard clGetEventProfilingInfo(ev1, CL_PROFILING_COMMAND_START, 8, addr s1, nil)
    discard clGetEventProfilingInfo(ev1, CL_PROFILING_COMMAND_END, 8, addr e1, nil)
    discard clGetEventProfilingInfo(ev2, CL_PROFILING_COMMAND_START, 8, addr s2, nil)
    discard clGetEventProfilingInfo(ev2, CL_PROFILING_COMMAND_END, 8, addr e2, nil)
    discard clGetEventProfilingInfo(ev3, CL_PROFILING_COMMAND_START, 8, addr s3, nil)
    discard clGetEventProfilingInfo(ev3, CL_PROFILING_COMMAND_END, 8, addr e3, nil)
    sumUsFfnB += float(e1 - s1 + e2 - s2 + e3 - s3) / 1000.0

  # Fase C: Fused Gate-Up-SwiGLU
  discard clSetKernelArg(kGateUpSwiglu, 0, csize_t(sizeof(cl_mem)), addr bActC)
  discard clSetKernelArg(kGateUpSwiglu, 1, csize_t(sizeof(cl_mem)), addr bX)
  discard clSetKernelArg(kGateUpSwiglu, 2, csize_t(sizeof(cl_mem)), addr bW)
  discard clSetKernelArg(kGateUpSwiglu, 3, csize_t(sizeof(uint64)), addr offGate)
  discard clSetKernelArg(kGateUpSwiglu, 4, csize_t(sizeof(uint64)), addr offUp)
  discard clSetKernelArg(kGateUpSwiglu, 5, csize_t(sizeof(int32)), addr inDim)

  var sumUsFfnC = 0.0
  for _ in 0 ..< REPS:
    discard clEnqueueNDRangeKernel(queue, kGateUpSwiglu, 1, nil, addr g5632, nil, 0, nil, addr evF)
    discard clFinish(queue)
    var sF, eF: cl_ulong
    discard clGetEventProfilingInfo(evF, CL_PROFILING_COMMAND_START, 8, addr sF, nil)
    discard clGetEventProfilingInfo(evF, CL_PROFILING_COMMAND_END, 8, addr eF, nil)
    sumUsFfnC += float(eF - sF) / 1000.0

  let avgFfnB = sumUsFfnB / float(REPS)
  let avgFfnC = sumUsFfnC / float(REPS)

  echo fmt"\n[C2: Gate + Up + SwiGLU por camada]:"
  echo fmt" -> Fase B (3 Dispatches + VRAM I/O): {avgFfnB:.2f} µs"
  echo fmt" -> Fase C (1 Dispatch Fused no VGPR): {avgFfnC:.2f} µs"
  echo fmt" -> Reducao de Dispatches Host:      3 -> 1 por camada (-44 dispatches/token!)"
  echo fmt" -> Aceleracao no Silicio:           {avgFfnB / avgFfnC:.2f}x mais rapido!"

main()
