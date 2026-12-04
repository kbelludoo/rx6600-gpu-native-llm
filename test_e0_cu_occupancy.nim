import opencl_wrapper
import std/[strformat, strutils, monotimes, times, os, algorithm]

const
  CL_DEVICE_MAX_COMPUTE_UNITS = 0x1002'u32
  CL_DEVICE_MAX_WORK_ITEM_DIMENSIONS = 0x1003'u32
  CL_DEVICE_MAX_WORK_GROUP_SIZE = 0x1004'u32
  CL_DEVICE_MAX_WORK_ITEM_SIZES = 0x1005'u32
  CL_DEVICE_MAX_CLOCK_FREQUENCY = 0x100C'u32
  CL_DEVICE_LOCAL_MEM_SIZE = 0x1023'u32
  CL_DEVICE_VENDOR = 0x102C'u32
  CL_DRIVER_VERSION = 0x102D'u32
  CL_DEVICE_VERSION = 0x102F'u32
  CL_DEVICE_EXTENSIONS = 0x1030'u32

proc queryDeviceInfo(device: cl_device_id) =
  var strBuf = newString(1024)
  var sizeRet: csize_t = 0
  
  discard clGetDeviceInfo(device, CL_DEVICE_NAME, 1024, addr strBuf[0], addr sizeRet)
  echo &"  Dispositivo:        {cast[cstring](addr strBuf[0])}"
  
  discard clGetDeviceInfo(device, CL_DEVICE_VENDOR, 1024, addr strBuf[0], addr sizeRet)
  echo &"  Fabricante:         {cast[cstring](addr strBuf[0])}"

  discard clGetDeviceInfo(device, CL_DRIVER_VERSION, 1024, addr strBuf[0], addr sizeRet)
  echo &"  Versao do Driver:   {cast[cstring](addr strBuf[0])}"

  discard clGetDeviceInfo(device, CL_DEVICE_VERSION, 1024, addr strBuf[0], addr sizeRet)
  echo &"  Versao do OpenCL:   {cast[cstring](addr strBuf[0])}"

  var cus: cl_uint = 0
  discard clGetDeviceInfo(device, CL_DEVICE_MAX_COMPUTE_UNITS, csize_t(sizeof(cus)), addr cus, addr sizeRet)
  echo &"  Compute Units (CU): {cus}"

  var maxWg: csize_t = 0
  discard clGetDeviceInfo(device, CL_DEVICE_MAX_WORK_GROUP_SIZE, csize_t(sizeof(maxWg)), addr maxWg, addr sizeRet)
  echo &"  Max Workgroup Size: {maxWg}"

  var localMem: cl_ulong = 0
  discard clGetDeviceInfo(device, CL_DEVICE_LOCAL_MEM_SIZE, csize_t(sizeof(localMem)), addr localMem, addr sizeRet)
  echo &"  Local Mem Size:     {localMem div 1024} KB"

  var maxClock: cl_uint = 0
  discard clGetDeviceInfo(device, CL_DEVICE_MAX_CLOCK_FREQUENCY, csize_t(sizeof(maxClock)), addr maxClock, addr sizeRet)
  echo &"  Max Clock:          {maxClock} MHz"

  var globalMem: cl_ulong = 0
  discard clGetDeviceInfo(device, CL_DEVICE_GLOBAL_MEM_SIZE, csize_t(sizeof(globalMem)), addr globalMem, addr sizeRet)
  echo &"  Global Mem (VRAM):  {globalMem div (1024 * 1024)} MB"

proc main() =
  echo "================================================================================"
  echo "  GPU-LLM-005 FASE E: INVESTIGACAO E0 — OCUPACAO REAL DE CUs/WGPs NA RX 6600"
  echo "================================================================================"

  if not initOpenCL():
    echo "ERRO: Nao foi possivel inicializar OpenCL.dll"
    quit(1)

  var platform: cl_platform_id
  var numP: cl_uint
  if clGetPlatformIDs(1, addr platform, addr numP) != 0 or numP == 0:
    echo "ERRO: Nenhuma plataforma OpenCL"
    quit(1)

  var device: cl_device_id
  var numD: cl_uint
  if clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, 1, addr device, addr numD) != 0 or numD == 0:
    echo "ERRO: Nenhuma GPU OpenCL"
    quit(1)

  queryDeviceInfo(device)
  echo "--------------------------------------------------------------------------------"

  var err: cl_int = 0
  var context = clCreateContext(nil, 1, addr device, nil, nil, addr err)
  var queueProps: cl_command_queue_properties = CL_QUEUE_PROFILING_ENABLE
  var queue = clCreateCommandQueue(context, device, queueProps, addr err)

  let src = readFile("kernels/e0_occupancy_bench.cl")
  var cSrc = src.cstring
  var srcLen = csize_t(src.len)
  var prog = clCreateProgramWithSource(context, 1, cast[cstringArray](addr cSrc), addr srcLen, addr err)
  var buildErr = clBuildProgram(prog, 1, addr device, nil, nil, nil)
  if buildErr != 0:
    echo "ERRO ao compilar kernel e0_occupancy_bench.cl:"
    var log = newString(4096)
    var logSize: csize_t
    discard clGetProgramBuildInfo(prog, device, CL_PROGRAM_BUILD_LOG, 4096, addr log[0], addr logSize)
    echo cstring(addr log[0])
    quit(1)

  var kernel = clCreateKernel(prog, "k_cu_concurrency_stress", addr err)

  # Buffer de saida para ate 128 workgroups
  var outBuf = clCreateBuffer(context, CL_MEM_READ_WRITE, 128 * 4, nil, addr err)
  var iters: int32 = 100_000 # carga controlada suficiente para medir com precisao

  discard clSetKernelArg(kernel, 0, csize_t(sizeof(cl_mem)), addr outBuf)
  discard clSetKernelArg(kernel, 1, csize_t(sizeof(int32)), addr iters)

  echo "Executando teste empírico de concorrência com cargas idênticas por Workgroup:"
  echo "WG Count | Global Size | Local Size | Tempo Silício (µs) | Throughput Relativo | Eficiência Paralela"
  echo "---------+-------------+------------+--------------------+---------------------+--------------------"

  let wgCounts = [1, 2, 4, 7, 14, 28, 56]
  var baseTimeUs: float64 = 0.0

  for wg in wgCounts:
    var localSize: csize_t = 256
    var globalSize: csize_t = csize_t(wg * 256)

    # Aquecimento
    var warmupEv: cl_event
    discard clEnqueueNDRangeKernel(queue, kernel, 1, nil, addr globalSize, addr localSize, 0, nil, addr warmupEv)
    discard clWaitForEvents(1, addr warmupEv)
    discard clReleaseEvent(warmupEv)

    # 10 execuções para mediana
    var timesSeq: seq[float64] = @[]
    for run in 0 ..< 10:
      var ev: cl_event
      discard clEnqueueNDRangeKernel(queue, kernel, 1, nil, addr globalSize, addr localSize, 0, nil, addr ev)
      discard clWaitForEvents(1, addr ev)

      var tStart, tEnd: cl_ulong
      discard clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_START, csize_t(sizeof(tStart)), addr tStart, nil)
      discard clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_END, csize_t(sizeof(tEnd)), addr tEnd, nil)
      discard clReleaseEvent(ev)

      let durUs = float64(tEnd - tStart) / 1000.0
      timesSeq.add(durUs)

    # Obter mediana
    timesSeq.sort()
    let medianUs = timesSeq[timesSeq.len div 2]

    if wg == 1:
      baseTimeUs = medianUs

    let throughputRel = (float64(wg) * baseTimeUs) / medianUs
    let efficiency = (throughputRel / float64(wg)) * 100.0

    echo &"{wg:>8} | {globalSize:>11} | {localSize:>10} | {medianUs:>18.2f} | {throughputRel:>18.2f}x | {efficiency:>17.1f}%"

  echo "--------------------------------------------------------------------------------"
  echo "Teste E0 concluido com sucesso!"

main()
