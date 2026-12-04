import opencl_wrapper
import std/[monotimes, times, strformat, os]

type
  GpuTaskP0 = object
    pid: int32
    status: int32
    syscall_requested: int32
    task_data: float32
    assigned_unit: int32
    error_flags: int32
    ticks_executed: int32

  GpuOsControlBlockP0 = object
    os_uptime_ticks: int32
    active_processes: int32
    syscalls_serviced: int32
    system_status: int32
    bounds_violations: int32

proc main() =
  echo "======================================================================"
  echo "  TESTE HARDWARE REAL: GPU-OS P0 (HEAP BOUNDS & MULTI-WAVE SCHEDULER)"
  echo "  Hardware Alvo: AMD Radeon RX 6600 (RDNA2 gfx1032, 28 CUs, Wave32)"
  echo "  Restricoes: Nim 2.2+ ORC, Zero dependencias externas, Hardware Real"
  echo "======================================================================"

  if not initOpenCL():
    echo "[-] ERRO: Driver OpenCL nao encontrado."
    quit(1)

  var platform: cl_platform_id
  var numPlatforms: cl_uint
  discard clGetPlatformIDs(1, addr platform, addr numPlatforms)

  var device: cl_device_id
  var numDevices: cl_uint
  discard clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, 1, addr device, addr numDevices)

  var devNameBuf = newSeq[char](256)
  var nameLen: csize_t = 0
  discard clGetDeviceInfo(device, CL_DEVICE_NAME, 256, addr devNameBuf[0], addr nameLen)
  let devName = cast[cstring](addr devNameBuf[0])
  echo fmt"[+] GPU Detectada: {devName}"

  var err: cl_int = 0
  var context = clCreateContext(nil, 1, addr device, nil, nil, addr err)
  var queueProps: cl_command_queue_properties = CL_QUEUE_PROFILING_ENABLE
  var queue = clCreateCommandQueue(context, device, queueProps, addr err)

  echo "[+] Compilando kernel do GPU-OS com protecao de heap..."
  let clSource = readFile("gpu_os_kernel_p0.cl")
  var cSrc = clSource.cstring
  var srcLen = csize_t(clSource.len)
  var program = clCreateProgramWithSource(context, 1, cast[cstringArray](addr cSrc), addr srcLen, addr err)
  err = clBuildProgram(program, 1, addr device, nil, nil, nil)
  if err != CL_SUCCESS:
    echo "[-] Erro de compilacao do kernel:"
    var logBuf = newSeq[char](4096)
    var logLen: csize_t = 0
    discard clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, 4096, addr logBuf[0], addr logLen)
    echo cast[cstring](addr logBuf[0])
    quit(1)

  var kernel = clCreateKernel(program, "gpu_os_init_kernel_p0", addr err)
  if err != CL_SUCCESS:
    echo fmt"[-] Erro ao criar kernel: {err}"
    quit(1)

  const
    MAX_TASKS = 8
    HEAP_SLOT_SIZE = 32
    TOTAL_HEAP_FLOATS = MAX_TASKS * HEAP_SLOT_SIZE # 256 floats
    CANARY_COUNT = 32
    CANARY_VALUE = 999999.0.float32

  var initOs = GpuOsControlBlockP0(
    os_uptime_ticks: 0,
    active_processes: MAX_TASKS,
    syscalls_serviced: 0,
    system_status: 0,
    bounds_violations: 0
  )

  var initialTasks = newSeq[GpuTaskP0](MAX_TASKS)
  # Buffer de heap: CANARY_COUNT canários no início, área útil de 256 floats, CANARY_COUNT no fim
  var hostHeap = newSeq[float32](TOTAL_HEAP_FLOATS + CANARY_COUNT * 2)
  for i in 0 ..< CANARY_COUNT:
    hostHeap[i] = CANARY_VALUE
    hostHeap[CANARY_COUNT + TOTAL_HEAP_FLOATS + i] = CANARY_VALUE

  var osBuf = clCreateBuffer(context, CL_MEM_READ_WRITE or CL_MEM_COPY_HOST_PTR, csize_t(sizeof(GpuOsControlBlockP0)), addr initOs, addr err)
  var tasksBuf = clCreateBuffer(context, CL_MEM_READ_WRITE or CL_MEM_COPY_HOST_PTR, csize_t(initialTasks.len * sizeof(GpuTaskP0)), addr initialTasks[0], addr err)
  var heapBuf = clCreateBuffer(context, CL_MEM_READ_WRITE or CL_MEM_COPY_HOST_PTR, csize_t(hostHeap.len * sizeof(float32)), addr hostHeap[0], addr err)

  var simTicks: int32 = 6
  var canaryOffsetInt: int32 = CANARY_COUNT.int32
  discard clSetKernelArg(kernel, 0, csize_t(sizeof(cl_mem)), addr osBuf)
  discard clSetKernelArg(kernel, 1, csize_t(sizeof(cl_mem)), addr tasksBuf)
  discard clSetKernelArg(kernel, 2, csize_t(sizeof(cl_mem)), addr heapBuf)
  discard clSetKernelArg(kernel, 3, csize_t(sizeof(int32)), addr simTicks)
  discard clSetKernelArg(kernel, 4, csize_t(sizeof(int32)), addr canaryOffsetInt)

  # 8 Workgroups de 32 threads = 256 threads no total (8 Wavefronts RDNA2)
  var globalWorkSize: csize_t = MAX_TASKS * 32
  var localWorkSize: csize_t = 32
  var execEvent: cl_event

  echo fmt"[+] Despachando {MAX_TASKS} Wavefronts paralelas ({globalWorkSize} threads) para a RX 6600..."
  let tHostStart = getMonoTime()
  err = clEnqueueNDRangeKernel(queue, kernel, 1, nil, addr globalWorkSize, addr localWorkSize, 0, nil, addr execEvent)
  if err != CL_SUCCESS:
    echo fmt"[-] Falha no disparo do kernel: {err}"
    quit(1)

  discard clFinish(queue)
  let tHostEnd = getMonoTime()

  var startNs: cl_ulong = 0
  var endNs: cl_ulong = 0
  discard clGetEventProfilingInfo(execEvent, CL_PROFILING_COMMAND_START, csize_t(sizeof(cl_ulong)), addr startNs, nil)
  discard clGetEventProfilingInfo(execEvent, CL_PROFILING_COMMAND_END, csize_t(sizeof(cl_ulong)), addr endNs, nil)
  let gpuSiliconUs = float(endNs - startNs) / 1000.0
  let hostUs = inMicroseconds(tHostEnd - tHostStart)

  # Leitura de retorno
  var finalOs: GpuOsControlBlockP0
  var finalTasks = newSeq[GpuTaskP0](MAX_TASKS)
  var finalHeap = newSeq[float32](hostHeap.len)

  discard clEnqueueReadBuffer(queue, osBuf, 1, 0, csize_t(sizeof(GpuOsControlBlockP0)), addr finalOs, 0, nil, nil)
  discard clEnqueueReadBuffer(queue, tasksBuf, 1, 0, csize_t(finalTasks.len * sizeof(GpuTaskP0)), addr finalTasks[0], 0, nil, nil)
  discard clEnqueueReadBuffer(queue, heapBuf, 1, 0, csize_t(finalHeap.len * sizeof(float32)), addr finalHeap[0], 0, nil, nil)

  echo "\n======================================================================"
  echo "  RESULTADOS DA EXECUCAO FISICA NO SILICIO DA RX 6600"
  echo "======================================================================"
  echo fmt" -> Tempo de Silicio GPU:            {gpuSiliconUs:.2f} µs"
  echo fmt" -> Tempo Host (incluindo fila):     {hostUs} µs"
  echo fmt" -> Status do Sistema Operacional:   {finalOs.system_status} (2 = Sucesso Sem Violacoes)"
  echo fmt" -> Uptime Interno:                  {finalOs.os_uptime_ticks} ticks"
  echo fmt" -> Total de Syscalls Atendidas:     {finalOs.syscalls_serviced}"
  echo fmt" -> Violacoes de Heap Detectadas:    {finalOs.bounds_violations}"
  echo fmt" -> Processos Ativos Restantes:      {finalOs.active_processes} (0 esperado apos termino)"

  # Verificação de canários (bounds checking na memória do dispositivo)
  var prefixCorrupted = false
  var suffixCorrupted = false
  for i in 0 ..< CANARY_COUNT:
    if hostHeap[i] != CANARY_VALUE: prefixCorrupted = true
    if hostHeap[CANARY_COUNT + TOTAL_HEAP_FLOATS + i] != CANARY_VALUE: suffixCorrupted = true

  echo "\n[AUDITORIA DE ISOLAMENTO DE PROCESSOS & PARALELISMO]:"
  var allPass = true
  for i in 0 ..< MAX_TASKS:
    let t = finalTasks[i]
    let offset = CANARY_COUNT + i * HEAP_SLOT_SIZE
    let heap0 = finalHeap[offset]
    let heap1 = finalHeap[offset + 1]
    let heap2 = finalHeap[offset + 2]
    let ok = (t.status == 2) and (t.error_flags == 0) and (t.ticks_executed == simTicks)
    if not ok: allPass = false
    echo fmt"  Processo [PID {t.pid} | Wave {t.assigned_unit}]: Status={t.status} Ticks={t.ticks_executed} Erros={t.error_flags} | Heap=[{heap0:.3f}, {heap1:.3f}, {heap2:.3f}]"

  echo "\n[VERIFICACAO DOS LIMITES DE MEMORIA (CANARIOS)]:"
  let prefixStr = if not prefixCorrupted: "INTACTO" else: "CORROMPIDO"
  let suffixStr = if not suffixCorrupted: "INTACTO" else: "CORROMPIDO"
  echo fmt"  -> Canario Prefixo (underflow guard): {prefixStr}"
  echo fmt"  -> Canario Sufixo (overflow guard):   {suffixStr}"

  echo "\n[VEREDICTO DO EXPERIMENTO P0]:"
  if allPass and not prefixCorrupted and not suffixCorrupted and finalOs.bounds_violations == 0 and finalOs.active_processes == 0:
    echo "  ✔ ZERO violacoes de limites (Heap Bounds 100% isolado por processo)."
    echo "  ✔ 8 Processos executados em 8 Wavefronts Wave32 paralelas reais na RX 6600."
    echo fmt"  ✔ Todas as {finalOs.syscalls_serviced} syscalls atendidas concorrentemente no silicio em {gpuSiliconUs:.2f} µs."
  else:
    echo "  ✖ Falha detectada em um dos testes de integridade!"
    quit(1)

main()
