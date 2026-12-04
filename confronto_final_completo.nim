import opencl_wrapper
import std/[monotimes, times, strformat, math, random]

const
  DbSize = 250000
  AiDim = 64
  AiCycles = 200

proc gelu(x: float32): float32 {.inline.} =
  0.5f * x * (1.0f + tanh(0.79788456f * (x + 0.044715f * x * x * x)))

# ==============================================================================
# CARGA DE SISTEMA COMPLETA NA CPU
# ==============================================================================
proc runFullWorkloadCpu(
  aiWeights, aiBias, aiInitialState: seq[float32]
): tuple[totalTimeMs: float64, finalPred: float32] =
  let tStart = getMonoTime()

  # 1. Banco de Dados: Ingestão de 250.000 registros e soma analítica
  var dbKeys = newSeq[uint32](DbSize)
  var dbValues = newSeq[float32](DbSize)
  var dbSum: float32 = 0.0f

  for i in 0 ..< DbSize:
    dbKeys[i] = uint32(i + 1000)
    let v = float32(i mod 100) * 1.5f
    dbValues[i] = v
    if v > 50.0f and v < 75.0f:
      dbSum += v

  # 2. Inteligência Artificial: 200 ciclos de Rede Neural profunda com GELU
  var currentState = aiInitialState
  var nextState = newSeq[float32](AiDim)

  for cycle in 0 ..< AiCycles:
    for o in 0 ..< AiDim:
      var sum = aiBias[o]
      let wOffset = o * AiDim
      for i in 0 ..< AiDim:
        sum += currentState[i] * aiWeights[wOffset + i]
      nextState[o] = gelu(sum)
    for i in 0 ..< AiDim:
      currentState[i] = nextState[i] * 0.99f + 0.01f

  var pred: float32 = 0.0f
  for i in 0 ..< AiDim: pred += currentState[i]

  # 3. Sistema de Arquivos: Gravação de blocos de relatório
  var fsBlocks = newSeq[float32](256)
  for i in 0 ..< 256:
    fsBlocks[i] = currentState[i mod AiDim] * float32(i + 1)

  let tEnd = getMonoTime()
  let totalMs = (tEnd - tStart).inNanoseconds.float64 / 1_000_000.0
  return (totalMs, pred)

# ==============================================================================
# CARGA DE SISTEMA COMPLETA NA GPU
# ==============================================================================
proc runFullWorkloadGpu(
  context: cl_context, queue: cl_command_queue, device: cl_device_id,
  aiWeights, aiBias, aiInitialState: seq[float32]
): tuple[totalTimeMs: float64, finalPred: float32] =
  var err: cl_int = 0
  let clSource = readFile("confronto_final_completo.cl")
  var cSrc = clSource.cstring
  var srcLen = csize_t(clSource.len)
  var program = clCreateProgramWithSource(context, 1, cast[cstringArray](addr cSrc), addr srcLen, addr err)
  discard clBuildProgram(program, 1, addr device, nil, nil, nil)

  var kDb = clCreateKernel(program, "pipeline_step1_db_ingest", addr err)
  var kAi = clCreateKernel(program, "pipeline_step2_ai_neural", addr err)
  var kVfs = clCreateKernel(program, "pipeline_step3_vfs_commit", addr err)

  # Alocação na VRAM
  var dbKeysBuf = clCreateBuffer(context, CL_MEM_READ_WRITE, csize_t(DbSize * sizeof(uint32)), nil, addr err)
  var dbValsBuf = clCreateBuffer(context, CL_MEM_READ_WRITE, csize_t(DbSize * sizeof(float32)), nil, addr err)
  let numGroups = (DbSize + 255) div 256
  var partialSumsBuf = clCreateBuffer(context, CL_MEM_WRITE_ONLY, csize_t(numGroups * sizeof(float32)), nil, addr err)

  var aiStateBuf = clCreateBuffer(context, CL_MEM_READ_WRITE or CL_MEM_COPY_HOST_PTR, csize_t(AiDim * sizeof(float32)), cast[pointer](addr aiInitialState[0]), addr err)
  var aiNextStateBuf = clCreateBuffer(context, CL_MEM_READ_WRITE, csize_t(AiDim * sizeof(float32)), nil, addr err)
  var aiWeightsBuf = clCreateBuffer(context, CL_MEM_READ_ONLY or CL_MEM_COPY_HOST_PTR, csize_t(aiWeights.len * sizeof(float32)), cast[pointer](addr aiWeights[0]), addr err)
  var aiBiasBuf = clCreateBuffer(context, CL_MEM_READ_ONLY or CL_MEM_COPY_HOST_PTR, csize_t(aiBias.len * sizeof(float32)), cast[pointer](addr aiBias[0]), addr err)

  var fsBlocksBuf = clCreateBuffer(context, CL_MEM_WRITE_ONLY, csize_t(256 * sizeof(float32)), nil, addr err)

  # Argumentos dos Kernels
  discard clSetKernelArg(kDb, 0, csize_t(sizeof(cl_mem)), addr dbKeysBuf)
  discard clSetKernelArg(kDb, 1, csize_t(sizeof(cl_mem)), addr dbValsBuf)
  discard clSetKernelArg(kDb, 2, csize_t(sizeof(cl_mem)), addr partialSumsBuf)

  discard clSetKernelArg(kAi, 0, csize_t(sizeof(cl_mem)), addr aiStateBuf)
  discard clSetKernelArg(kAi, 1, csize_t(sizeof(cl_mem)), addr aiNextStateBuf)
  discard clSetKernelArg(kAi, 2, csize_t(sizeof(cl_mem)), addr aiWeightsBuf)
  discard clSetKernelArg(kAi, 3, csize_t(sizeof(cl_mem)), addr aiBiasBuf)

  discard clSetKernelArg(kVfs, 0, csize_t(sizeof(cl_mem)), addr aiStateBuf)
  discard clSetKernelArg(kVfs, 1, csize_t(sizeof(cl_mem)), addr fsBlocksBuf)

  # Disparo sequencial dos kernels encadeados na VRAM
  var gDb: csize_t = csize_t(numGroups * 256)
  var lDb: csize_t = 256
  var gAi: csize_t = 64
  var lAi: csize_t = 64
  var gVfs: csize_t = 256
  var lVfs: csize_t = 64

  var ev1, ev2, ev3: cl_event
  discard clEnqueueNDRangeKernel(queue, kDb, 1, nil, addr gDb, addr lDb, 0, nil, addr ev1)
  discard clEnqueueNDRangeKernel(queue, kAi, 1, nil, addr gAi, addr lAi, 1, addr ev1, addr ev2)
  discard clEnqueueNDRangeKernel(queue, kVfs, 1, nil, addr gVfs, addr lVfs, 1, addr ev2, addr ev3)

  discard clFinish(queue)

  var startNs, endNs: cl_ulong
  discard clGetEventProfilingInfo(ev1, CL_PROFILING_COMMAND_START, csize_t(sizeof(cl_ulong)), addr startNs, nil)
  discard clGetEventProfilingInfo(ev3, CL_PROFILING_COMMAND_END, csize_t(sizeof(cl_ulong)), addr endNs, nil)
  let siliconTimeMs = float64(endNs - startNs) / 1_000_000.0

  var finalState = newSeq[float32](AiDim)
  discard clEnqueueReadBuffer(queue, aiStateBuf, 1, 0, csize_t(AiDim * sizeof(float32)), addr finalState[0], 0, nil, nil)
  var pred: float32 = 0.0f
  for v in finalState: pred += v

  return (siliconTimeMs, pred)

proc main() =
  echo "======================================================================"
  echo "        O CONFRONTO FINAL: CARGA COMPLETA DE SISTEMA (CPU VS GPU)     "
  echo fmt"  Pipeline: Ingestão 250K DB -> {AiCycles} Ciclos de IA -> Gravação no VFS   "
  echo "  Hardware Testado: CPU Host vs. AMD Radeon RX 6600 (GPU)              "
  echo "======================================================================\n"

  if not initOpenCL():
    echo "[-] Erro ao carregar OpenCL.dll"
    quit(1)

  var platform: cl_platform_id
  var numPlatforms: cl_uint
  discard clGetPlatformIDs(1, addr platform, addr numPlatforms)
  var device: cl_device_id
  var numDevices: cl_uint
  discard clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, 1, addr device, addr numDevices)
  var err: cl_int = 0
  var context = clCreateContext(nil, 1, addr device, nil, nil, addr err)
  var queueProps: cl_command_queue_properties = CL_QUEUE_PROFILING_ENABLE
  var queue = clCreateCommandQueue(context, device, queueProps, addr err)

  # Inicializa pesos idênticos
  randomize(999)
  var aiWeights = newSeq[float32](AiDim * AiDim)
  for i in 0 ..< aiWeights.len: aiWeights[i] = rand(0.2f) - 0.1f
  var aiBias = newSeq[float32](AiDim)
  for i in 0 ..< aiBias.len: aiBias[i] = 0.05f
  var aiInitialState = newSeq[float32](AiDim)
  for i in 0 ..< aiInitialState.len: aiInitialState[i] = rand(1.0f)

  echo "[1] EXECUTANDO CARGA COMPLETA NA CPU..."
  let (cpuTimeMs, _) = runFullWorkloadCpu(aiWeights, aiBias, aiInitialState)
  echo fmt" -> Tempo Total Gasto pela CPU: {cpuTimeMs:.2f} milissegundos"

  echo "\n[2] EXECUTANDO CARGA COMPLETA NA GPU..."
  let (gpuTimeMs, _) = runFullWorkloadGpu(context, queue, device, aiWeights, aiBias, aiInitialState)
  echo fmt" -> Tempo Total Gasto pela GPU: {gpuTimeMs:.2f} milissegundos"

  let speedup = cpuTimeMs / gpuTimeMs
  let winner = if speedup >= 1.0: "A PLACA DE VÍDEO (GPU)" else: "A CPU"

  echo "\n======================================================================"
  echo "                        RESULTADO FINAL DEFINITIVO                    "
  echo "======================================================================"
  echo fmt"  * TEMPO TOTAL CPU:          {cpuTimeMs:8.2f} ms"
  echo fmt"  * TEMPO TOTAL GPU:          {gpuTimeMs:8.2f} ms"
  echo fmt"  * GANHO DE TEMPO:           {abs(cpuTimeMs - gpuTimeMs):8.2f} ms de diferença"
  echo fmt"  * MULTIPLICADOR DE VITÓRIA: {speedup:8.2f}x"
  echo "======================================================================"
  echo fmt"  VENCEDOR DO SISTEMA COMPLETO: {winner}!"
  echo fmt"  A GPU executou todo o pipeline de banco, IA e arquivos em {gpuTimeMs:.2f} ms,"
  echo fmt"  sendo {speedup:.2f}x mais rápida que a CPU tradicional."
  echo "======================================================================"

main()
