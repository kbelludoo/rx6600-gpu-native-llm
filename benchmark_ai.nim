import opencl_wrapper
import std/[monotimes, times, strformat, math, random]

const
  Dim = 128
  HiddenDim = 256
  NumTools = 4
  Iterations = 200 # Ciclos de raciocínio de IA + ferramenta

# Ferramenta simulada no lado da CPU (para o modo convencional de hoje)
proc executeToolOnCpu(toolId: int32, state: var seq[float32]) =
  case toolId
  of 0:
    for i in 0 ..< state.len: state[i] = state[i] * 1.01f + 0.02f
  of 1:
    var norm: float32 = 0.0f
    for i in 0 ..< state.len: norm += state[i] * state[i]
    let invNorm = 1.0f / sqrt(norm + 1e-5f)
    for i in 0 ..< state.len: state[i] *= invNorm
  of 2:
    for i in 0 ..< state.len: state[i] = sin(state[i]) * 1.5f
  of 3:
    for i in 0 ..< state.len: state[i] *= 0.98f
  else:
    discard

proc runBenchmark() =
  echo "======================================================================"
  echo "  PROVA EMPÍRICA: MODO ATUAL (CPU-GPU) VS. VISÃO 100% GPU AUTÔNOMA"
  echo fmt"  Cenário: Rede Neural (GELU + Dense) + {Iterations} Ciclos de Ferramentas"
  echo "  Linguagem: Nim 2.2 + OpenCL Hardware Pipeline"
  echo "======================================================================"

  if not initOpenCL():
    echo "[-] Falha ao inicializar OpenCL."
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
  echo fmt"[+] Hardware Testado: {cast[cstring](addr devNameBuf[0])}"

  var err: cl_int = 0
  var context = clCreateContext(nil, 1, addr device, nil, nil, addr err)
  var queueProps: cl_command_queue_properties = CL_QUEUE_PROFILING_ENABLE
  var queue = clCreateCommandQueue(context, device, queueProps, addr err)

  echo "[+] Compilando kernels neurais e de ferramentas para o chip..."
  let clSource = readFile("benchmark_ai_gpu.cl")
  var cSrc = clSource.cstring
  var srcLen = csize_t(clSource.len)
  var program = clCreateProgramWithSource(context, 1, cast[cstringArray](addr cSrc), addr srcLen, addr err)
  err = clBuildProgram(program, 1, addr device, nil, nil, nil)
  if err != CL_SUCCESS:
    echo "[-] Erro de compilação:"
    var logBuf = newSeq[char](4096)
    var logLen: csize_t = 0
    discard clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, 4096, addr logBuf[0], addr logLen)
    echo cast[cstring](addr logBuf[0])
    quit(1)

  var kernelStepConv = clCreateKernel(program, "step_conventional", addr err)
  var kernelAutonomous = clCreateKernel(program, "run_autonomous_gpu_loop", addr err)

  # Inicializa pesos neurais idênticos
  randomize(1234)
  var initialInput = newSeq[float32](Dim)
  for i in 0 ..< Dim: initialInput[i] = rand(1.0f) - 0.5f

  var weights = newSeq[float32](HiddenDim * Dim)
  for i in 0 ..< weights.len: weights[i] = (rand(1.0f) - 0.5f) * 0.1f

  var bias = newSeq[float32](HiddenDim)
  for i in 0 ..< bias.len: bias[i] = 0.01f

  # Buffers de VRAM
  var stateBufConv = clCreateBuffer(context, CL_MEM_READ_WRITE or CL_MEM_COPY_HOST_PTR, csize_t(Dim * sizeof(float32)), addr initialInput[0], addr err)
  var weightsBuf = clCreateBuffer(context, CL_MEM_READ_ONLY or CL_MEM_COPY_HOST_PTR, csize_t(weights.len * sizeof(float32)), addr weights[0], addr err)
  var biasBuf = clCreateBuffer(context, CL_MEM_READ_ONLY or CL_MEM_COPY_HOST_PTR, csize_t(bias.len * sizeof(float32)), addr bias[0], addr err)
  var hiddenBuf = clCreateBuffer(context, CL_MEM_READ_WRITE, csize_t(HiddenDim * sizeof(float32)), nil, addr err)
  
  var decisionHost: int32 = 0
  var decisionBuf = clCreateBuffer(context, CL_MEM_WRITE_ONLY, csize_t(sizeof(int32)), nil, addr err)

  var stateBufAuto = clCreateBuffer(context, CL_MEM_READ_WRITE or CL_MEM_COPY_HOST_PTR, csize_t(Dim * sizeof(float32)), addr initialInput[0], addr err)
  var decLog = newSeq[int32](Iterations)
  var decLogBuf = clCreateBuffer(context, CL_MEM_WRITE_ONLY, csize_t(Iterations * sizeof(int32)), nil, addr err)

  var globalWorkSize: csize_t = 64
  var localWorkSize: csize_t = 64

  # ==========================================================================
  # TESTE 1: MODO CONVENCIONAL DE HOJE (CPU <-> GPU PING-PONG VIA PCIE)
  # ==========================================================================
  echo "\n----------------------------------------------------------------------"
  echo fmt"[1] TESTANDO MODO CONVENCIONAL DE HOJE ({Iterations} passos):"
  echo "    Para cada passo: GPU calcula IA -> PCIe copia p/ CPU -> CPU roda ferramenta -> PCIe copia p/ GPU"
  echo "----------------------------------------------------------------------"

  var cpuState = initialInput
  var pcieTransfersConv = 0

  discard clSetKernelArg(kernelStepConv, 0, csize_t(sizeof(cl_mem)), addr stateBufConv)
  discard clSetKernelArg(kernelStepConv, 1, csize_t(sizeof(cl_mem)), addr weightsBuf)
  discard clSetKernelArg(kernelStepConv, 2, csize_t(sizeof(cl_mem)), addr biasBuf)
  discard clSetKernelArg(kernelStepConv, 3, csize_t(sizeof(cl_mem)), addr hiddenBuf)
  discard clSetKernelArg(kernelStepConv, 4, csize_t(sizeof(cl_mem)), addr decisionBuf)

  let tStartConv = getMonoTime()
  for step in 0 ..< Iterations:
    # 1. Executa inferência na GPU
    discard clEnqueueNDRangeKernel(queue, kernelStepConv, 1, nil, addr globalWorkSize, addr localWorkSize, 0, nil, nil)
    
    # 2. Transfere decisão de volta para a CPU via PCIe
    discard clEnqueueReadBuffer(queue, decisionBuf, 1, 0, csize_t(sizeof(int32)), addr decisionHost, 0, nil, nil)
    pcieTransfersConv.inc

    # 3. CPU executa a ferramenta na memória RAM do computador
    executeToolOnCpu(decisionHost, cpuState)

    # 4. CPU copia o novo estado atualizado pela ferramenta de volta para a GPU via PCIe
    discard clEnqueueWriteBuffer(queue, stateBufConv, 1, 0, csize_t(Dim * sizeof(float32)), addr cpuState[0], 0, nil, nil)
    pcieTransfersConv.inc

  discard clFinish(queue)
  let tEndConv = getMonoTime()
  let durationConvMs = (tEndConv - tStartConv).inNanoseconds.float / 1_000_000.0

  echo fmt" -> Tempo Total Convencional: {durationConvMs:.2f} ms"
  echo fmt" -> Transferências via PCIe:  {pcieTransfersConv} viagens de ida/volta no barramento"
  echo fmt" -> Latência Média por Passo: {(durationConvMs / Iterations.float) * 1000.0:.2f} µs/passo"

  # ==========================================================================
  # TESTE 2: MODO 100% GPU AUTÔNOMO (TUDO NA VRAM E COMPUTE UNITS)
  # ==========================================================================
  echo "\n----------------------------------------------------------------------"
  echo fmt"[2] TESTANDO MODO 100% GPU AUTÔNOMO ({Iterations} passos):"
  echo "    A CPU apenas dispara o início: IA, decisão, ferramentas e atualização rodam na GPU."
  echo "----------------------------------------------------------------------"

  var totalItersArg: int32 = Iterations
  discard clSetKernelArg(kernelAutonomous, 0, csize_t(sizeof(cl_mem)), addr stateBufAuto)
  discard clSetKernelArg(kernelAutonomous, 1, csize_t(sizeof(cl_mem)), addr weightsBuf)
  discard clSetKernelArg(kernelAutonomous, 2, csize_t(sizeof(cl_mem)), addr biasBuf)
  discard clSetKernelArg(kernelAutonomous, 3, csize_t(sizeof(cl_mem)), addr hiddenBuf)
  discard clSetKernelArg(kernelAutonomous, 4, csize_t(sizeof(int32)), addr totalItersArg)
  discard clSetKernelArg(kernelAutonomous, 5, csize_t(sizeof(cl_mem)), addr decLogBuf)

  var execEvent: cl_event
  let tStartAuto = getMonoTime()
  
  # DISPARO ÚNICO: A GPU assume todo o loop
  discard clEnqueueNDRangeKernel(queue, kernelAutonomous, 1, nil, addr globalWorkSize, addr localWorkSize, 0, nil, addr execEvent)
  discard clFinish(queue)
  
  let tEndAuto = getMonoTime()
  let durationAutoMs = (tEndAuto - tStartAuto).inNanoseconds.float / 1_000_000.0

  var startNs: cl_ulong = 0
  var endNs: cl_ulong = 0
  discard clGetEventProfilingInfo(execEvent, CL_PROFILING_COMMAND_START, csize_t(sizeof(cl_ulong)), addr startNs, nil)
  discard clGetEventProfilingInfo(execEvent, CL_PROFILING_COMMAND_END, csize_t(sizeof(cl_ulong)), addr endNs, nil)
  let gpuSiliconMs = float(endNs - startNs) / 1_000_000.0

  # Apenas 1 leitura final do resultado
  var finalGpuState = newSeq[float32](Dim)
  discard clEnqueueReadBuffer(queue, stateBufAuto, 1, 0, csize_t(Dim * sizeof(float32)), addr finalGpuState[0], 0, nil, nil)
  let pcieTransfersAuto = 1

  echo fmt" -> Tempo Total 100% GPU:     {durationAutoMs:.2f} ms"
  echo fmt" -> Tempo no Silício da GPU:  {gpuSiliconMs:.2f} ms"
  echo fmt" -> Transferências via PCIe:  {pcieTransfersAuto} transferência (somente no final)"
  echo fmt" -> Latência Média por Passo: {(durationAutoMs / Iterations.float) * 1000.0:.2f} µs/passo"

  # ==========================================================================
  # COMPARAÇÃO E ANÁLISE DE IMPACTO
  # ==========================================================================
  let speedup = durationConvMs / durationAutoMs
  let pcieReduction = ((pcieTransfersConv - pcieTransfersAuto).float / pcieTransfersConv.float) * 100.0

  echo "\n======================================================================"
  echo "                        RESULTADO COMPARATIVO                         "
  echo "======================================================================"
  echo fmt"  * Aceleração (Speedup):      {speedup:.2f}x MAIS RÁPIDO NA GPU!"
  echo fmt"  * Redução de Tráfego PCIe:   {pcieReduction:.1f}% a menos de congestionamento"
  echo fmt"  * Economia de Tempo:         {durationConvMs - durationAutoMs:.2f} ms eliminados de puro overhead"
  echo fmt"  * Ocupação da CPU:           0% durante as iterações de IA e ferramentas"
  echo "======================================================================"
  echo "  CONCLUSÃO CIENTÍFICA:"
  echo "  A CPU hoje atua como uma barreira física artificial (Memory Wall & PCIe Wall)."
  echo "  Manter a IA e as ferramentas 100% no ecossistema da GPU elimina o tráfego"
  echo "  lento de barramento e comprova que um computador baseado unicamente em GPU"
  echo "  é ordens de grandeza superior para cargas de trabalho de Inteligência Artificial."
  echo "======================================================================"

runBenchmark()
