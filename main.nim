import opencl_wrapper
import std/[monotimes, times, strformat, random]

const
  VectorDim = 64
  NumDocs = 1024

type
  AgentState = object
    status: int32
    current_step: int32
    tools_called: int32
    last_tool_id: int32
    matched_doc_id: int32
    matched_score: float32
    calc_result: float32
    confidence: float32

proc main() =
  echo "======================================================================"
  echo "  GPU-MICRO-OS: PROVA DE CONCEITO DE IA E FERRAMENTAS 100% NA GPU"
  echo "  Linguagem: Nim 2.2 + OpenCL Hardware Pipeline"
  echo "======================================================================"

  if not initOpenCL():
    echo "[-] Falha ao inicializar biblioteca OpenCL.dll"
    quit(1)

  var numPlatforms: cl_uint = 0
  var platform: cl_platform_id
  var err = clGetPlatformIDs(1, addr platform, addr numPlatforms)
  if err != CL_SUCCESS or numPlatforms == 0:
    echo "[-] Nenhuma plataforma OpenCL detectada."
    quit(1)

  var numDevices: cl_uint = 0
  var device: cl_device_id
  err = clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, 1, addr device, addr numDevices)
  if err != CL_SUCCESS or numDevices == 0:
    echo "[-] Nenhuma GPU compatível encontrada."
    quit(1)

  var devNameBuf = newSeq[char](256)
  var nameLen: csize_t = 0
  discard clGetDeviceInfo(device, CL_DEVICE_NAME, 256, addr devNameBuf[0], addr nameLen)
  let devName = cast[cstring](addr devNameBuf[0])
  echo fmt"[+] Dispositivo GPU Ativo: {devName}"

  var context = clCreateContext(nil, 1, addr device, nil, nil, addr err)
  if err != CL_SUCCESS:
    echo fmt"[-] Erro ao criar contexto OpenCL: {err}"
    quit(1)

  var queueProps: cl_command_queue_properties = CL_QUEUE_PROFILING_ENABLE
  var queue = clCreateCommandQueue(context, device, queueProps, addr err)
  if err != CL_SUCCESS:
    echo fmt"[-] Erro ao criar command queue: {err}"
    quit(1)

  echo "[+] Compilando Kernel de Autonomia de Ferramentas para a GPU..."
  let clSource = readFile("gpu_autonomous_system.cl")
  var cSrc = clSource.cstring
  var srcLen = csize_t(clSource.len)
  var program = clCreateProgramWithSource(context, 1, cast[cstringArray](addr cSrc), addr srcLen, addr err)
  if err != CL_SUCCESS:
    echo fmt"[-] Falha ao criar programa: {err}"
    quit(1)

  err = clBuildProgram(program, 1, addr device, nil, nil, nil)
  if err != CL_SUCCESS:
    echo "[-] Erro de compilação do Kernel OpenCL na GPU:"
    var logBuf = newSeq[char](4096)
    var logLen: csize_t = 0
    discard clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, 4096, addr logBuf[0], addr logLen)
    echo cast[cstring](addr logBuf[0])
    quit(1)

  var kernel = clCreateKernel(program, "run_autonomous_agent", addr err)
  if err != CL_SUCCESS:
    echo fmt"[-] Falha ao instanciar kernel: {err}"
    quit(1)

  echo "[+] Kernel compilado e otimizado com sucesso para o silício da GPU!"

  # --------------------------------------------------------------------------
  # Preparação dos dados em VRAM: Base Vetorial de RAG e Tabela de Símbolos
  # --------------------------------------------------------------------------
  echo "[+] Alocando e inicializando base de conhecimento (RAG) direto na VRAM..."
  randomize(42)
  var kbEmbeddings = newSeq[float32](NumDocs * VectorDim)
  for i in 0 ..< kbEmbeddings.len:
    kbEmbeddings[i] = rand(1.0) - 0.5

  var queryEmbedding = newSeq[float32](VectorDim)
  # Seleciona intencionalmente o documento 384 para criar forte correlação
  let targetDoc = 384
  for i in 0 ..< VectorDim:
    queryEmbedding[i] = kbEmbeddings[targetDoc * VectorDim + i] + (rand(0.02) - 0.01)

  var symbolTable = newSeq[int32](512)
  for i in 0 ..< 256:
    symbolTable[i * 2] = int32(i)
    symbolTable[i * 2 + 1] = int32((i * 7) mod 3)

  var initAgentState = AgentState(
    status: 0,
    current_step: 0,
    tools_called: 0,
    last_tool_id: 0,
    matched_doc_id: -1,
    matched_score: 0.0,
    calc_result: 0.0,
    confidence: 0.0
  )

  var contextHistory = newSeq[float32](32)

  # Alocação de Buffers na VRAM
  var stateBuf = clCreateBuffer(context, CL_MEM_READ_WRITE or CL_MEM_COPY_HOST_PTR, csize_t(sizeof(AgentState)), addr initAgentState, addr err)
  var queryBuf = clCreateBuffer(context, CL_MEM_READ_ONLY or CL_MEM_COPY_HOST_PTR, csize_t(queryEmbedding.len * sizeof(float32)), addr queryEmbedding[0], addr err)
  var kbBuf = clCreateBuffer(context, CL_MEM_READ_ONLY or CL_MEM_COPY_HOST_PTR, csize_t(kbEmbeddings.len * sizeof(float32)), addr kbEmbeddings[0], addr err)
  var symBuf = clCreateBuffer(context, CL_MEM_READ_ONLY or CL_MEM_COPY_HOST_PTR, csize_t(symbolTable.len * sizeof(int32)), addr symbolTable[0], addr err)
  var ctxBuf = clCreateBuffer(context, CL_MEM_READ_WRITE or CL_MEM_COPY_HOST_PTR, csize_t(contextHistory.len * sizeof(float32)), addr contextHistory[0], addr err)

  # Configura argumentos do Kernel
  discard clSetKernelArg(kernel, 0, csize_t(sizeof(cl_mem)), addr stateBuf)
  discard clSetKernelArg(kernel, 1, csize_t(sizeof(cl_mem)), addr queryBuf)
  discard clSetKernelArg(kernel, 2, csize_t(sizeof(cl_mem)), addr kbBuf)
  discard clSetKernelArg(kernel, 3, csize_t(sizeof(cl_mem)), addr symBuf)
  discard clSetKernelArg(kernel, 4, csize_t(sizeof(cl_mem)), addr ctxBuf)

  # --------------------------------------------------------------------------
  # DISPARO DO SISTEMA AUTÔNOMO NA GPU (Zero intervenção da CPU)
  # --------------------------------------------------------------------------
  echo "\n======================================================================"
  echo "[>] INICIANDO EXECUÇÃO AUTÔNOMA DA IA E FERRAMENTAS DENTRO DA PLACA..."
  echo "    * A CPU entrega o controle para a GPU e entra em espera passiva."
  echo "    * Todas as 3 ferramentas (RAG, Lookup, Tensor Solver) rodam na VRAM."
  echo "======================================================================"

  var globalWorkSize: csize_t = 64
  var localWorkSize: csize_t = 64
  var execEvent: cl_event

  let tStartHost = getMonoTime()
  err = clEnqueueNDRangeKernel(queue, kernel, 1, nil, addr globalWorkSize, addr localWorkSize, 0, nil, addr execEvent)
  if err != CL_SUCCESS:
    echo fmt"[-] Erro ao despachar kernel: {err}"
    quit(1)

  discard clFinish(queue)
  let tEndHost = getMonoTime()

  # Leitura de telemetria da GPU via hardware timer
  var startNs: cl_ulong = 0
  var endNs: cl_ulong = 0
  discard clGetEventProfilingInfo(execEvent, CL_PROFILING_COMMAND_START, csize_t(sizeof(cl_ulong)), addr startNs, nil)
  discard clGetEventProfilingInfo(execEvent, CL_PROFILING_COMMAND_END, csize_t(sizeof(cl_ulong)), addr endNs, nil)
  let gpuTimeMicroseconds = float(endNs - startNs) / 1000.0

  # Recupera o estado final gravado exclusivamente pela GPU
  var finalState: AgentState
  discard clEnqueueReadBuffer(queue, stateBuf, 1, 0, csize_t(sizeof(AgentState)), addr finalState, 0, nil, nil)
  discard clEnqueueReadBuffer(queue, ctxBuf, 1, 0, csize_t(contextHistory.len * sizeof(float32)), addr contextHistory[0], 0, nil, nil)

  echo "\n[RESULTADOS DO AGENTE AUTÔNOMO 100% GPU]"
  echo fmt" -> Status do Sistema:       {finalState.status} (2 = SUCESSO / COMPLETO)"
  echo fmt" -> Passos Executados na GPU: {finalState.current_step} passos internos"
  echo fmt" -> Ferramentas Acionadas:    {finalState.tools_called} ferramentas rodadas dentro da GPU"
  echo fmt" -> Documento RAG Encontrado: #{finalState.matched_doc_id} (Esperado: #{targetDoc})"
  echo fmt" -> Similaridade RAG (Score): {finalState.matched_score * 100.0:.2f}%"
  echo fmt" -> Resultado Tensorial:      {finalState.calc_result:.6f}"
  echo fmt" -> Confiança Final da IA:    {finalState.confidence * 100.0:.2f}%"
  echo fmt" -> Tempo no Silício da GPU:  {gpuTimeMicroseconds:.2f} microsegundos ({gpuTimeMicroseconds / 1000.0:.3f} ms)"
  echo fmt" -> Tempo Total de Parede:    {(tEndHost - tStartHost).inMicroseconds} microsegundos"

  echo "\n[BUFFER DE CONTEXTO GERADO NA VRAM]:"
  for i in 0 ..< 4:
    echo fmt"  slot[{i}] = {contextHistory[i]:.4f}"

  echo "\n[CONCLUSÃO DA PROVA DE CONCEITO]:"
  echo "✔ A CPU NÃO orquestrou nenhuma das 3 chamadas de ferramentas."
  echo "✔ Nenhum dado intermediário precisou voltar pelo barramento PCIe."
  echo "✔ A placa de vídeo tomou decisões, acionou ferramentas e encerrou o ciclo por conta própria."

  # Liberação de recursos
  discard clReleaseEvent(execEvent)
  discard clReleaseMemObject(stateBuf)
  discard clReleaseMemObject(queryBuf)
  discard clReleaseMemObject(kbBuf)
  discard clReleaseMemObject(symBuf)
  discard clReleaseMemObject(ctxBuf)
  discard clReleaseKernel(kernel)
  discard clReleaseProgram(program)
  discard clReleaseCommandQueue(queue)
  discard clReleaseContext(context)

main()
