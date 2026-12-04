import opencl_wrapper, src/gguf_reader
import std/[streams, strformat, monotimes, times, tables, os]

proc main() =
  echo "================================================================================"
  echo "      BENCHMARK REAL DE CAMADA GEMMA 4 E2B Q2_K NA AMD RADEON RX 6600           "
  echo "         Testando MatMul Q2_K (2-bit em 64-bit / 512-bit Super-blocos)          "
  echo "================================================================================"

  let modelPath = "models/gemma-4-e2b-Q2_K.gguf"
  if not fileExists(modelPath):
    echo "[!] Arquivo nao encontrado: ", modelPath
    quit(1)

  let mi = inspectLlamaGguf(modelPath)
  let qTensor = mi.tensors["blk.0.attn_q.weight"]
  let gateTensor = mi.tensors["blk.0.ffn_gate.weight"]

  echo fmt"[+] blk.0.attn_q.weight:   type={qTensor.tType} (Q2_K), dims={qTensor.dims}, offset=0x{qTensor.offset:08X}"
  echo fmt"[+] blk.0.ffn_gate.weight: type={gateTensor.tType} (Q2_K), dims={gateTensor.dims}, offset=0x{gateTensor.offset:08X}"

  # Inicializa OpenCL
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

  # Compila o Kernel Q2_K
  let clSource = readFile("kernels/q2_k_engine.cl")
  var cSrc = clSource.cstring
  var srcLen = csize_t(clSource.len)
  var program = clCreateProgramWithSource(context, 1, cast[cstringArray](addr cSrc), addr srcLen, addr err)
  let buildStatus = clBuildProgram(program, 1, addr device, nil, nil, nil)
  if buildStatus != CL_SUCCESS:
    echo "[!] Erro na compilacao do OpenCL!"
    quit(1)

  var kernelMatmul = clCreateKernel(program, "k_matmul_q2_k", addr err)

  # Carrega os pesos reais do tensor ffn_gate da camada 0
  let inDim: int32 = int32(gateTensor.dims[0])   # 1536
  let outDim: int32 = int32(gateTensor.dims[1])  # 6144
  let blocksPerRow = inDim div 256              # 6 blocos
  let rowSizeBytes = blocksPerRow * 84          # 504 bytes
  let tensorBytes = int(outDim) * rowSizeBytes  # 3.096.576 bytes = 3,09 MB

  echo fmt"\n[*] Carregando pesos reais de blk.0.ffn_gate.weight ({tensorBytes} bytes = {float(tensorBytes)/(1024.0*1024.0):.2f} MB)..."
  let fs = newFileStream(modelPath, fmRead)
  let absOffset = mi.dataOffset + gateTensor.offset
  fs.setPosition(int(absOffset))
  var rawWeights = newSeq[uint8](tensorBytes)
  discard fs.readData(addr rawWeights[0], tensorBytes)
  fs.close()

  # Cria buffers OpenCL
  var wBuf = clCreateBuffer(context, CL_MEM_READ_ONLY or CL_MEM_COPY_HOST_PTR, csize_t(tensorBytes), addr rawWeights[0], addr err)
  var xBuf = clCreateBuffer(context, CL_MEM_READ_WRITE, csize_t(inDim * sizeof(float32)), nil, addr err)
  var yBuf = clCreateBuffer(context, CL_MEM_READ_WRITE, csize_t(outDim * sizeof(float32)), nil, addr err)

  # Vetor de entrada de teste x
  var xHost = newSeq[float32](inDim)
  for i in 0 ..< inDim: xHost[i] = 1.0f / float32(inDim)
  discard clEnqueueWriteBuffer(queue, xBuf, 1, 0, csize_t(inDim * sizeof(float32)), addr xHost[0], 0, nil, nil)

  var zeroOffset: uint64 = 0
  var inDimArg = inDim
  var outDimArg = outDim
  discard clSetKernelArg(kernelMatmul, 0, csize_t(sizeof(cl_mem)), addr yBuf)
  discard clSetKernelArg(kernelMatmul, 1, csize_t(sizeof(cl_mem)), addr xBuf)
  discard clSetKernelArg(kernelMatmul, 2, csize_t(sizeof(cl_mem)), addr wBuf)
  discard clSetKernelArg(kernelMatmul, 3, csize_t(sizeof(uint64)), addr zeroOffset)
  discard clSetKernelArg(kernelMatmul, 4, csize_t(sizeof(int32)), addr outDimArg)
  discard clSetKernelArg(kernelMatmul, 5, csize_t(sizeof(int32)), addr inDimArg)

  var gWork: csize_t = csize_t(outDim)

  # Warmup
  discard clEnqueueNDRangeKernel(queue, kernelMatmul, 1, nil, addr gWork, nil, 0, nil, nil)
  discard clFinish(queue)

  # Benchmark de 20 execuções reais na RX 6600
  let runs = 20
  var totalNs: uint64 = 0

  for _ in 0 ..< runs:
    var event: cl_event
    discard clEnqueueNDRangeKernel(queue, kernelMatmul, 1, nil, addr gWork, nil, 0, nil, addr event)
    discard clFinish(queue)

    var tStart, tEnd: cl_ulong
    discard clGetEventProfilingInfo(event, CL_PROFILING_COMMAND_START, csize_t(sizeof(cl_ulong)), addr tStart, nil)
    discard clGetEventProfilingInfo(event, CL_PROFILING_COMMAND_END, csize_t(sizeof(cl_ulong)), addr tEnd, nil)
    totalNs += uint64(tEnd - tStart)
    discard clReleaseEvent(event)

  let avgUs = float(totalNs div uint64(runs)) / 1000.0
  let avgMs = avgUs / 1000.0

  # Lê resultado de volta para conferência
  var yHost = newSeq[float32](outDim)
  discard clEnqueueReadBuffer(queue, yBuf, 1, 0, csize_t(outDim * sizeof(float32)), addr yHost[0], 0, nil, nil)

  echo "================================================================================"
  echo "           TELEMETRIA REAL DO GEMMA 4 E2B Q2_K NA AMD RX 6600                  "
  echo "================================================================================"
  echo fmt"[+] Matriz FFN Gate (1536 x 6144 = 9.437.184 pesos neurais em Q2_K):"
  echo fmt"    - Tamanho em FP16 (Original):       18,87 MB"
  echo fmt"    - Tamanho Real em 2-bit (Q2_K):      3,09 MB (6.1x MENOR!)"
  echo fmt"    - Tempo de Execução na RX 6600:      {avgUs:.2f} microssegundos ({avgMs:.4f} ms)"
  echo fmt"    - Primeiras saídas calculadas:       y[0]={yHost[0]:.4f}, y[1]={yHost[1]:.4f}, y[2]={yHost[2]:.4f}"

  # Projeção para todas as 35 camadas
  # Em cada camada temos: Q, K, V, Out, Gate, Up, Down (7 matrizes)
  # FFN é a maior (6144x1536). As outras matrizes (Q, K, V) são bem menores (256x1536).
  let ffnLayerMs = avgMs * 2.0 # Gate + Up
  let otherProjsMs = avgMs * 1.5 # Q, K, V, Out, Down somadas
  let totalPerLayerMs = ffnLayerMs + otherProjsMs
  let allLayersMs = totalPerLayerMs * 35.0
  let projectedTokSec = 1000.0 / allLayersMs

  echo fmt"\n[+] PROJEÇÃO PARA TODAS AS 35 CAMADAS DO GEMMA 4 E2B:"
  echo fmt"    - Latência de Matrizes por Camada:   {totalPerLayerMs:.3f} ms"
  echo fmt"    - Tempo Total das 35 Camadas na GPU: {allLayersMs:.2f} ms por token"
  echo fmt"    - Throughput Projetado na RX 6600:   ~{projectedTokSec:.1f} TOKENS POR SEGUNDO!"
  echo "================================================================================"

main()