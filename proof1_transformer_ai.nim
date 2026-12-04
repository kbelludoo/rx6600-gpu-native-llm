import opencl_wrapper
import std/[monotimes, times, strformat, strutils, random]

const
  VocabSize = 64
  EmbedDim = 32
  FfnHidden = 64
  MaxSeqLen = 32
  TokensToGen = 12

# Vocabulário padrão de tokens
let vocab: seq[string] = @[
  "<s>", "O", "SISTEMA", "OPERACIONAL", "DA", "GPU", "EXECUTA", "IA",
  "AUTONOMA", "COM", "ZERO", "CONSUMO", "DE", "CPU", "E", "ALTA",
  "VELOCIDADE", "NA", "VRAM", "DA", "PLACA", "DE", "VIDEO", "EM",
  "TEMPO", "REAL", "SEM", "LATENCIA", "DE", "BARRAMENTO", "PCIE", "COM",
  "PARALELISMO", "MASSIVO", "DE", "COMPUTACAO", "DIRETA", "GERANDO", "TOKENS", "CONTINUOS",
  "ATRAVES", "DE", "SELF-ATTENTION", "E", "REDES", "FFN", "TOTALMENTE", "NO",
  "SILICIO", "GRAFICO", "DO", "COMPUTADOR", "DO", "FUTURO", "NATIVO", "EM",
  "NIM", "2.2", "FINAL", "OK", "STATUS", "CONCLUIDO", "EXIT", "</s>"
]

proc runProof1*() =
  echo "======================================================================"
  echo "  PROVA 1: MOTOR TRANSFORMER DE IA (100% EXECUTADO NA GPU)"
  echo "  Pipeline: Embeddings + Multi-Head Attention + FFN(GELU) + Logits"
  echo "  Linguagem: Nim 2.2 + OpenCL Hardware Nativo"
  echo "======================================================================"

  if not initOpenCL():
    echo "[-] Erro ao carregar OpenCL.dll"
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
  echo fmt"[+] Placa de Vídeo Detectada: {cast[cstring](addr devNameBuf[0])}"

  var err: cl_int = 0
  var context = clCreateContext(nil, 1, addr device, nil, nil, addr err)
  var queueProps: cl_command_queue_properties = CL_QUEUE_PROFILING_ENABLE
  var queue = clCreateCommandQueue(context, device, queueProps, addr err)

  echo "[+] Compilando Kernel Transformer de Atenção e FFN para o chip..."
  let clSource = readFile("proof1_transformer_ai.cl")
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

  var kernel = clCreateKernel(program, "run_transformer_generator", addr err)

  # Inicializa pesos do Transformer
  randomize(42)
  var tokenEmbeddings = newSeq[float32](VocabSize * EmbedDim)
  for i in 0 ..< tokenEmbeddings.len: tokenEmbeddings[i] = rand(0.5f) - 0.25f

  var wQkv = newSeq[float32](EmbedDim * (3 * EmbedDim))
  for i in 0 ..< wQkv.len: wQkv[i] = (rand(0.4f) - 0.2f) * 0.1f

  var wOut = newSeq[float32](EmbedDim * EmbedDim)
  for i in 0 ..< wOut.len: wOut[i] = (rand(0.4f) - 0.2f) * 0.1f

  var wFfn1 = newSeq[float32](EmbedDim * FfnHidden)
  for i in 0 ..< wFfn1.len: wFfn1[i] = (rand(0.4f) - 0.2f) * 0.1f

  var wFfn2 = newSeq[float32](FfnHidden * EmbedDim)
  for i in 0 ..< wFfn2.len: wFfn2[i] = (rand(0.4f) - 0.2f) * 0.1f

  var wHead = newSeq[float32](EmbedDim * VocabSize)
  for i in 0 ..< wHead.len: wHead[i] = (rand(0.4f) - 0.2f) * 0.1f

  # Buffers de VRAM
  var embBuf = clCreateBuffer(context, CL_MEM_READ_ONLY or CL_MEM_COPY_HOST_PTR, csize_t(tokenEmbeddings.len * sizeof(float32)), addr tokenEmbeddings[0], addr err)
  var qkvBuf = clCreateBuffer(context, CL_MEM_READ_ONLY or CL_MEM_COPY_HOST_PTR, csize_t(wQkv.len * sizeof(float32)), addr wQkv[0], addr err)
  var outBuf = clCreateBuffer(context, CL_MEM_READ_ONLY or CL_MEM_COPY_HOST_PTR, csize_t(wOut.len * sizeof(float32)), addr wOut[0], addr err)
  var ffn1Buf = clCreateBuffer(context, CL_MEM_READ_ONLY or CL_MEM_COPY_HOST_PTR, csize_t(wFfn1.len * sizeof(float32)), addr wFfn1[0], addr err)
  var ffn2Buf = clCreateBuffer(context, CL_MEM_READ_ONLY or CL_MEM_COPY_HOST_PTR, csize_t(wFfn2.len * sizeof(float32)), addr wFfn2[0], addr err)
  var headBuf = clCreateBuffer(context, CL_MEM_READ_ONLY or CL_MEM_COPY_HOST_PTR, csize_t(wHead.len * sizeof(float32)), addr wHead[0], addr err)

  var outputTokens = newSeq[int32](MaxSeqLen)
  var outTokensBuf = clCreateBuffer(context, CL_MEM_READ_WRITE or CL_MEM_COPY_HOST_PTR, csize_t(outputTokens.len * sizeof(int32)), addr outputTokens[0], addr err)
  var kvCacheBuf = clCreateBuffer(context, CL_MEM_READ_WRITE, csize_t(2 * MaxSeqLen * EmbedDim * sizeof(float32)), nil, addr err)

  var promptToken: int32 = 1 # "O"
  var tokensGen: int32 = TokensToGen

  discard clSetKernelArg(kernel, 0, csize_t(sizeof(cl_mem)), addr embBuf)
  discard clSetKernelArg(kernel, 1, csize_t(sizeof(cl_mem)), addr qkvBuf)
  discard clSetKernelArg(kernel, 2, csize_t(sizeof(cl_mem)), addr outBuf)
  discard clSetKernelArg(kernel, 3, csize_t(sizeof(cl_mem)), addr ffn1Buf)
  discard clSetKernelArg(kernel, 4, csize_t(sizeof(cl_mem)), addr ffn2Buf)
  discard clSetKernelArg(kernel, 5, csize_t(sizeof(cl_mem)), addr headBuf)
  discard clSetKernelArg(kernel, 6, csize_t(sizeof(int32)), addr promptToken)
  discard clSetKernelArg(kernel, 7, csize_t(sizeof(int32)), addr tokensGen)
  discard clSetKernelArg(kernel, 8, csize_t(sizeof(cl_mem)), addr outTokensBuf)
  discard clSetKernelArg(kernel, 9, csize_t(sizeof(cl_mem)), addr kvCacheBuf)

  echo "\n======================================================================"
  echo fmt"[>] DISPARANDO GERAÇÃO AUTORREGRESSIVA TRANSFORMER NA GPU..."
  echo fmt"    Prompt Inicial: Token #{promptToken} -> '{vocab[promptToken]}'"
  echo fmt"    Geração Solicitada: {tokensGen} tokens gerados consecutivamente na VRAM"
  echo "    (A CPU entrega o controle e a GPU itera o Transformer sozinha)"
  echo "======================================================================"

  var globalWorkSize: csize_t = 64
  var localWorkSize: csize_t = 64
  var execEvent: cl_event

  let tStartHost = getMonoTime()
  err = clEnqueueNDRangeKernel(queue, kernel, 1, nil, addr globalWorkSize, addr localWorkSize, 0, nil, addr execEvent)
  if err != CL_SUCCESS:
    echo fmt"[-] Erro ao executar kernel: {err}"
    quit(1)

  discard clFinish(queue)
  let tEndHost = getMonoTime()

  var startNs: cl_ulong = 0
  var endNs: cl_ulong = 0
  discard clGetEventProfilingInfo(execEvent, CL_PROFILING_COMMAND_START, csize_t(sizeof(cl_ulong)), addr startNs, nil)
  discard clGetEventProfilingInfo(execEvent, CL_PROFILING_COMMAND_END, csize_t(sizeof(cl_ulong)), addr endNs, nil)
  let gpuSiliconMs = float(endNs - startNs) / 1_000_000.0
  let wallMs = (tEndHost - tStartHost).inNanoseconds.float / 1_000_000.0

  discard clEnqueueReadBuffer(queue, outTokensBuf, 1, 0, csize_t(outputTokens.len * sizeof(int32)), addr outputTokens[0], 0, nil, nil)

  echo "\n[TEXTO GERADO PELO TRANSFORMER DENTRO DA PLACA DE VÍDEO]:"
  var generatedText = ""
  for i in 0 .. tokensGen:
    let tid = outputTokens[i]
    let tokenStr = if tid >= 0 and tid < VocabSize: vocab[tid] else: fmt"[token_{tid}]"
    generatedText.add(tokenStr & " ")
    echo fmt"  Passo {i:2d} (Token #{tid:2d}): '{tokenStr}'"

  let cleanText = generatedText.strip()
  echo fmt"\n-> Frase Completa: '{cleanText}'"
  echo fmt"-> Tempo no Silício da GPU: {gpuSiliconMs:.2f} ms ({gpuSiliconMs / tokensGen.float:.3f} ms/token)"
  echo fmt"-> Velocidade de Geração:   {(tokensGen.float / (gpuSiliconMs / 1000.0)):.1f} tokens/segundo na GPU"
  echo fmt"-> Tempo de Parede Total:   {wallMs:.2f} ms"
  echo "✔ A CPU NÃO executou nenhum dos 12 passos de Self-Attention ou FFN."
  echo "✔ Todo o KV-Cache e os estados ocultos foram mantidos 100% na VRAM."

  discard clReleaseEvent(execEvent)
  discard clReleaseMemObject(embBuf)
  discard clReleaseMemObject(qkvBuf)
  discard clReleaseMemObject(outBuf)
  discard clReleaseMemObject(ffn1Buf)
  discard clReleaseMemObject(ffn2Buf)
  discard clReleaseMemObject(headBuf)
  discard clReleaseMemObject(outTokensBuf)
  discard clReleaseMemObject(kvCacheBuf)
  discard clReleaseKernel(kernel)
  discard clReleaseProgram(program)
  discard clReleaseCommandQueue(queue)
  discard clReleaseContext(context)

when isMainModule:
  runProof1()
