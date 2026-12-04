import opencl_wrapper, src/gguf_reader
import std/[streams, strformat, monotimes, times, tables, strutils, os, algorithm, math, json]

const
  MAX_ALLOWED_DIFF = 1e-4f
  MAX_ALLOWED_MEAN = 1e-5f
  MAX_SUPPORTED_TOKENS = 256
  MAX_CONTEXT_LIMIT = 512

type
  LayerOffsets = object
    attnNorm: uint64
    attnQ: uint64
    attnK: uint64
    attnV: uint64
    attnOut: uint64
    ffnNorm: uint64
    ffnGate: uint64
    ffnUp: uint64
    ffnDown: uint64

  Stats = object
    median: float64
    minVal: float64
    maxVal: float64
    stdDev: float64

  ParityReport = object
    prompt: string
    promptTokenCount: int
    promptTokenIds: seq[int32]
    tokenCount: int
    totalLogitsCompared: int
    maxDiff: float32
    maxDiffStep: int
    maxDiffVocab: int
    mae: float32
    nanCount: int
    infCount: int
    tokensMatch: bool
    generatedText: string
    generatedTokenIds: seq[int32]
    status: string

  ScenarioMetrics = object
    prompt: string
    promptTokenCount: int
    tokenCount: int
    commandsEnqueuedPerRun: int
    warmupRuns: int
    plannedRepetitions: int
    completedRepetitions: int
    successfulRepetitions: int
    failedRepetitions: int
    deterministicTokensAcrossReps: bool
    contextLength: int
    submitTimeMs: Stats
    siliconTimeMs: Stats
    waitTimeMs: Stats
    totalHostTimeMs: Stats
    siliconThroughput: Stats
    hostThroughput: Stats

template checkCl(call: untyped, actionName: string) =
  let cRet: cl_int = call
  if cRet != CL_SUCCESS:
    echo "[OPENCL FATAL FAIL-CLOSED] Falha na operação '", actionName, "'! Código retornado: ", cRet
    quit(1)

template checkNotNull[T](ptrVal: T, actionName: string) =
  if ptrVal == nil:
    echo "[OPENCL FATAL FAIL-CLOSED] Ponteiro nulo retornado em '", actionName, "'!"
    quit(1)

proc calcStats(samples: var seq[float64]): Stats =
  if samples.len == 0:
    return Stats(median: 0, minVal: 0, maxVal: 0, stdDev: 0)
  samples.sort()
  result.median = samples[samples.len div 2]
  result.minVal = samples[0]
  result.maxVal = samples[^1]
  var sum = 0.0
  for x in samples: sum += x
  let mean = sum / float64(samples.len)
  var varSum = 0.0
  for x in samples: varSum += (x - mean) * (x - mean)
  result.stdDev = sqrt(varSum / float64(samples.len))

proc cleanToken(s: string): string =
  result = s.replace("\xE2\x96\x81", " ")

proc tokenize(prompt: string, tokenMap: Table[string, int32]): seq[int32] =
  result = @[1'i32]
  if prompt.len == 0: return
  var formatted = prompt.replace(" ", "\xE2\x96\x81")
  if not formatted.startsWith("\xE2\x96\x81"):
    formatted = "\xE2\x96\x81" & formatted
  var i = 0
  while i < formatted.len:
    var matched = false
    for len in countdown(min(formatted.len - i, 32), 1):
      let piece = formatted[i ..< i + len]
      if tokenMap.hasKey(piece):
        result.add(tokenMap[piece])
        i += len
        matched = true
        break
    if not matched:
      i += 1

proc parseOutPath(): string =
  result = "metrics_e6.json"
  for arg in commandLineParams():
    if arg.startsWith("--out="):
      let p = arg[6 .. ^1].strip()
      if p.len == 0:
        echo "[FATAL] Flag --out= fornecida sem caminho."
        quit(1)
      result = p

proc main() =
  let outJsonPath = parseOutPath()
  echo "================================================================================"
  echo "  GPU-LLM-010 / FASE E6: ROBUSTEZ, ESCALABILIDADE E PARIDADE NUMÉRICA ESTRITA"
  echo "  Alvo: AMD Radeon RX 6600 (RDNA2 gfx1032, OpenCL 2.0)"
  echo "  Fail-Closed Rigoroso (0 descartes OpenCL) | Paridade L_inf < 1e-4 | Escalas: 5, 32, 128, 256"
  echo "  Arquivo de saída JSON: ", outJsonPath
  echo "================================================================================"

  if not initOpenCL():
    echo "[OPENCL FATAL] Não foi possível carregar OpenCL.dll"
    quit(1)

  var platform: cl_platform_id = nil
  var numP: cl_uint = 0
  checkCl(clGetPlatformIDs(1, addr platform, addr numP), "clGetPlatformIDs")
  if numP < 1:
    echo "[OPENCL FATAL FAIL-CLOSED] Nenhuma plataforma OpenCL encontrada (numP=", numP, ")."
    quit(1)
  checkNotNull(platform, "platform")

  var device: cl_device_id = nil
  var numD: cl_uint = 0
  checkCl(clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, 1, addr device, addr numD), "clGetDeviceIDs")
  if numD < 1:
    echo "[OPENCL FATAL FAIL-CLOSED] Nenhum dispositivo GPU OpenCL encontrado (numD=", numD, ")."
    quit(1)
  checkNotNull(device, "device")

  var devNameBuf = newSeq[char](256)
  var nameLen: csize_t = 0
  checkCl(clGetDeviceInfo(device, CL_DEVICE_NAME, 256, addr devNameBuf[0], addr nameLen), "clGetDeviceInfo(CL_DEVICE_NAME)")
  if nameLen == 0:
    echo "[OPENCL FATAL FAIL-CLOSED] clGetDeviceInfo(CL_DEVICE_NAME) retornou tamanho 0."
    quit(1)
  let devNameStr = $cast[cstring](addr devNameBuf[0])
  echo fmt"[+] Dispositivo GPU Detectado: {devNameStr}"

  var err: cl_int = 0
  var context = clCreateContext(nil, 1, addr device, nil, nil, addr err)
  checkCl(err, "clCreateContext")
  checkNotNull(context, "context")

  var queue = clCreateCommandQueue(context, device, CL_QUEUE_PROFILING_ENABLE, addr err)
  checkCl(err, "clCreateCommandQueue")
  checkNotNull(queue, "queue")

  let modelPath = "models/tinyllama-1.1b-chat-v1.0.Q8_0.gguf"
  if not fileExists(modelPath):
    echo "[!] Erro: Arquivo do modelo não encontrado: ", modelPath
    quit(1)

  echo "[*] Inspecionando metadados GGUF..."
  let modelInfo = inspectLlamaGguf(modelPath)
  echo fmt"[+] Modelo carregado: {modelInfo.arch}, Camadas: {modelInfo.blockCount}, Dim: {modelInfo.embeddingLength}, Vocab: {modelInfo.tokens.len}"

  var tokenMap = initTable[string, int32]()
  for idx, tok in modelInfo.tokens:
    tokenMap[tok] = int32(idx)

  let totalModelBytes = uint64(getFileSize(modelPath))
  if totalModelBytes == 0:
    echo "[FATAL FAIL-CLOSED] Arquivo do modelo está vazio."
    quit(1)
  echo fmt"[*] Alocando {totalModelBytes div (1024*1024)} MB na VRAM da RX 6600..."
  var weightsVramBuf = clCreateBuffer(context, CL_MEM_READ_ONLY, csize_t(totalModelBytes), nil, addr err)
  checkCl(err, "clCreateBuffer(weightsVramBuf)")
  checkNotNull(weightsVramBuf, "weightsVramBuf")

  # Streaming DMA com verificação fail-closed
  echo "[*] Realizando streaming DMA do modelo para a VRAM..."
  let fs = newFileStream(modelPath, fmRead)
  checkNotNull(fs, "openFileStream(modelPath)")
  let chunkSize = 64 * 1024 * 1024
  var chunkBuf = newSeq[uint8](chunkSize)
  var uploadedBytes: uint64 = 0
  while uploadedBytes < totalModelBytes:
    let toRead = int(min(uint64(chunkSize), totalModelBytes - uploadedBytes))
    let bytesRead = fs.readData(addr chunkBuf[0], toRead)
    if bytesRead <= 0:
      echo "[FATAL FAIL-CLOSED] Leitura truncada do arquivo GGUF em offset ", uploadedBytes
      quit(1)
    checkCl(clEnqueueWriteBuffer(queue, weightsVramBuf, 1, csize_t(uploadedBytes), csize_t(bytesRead), addr chunkBuf[0], 0, nil, nil), "clEnqueueWriteBuffer(weightsChunk)")
    uploadedBytes += uint64(bytesRead)
  fs.close()
  if uploadedBytes != totalModelBytes:
    echo "[FATAL FAIL-CLOSED] Bytes carregados (", uploadedBytes, ") diferem do tamanho do modelo (", totalModelBytes, ")."
    quit(1)
  checkCl(clFinish(queue), "clFinish(weightsUpload)")
  echo fmt"[+] Streaming DMA concluído com sucesso: {uploadedBytes div (1024*1024)} MB na VRAM."

  # Compilar Fase C (Referência Canônica para Paridade de Logits)
  echo "[*] Compilando kernel Fase C (kernels/tinyllama_phase_c.cl)..."
  let srcC = readFile("kernels/tinyllama_phase_c.cl")
  var cSrcC = srcC.cstring
  var srcLenC = csize_t(srcC.len)
  var progC = clCreateProgramWithSource(context, 1, cast[cstringArray](addr cSrcC), addr srcLenC, addr err)
  checkCl(err, "clCreateProgramWithSource(progC)")
  checkNotNull(progC, "progC")
  let buildErrC = clBuildProgram(progC, 1, addr device, nil, nil, nil)
  if buildErrC != CL_SUCCESS:
    var logSize: csize_t = 0
    checkCl(clGetProgramBuildInfo(progC, device, CL_PROGRAM_BUILD_LOG, 0, nil, addr logSize), "clGetProgramBuildInfo(progC, size)")
    var log = newString(int(logSize) + 1)
    if logSize > 0:
      checkCl(clGetProgramBuildInfo(progC, device, CL_PROGRAM_BUILD_LOG, logSize, addr log[0], nil), "clGetProgramBuildInfo(progC, log)")
    echo "[OPENCL FATAL FAIL-CLOSED] Falha de compilação em kernels/tinyllama_phase_c.cl (err=", buildErrC, "):\n", cast[cstring](addr log[0])
    quit(1)

  var kEmbedC   = clCreateKernel(progC, "k_embed_token", addr err); checkCl(err, "clCreateKernel(kEmbedC)"); checkNotNull(kEmbedC, "kEmbedC")
  var kRmsnormC = clCreateKernel(progC, "k_rmsnorm", addr err); checkCl(err, "clCreateKernel(kRmsnormC)"); checkNotNull(kRmsnormC, "kRmsnormC")
  var kQkvC     = clCreateKernel(progC, "k_matmul_qkv_fused", addr err); checkCl(err, "clCreateKernel(kQkvC)"); checkNotNull(kQkvC, "kQkvC")
  var kRopeC    = clCreateKernel(progC, "k_rope", addr err); checkCl(err, "clCreateKernel(kRopeC)"); checkNotNull(kRopeC, "kRopeC")
  var kAttnC    = clCreateKernel(progC, "k_gqa_attention_parallel", addr err); checkCl(err, "clCreateKernel(kAttnC)"); checkNotNull(kAttnC, "kAttnC")
  var kMatmulC  = clCreateKernel(progC, "k_matmul_q8", addr err); checkCl(err, "clCreateKernel(kMatmulC)"); checkNotNull(kMatmulC, "kMatmulC")
  var kResAddC  = clCreateKernel(progC, "k_residual_add", addr err); checkCl(err, "clCreateKernel(kResAddC)"); checkNotNull(kResAddC, "kResAddC")
  var kFfnC     = clCreateKernel(progC, "k_fused_gate_up_swiglu", addr err); checkCl(err, "clCreateKernel(kFfnC)"); checkNotNull(kFfnC, "kFfnC")

  # Compilar Fase E6 (Residente com Operadores Otimizados e Fail-Closed)
  echo "[*] Compilando kernels Fase E6 (kernels/tinyllama_phase_e6.cl)..."
  let srcE6 = readFile("kernels/tinyllama_phase_e6.cl")
  var cSrcE6 = srcE6.cstring
  var srcLenE6 = csize_t(srcE6.len)
  var progE6 = clCreateProgramWithSource(context, 1, cast[cstringArray](addr cSrcE6), addr srcLenE6, addr err)
  checkCl(err, "clCreateProgramWithSource(progE6)")
  checkNotNull(progE6, "progE6")
  let buildErrE6 = clBuildProgram(progE6, 1, addr device, nil, nil, nil)
  if buildErrE6 != CL_SUCCESS:
    var logSize: csize_t = 0
    checkCl(clGetProgramBuildInfo(progE6, device, CL_PROGRAM_BUILD_LOG, 0, nil, addr logSize), "clGetProgramBuildInfo(progE6, size)")
    var log = newString(int(logSize) + 1)
    if logSize > 0:
      checkCl(clGetProgramBuildInfo(progE6, device, CL_PROGRAM_BUILD_LOG, logSize, addr log[0], nil), "clGetProgramBuildInfo(progE6, log)")
    echo "[OPENCL FATAL FAIL-CLOSED] Falha de compilação em kernels/tinyllama_phase_e6.cl (err=", buildErrE6, "):\n", cast[cstring](addr log[0])
    quit(1)

  var kEmbedVramE6 = clCreateKernel(progE6, "k_embed_token_vram_e6", addr err); checkCl(err, "clCreateKernel(kEmbedVramE6)"); checkNotNull(kEmbedVramE6, "kEmbedVramE6")
  var kEmbedScalE6 = clCreateKernel(progE6, "k_embed_token_scalar_e6", addr err); checkCl(err, "clCreateKernel(kEmbedScalE6)"); checkNotNull(kEmbedScalE6, "kEmbedScalE6")
  var kRmsnormE6   = clCreateKernel(progE6, "k_rmsnorm_e6", addr err); checkCl(err, "clCreateKernel(kRmsnormE6)"); checkNotNull(kRmsnormE6, "kRmsnormE6")
  var kQkvE6       = clCreateKernel(progE6, "k_matmul_qkv_fused_e6", addr err); checkCl(err, "clCreateKernel(kQkvE6)"); checkNotNull(kQkvE6, "kQkvE6")
  var kRopeE6      = clCreateKernel(progE6, "k_rope_e6", addr err); checkCl(err, "clCreateKernel(kRopeE6)"); checkNotNull(kRopeE6, "kRopeE6")
  var kAttnE6      = clCreateKernel(progE6, "k_gqa_attention_parallel_e6", addr err); checkCl(err, "clCreateKernel(kAttnE6)"); checkNotNull(kAttnE6, "kAttnE6")
  var kMatmulE6    = clCreateKernel(progE6, "k_matmul_q8_e6", addr err); checkCl(err, "clCreateKernel(kMatmulE6)"); checkNotNull(kMatmulE6, "kMatmulE6")
  var kResAddE6    = clCreateKernel(progE6, "k_residual_add_e6", addr err); checkCl(err, "clCreateKernel(kResAddE6)"); checkNotNull(kResAddE6, "kResAddE6")
  var kFfnE6       = clCreateKernel(progE6, "k_fused_gate_up_swiglu_e6", addr err); checkCl(err, "clCreateKernel(kFfnE6)"); checkNotNull(kFfnE6, "kFfnE6")
  var kArgmaxE6    = clCreateKernel(progE6, "k_sample_argmax_and_advance_e6", addr err); checkCl(err, "clCreateKernel(kArgmaxE6)"); checkNotNull(kArgmaxE6, "kArgmaxE6")

  # Mapear offsets das 22 camadas
  var layers = newSeq[LayerOffsets](22)
  for l in 0 ..< 22:
    layers[l].attnNorm = modelInfo.dataOffset + modelInfo.tensors[fmt"blk.{l}.attn_norm.weight"].offset
    layers[l].attnQ    = modelInfo.dataOffset + modelInfo.tensors[fmt"blk.{l}.attn_q.weight"].offset
    layers[l].attnK    = modelInfo.dataOffset + modelInfo.tensors[fmt"blk.{l}.attn_k.weight"].offset
    layers[l].attnV    = modelInfo.dataOffset + modelInfo.tensors[fmt"blk.{l}.attn_v.weight"].offset
    layers[l].attnOut  = modelInfo.dataOffset + modelInfo.tensors[fmt"blk.{l}.attn_output.weight"].offset
    layers[l].ffnNorm  = modelInfo.dataOffset + modelInfo.tensors[fmt"blk.{l}.ffn_norm.weight"].offset
    layers[l].ffnGate  = modelInfo.dataOffset + modelInfo.tensors[fmt"blk.{l}.ffn_gate.weight"].offset
    layers[l].ffnUp    = modelInfo.dataOffset + modelInfo.tensors[fmt"blk.{l}.ffn_up.weight"].offset
    layers[l].ffnDown  = modelInfo.dataOffset + modelInfo.tensors[fmt"blk.{l}.ffn_down.weight"].offset

  var offEmbd     = modelInfo.dataOffset + modelInfo.tensors["token_embd.weight"].offset
  var offOutNorm  = modelInfo.dataOffset + modelInfo.tensors["output_norm.weight"].offset
  var offOut      = modelInfo.dataOffset + modelInfo.tensors["output.weight"].offset

  let dim: int32 = 2048
  let hiddenDim: int32 = 5632
  let vocabSize: int32 = 32000
  let kvCacheBytes = 22 * 2 * 512 * 256 * 4 # 23.068.672 bytes (23 MB)

  # Buffers VRAM Fase C
  var bufX_C       = clCreateBuffer(context, CL_MEM_READ_WRITE, csize_t(dim * 4), nil, addr err); checkCl(err, "bufX_C"); checkNotNull(bufX_C, "bufX_C")
  var bufNormX_C   = clCreateBuffer(context, CL_MEM_READ_WRITE, csize_t(dim * 4), nil, addr err); checkCl(err, "bufNormX_C"); checkNotNull(bufNormX_C, "bufNormX_C")
  var bufQ_C       = clCreateBuffer(context, CL_MEM_READ_WRITE, 2048 * 4, nil, addr err); checkCl(err, "bufQ_C"); checkNotNull(bufQ_C, "bufQ_C")
  var bufK_C       = clCreateBuffer(context, CL_MEM_READ_WRITE, 256 * 4, nil, addr err); checkCl(err, "bufK_C"); checkNotNull(bufK_C, "bufK_C")
  var bufV_C       = clCreateBuffer(context, CL_MEM_READ_WRITE, 256 * 4, nil, addr err); checkCl(err, "bufV_C"); checkNotNull(bufV_C, "bufV_C")
  var bufKvCache_C = clCreateBuffer(context, CL_MEM_READ_WRITE, csize_t(kvCacheBytes), nil, addr err); checkCl(err, "bufKvCache_C"); checkNotNull(bufKvCache_C, "bufKvCache_C")
  var bufAttOut_C  = clCreateBuffer(context, CL_MEM_READ_WRITE, csize_t(dim * 4), nil, addr err); checkCl(err, "bufAttOut_C"); checkNotNull(bufAttOut_C, "bufAttOut_C")
  var bufXProj_C   = clCreateBuffer(context, CL_MEM_READ_WRITE, csize_t(dim * 4), nil, addr err); checkCl(err, "bufXProj_C"); checkNotNull(bufXProj_C, "bufXProj_C")
  var bufFfnAct_C  = clCreateBuffer(context, CL_MEM_READ_WRITE, csize_t(hiddenDim * 4), nil, addr err); checkCl(err, "bufFfnAct_C"); checkNotNull(bufFfnAct_C, "bufFfnAct_C")
  var bufLogits_C  = clCreateBuffer(context, CL_MEM_READ_WRITE, csize_t(vocabSize * 4), nil, addr err); checkCl(err, "bufLogits_C"); checkNotNull(bufLogits_C, "bufLogits_C")

  # Buffers VRAM Fase E6 (Capacidade para até MAX_SUPPORTED_TOKENS = 256)
  var bufX_E6          = clCreateBuffer(context, CL_MEM_READ_WRITE, csize_t(dim * 4), nil, addr err); checkCl(err, "bufX_E6"); checkNotNull(bufX_E6, "bufX_E6")
  var bufNormX_E6      = clCreateBuffer(context, CL_MEM_READ_WRITE, csize_t(dim * 4), nil, addr err); checkCl(err, "bufNormX_E6"); checkNotNull(bufNormX_E6, "bufNormX_E6")
  var bufQ_E6          = clCreateBuffer(context, CL_MEM_READ_WRITE, 2048 * 4, nil, addr err); checkCl(err, "bufQ_E6"); checkNotNull(bufQ_E6, "bufQ_E6")
  var bufK_E6          = clCreateBuffer(context, CL_MEM_READ_WRITE, 256 * 4, nil, addr err); checkCl(err, "bufK_E6"); checkNotNull(bufK_E6, "bufK_E6")
  var bufV_E6          = clCreateBuffer(context, CL_MEM_READ_WRITE, 256 * 4, nil, addr err); checkCl(err, "bufV_E6"); checkNotNull(bufV_E6, "bufV_E6")
  var bufKvCache_E6    = clCreateBuffer(context, CL_MEM_READ_WRITE, csize_t(kvCacheBytes), nil, addr err); checkCl(err, "bufKvCache_E6"); checkNotNull(bufKvCache_E6, "bufKvCache_E6")
  var bufAttOut_E6     = clCreateBuffer(context, CL_MEM_READ_WRITE, csize_t(dim * 4), nil, addr err); checkCl(err, "bufAttOut_E6"); checkNotNull(bufAttOut_E6, "bufAttOut_E6")
  var bufXProj_E6      = clCreateBuffer(context, CL_MEM_READ_WRITE, csize_t(dim * 4), nil, addr err); checkCl(err, "bufXProj_E6"); checkNotNull(bufXProj_E6, "bufXProj_E6")
  var bufFfnAct_E6     = clCreateBuffer(context, CL_MEM_READ_WRITE, csize_t(hiddenDim * 4), nil, addr err); checkCl(err, "bufFfnAct_E6"); checkNotNull(bufFfnAct_E6, "bufFfnAct_E6")
  var bufLogits_E6     = clCreateBuffer(context, CL_MEM_READ_WRITE, csize_t(vocabSize * 4), nil, addr err); checkCl(err, "bufLogits_E6"); checkNotNull(bufLogits_E6, "bufLogits_E6")
  var bufCurrTok_E6    = clCreateBuffer(context, CL_MEM_READ_WRITE, 4, nil, addr err); checkCl(err, "bufCurrTok_E6"); checkNotNull(bufCurrTok_E6, "bufCurrTok_E6")
  var bufHistory_E6    = clCreateBuffer(context, CL_MEM_READ_WRITE, csize_t(MAX_SUPPORTED_TOKENS * 4), nil, addr err); checkCl(err, "bufHistory_E6"); checkNotNull(bufHistory_E6, "bufHistory_E6")
  var bufLogitsHist_E6 = clCreateBuffer(context, CL_MEM_READ_WRITE, csize_t(MAX_SUPPORTED_TOKENS * vocabSize * 4), nil, addr err); checkCl(err, "bufLogitsHist_E6"); checkNotNull(bufLogitsHist_E6, "bufLogitsHist_E6")

  var dimVar = dim
  var hiddenDimVar = hiddenDim
  var vocabVar = vocabSize
  var gDim: csize_t = csize_t(dim)
  var l256: csize_t = 256
  var gQkv: csize_t = 2560
  var gRope: csize_t = 32
  var gAttn: csize_t = 32 * 32
  var lAttn: csize_t = 32
  var gFfn: csize_t = csize_t(hiddenDim)
  var gVocab: csize_t = csize_t(vocabSize)

  # Procedimento para despachar 1 camada na Fase C com Fail-Closed
  proc dispatchLayerPhaseC(l: int32, pos: int32) =
    checkCl(clSetKernelArg(kRmsnormC, 0, csize_t(sizeof(cl_mem)), addr bufNormX_C), "kRmsnormC:0")
    checkCl(clSetKernelArg(kRmsnormC, 1, csize_t(sizeof(cl_mem)), addr bufX_C), "kRmsnormC:1")
    checkCl(clSetKernelArg(kRmsnormC, 2, csize_t(sizeof(cl_mem)), addr weightsVramBuf), "kRmsnormC:2")
    checkCl(clSetKernelArg(kRmsnormC, 3, csize_t(sizeof(uint64)), addr layers[l].attnNorm), "kRmsnormC:3")
    checkCl(clSetKernelArg(kRmsnormC, 4, csize_t(sizeof(int32)), addr dimVar), "kRmsnormC:4")
    checkCl(clEnqueueNDRangeKernel(queue, kRmsnormC, 1, nil, addr gDim, nil, 0, nil, nil), "kRmsnormC:enqueue")

    checkCl(clSetKernelArg(kQkvC, 0, csize_t(sizeof(cl_mem)), addr bufQ_C), "kQkvC:0")
    checkCl(clSetKernelArg(kQkvC, 1, csize_t(sizeof(cl_mem)), addr bufK_C), "kQkvC:1")
    checkCl(clSetKernelArg(kQkvC, 2, csize_t(sizeof(cl_mem)), addr bufV_C), "kQkvC:2")
    checkCl(clSetKernelArg(kQkvC, 3, csize_t(sizeof(cl_mem)), addr bufNormX_C), "kQkvC:3")
    checkCl(clSetKernelArg(kQkvC, 4, csize_t(sizeof(cl_mem)), addr weightsVramBuf), "kQkvC:4")
    checkCl(clSetKernelArg(kQkvC, 5, csize_t(sizeof(uint64)), addr layers[l].attnQ), "kQkvC:5")
    checkCl(clSetKernelArg(kQkvC, 6, csize_t(sizeof(uint64)), addr layers[l].attnK), "kQkvC:6")
    checkCl(clSetKernelArg(kQkvC, 7, csize_t(sizeof(uint64)), addr layers[l].attnV), "kQkvC:7")
    checkCl(clSetKernelArg(kQkvC, 8, csize_t(sizeof(int32)), addr dimVar), "kQkvC:8")
    checkCl(clEnqueueNDRangeKernel(queue, kQkvC, 1, nil, addr gQkv, nil, 0, nil, nil), "kQkvC:enqueue")

    var lVar = l
    var posVar = pos
    checkCl(clSetKernelArg(kRopeC, 0, csize_t(sizeof(cl_mem)), addr bufQ_C), "kRopeC:0")
    checkCl(clSetKernelArg(kRopeC, 1, csize_t(sizeof(cl_mem)), addr bufK_C), "kRopeC:1")
    checkCl(clSetKernelArg(kRopeC, 2, csize_t(sizeof(cl_mem)), addr bufV_C), "kRopeC:2")
    checkCl(clSetKernelArg(kRopeC, 3, csize_t(sizeof(cl_mem)), addr bufKvCache_C), "kRopeC:3")
    checkCl(clSetKernelArg(kRopeC, 4, csize_t(sizeof(int32)), addr lVar), "kRopeC:4")
    checkCl(clSetKernelArg(kRopeC, 5, csize_t(sizeof(int32)), addr posVar), "kRopeC:5")
    checkCl(clEnqueueNDRangeKernel(queue, kRopeC, 1, nil, addr gRope, nil, 0, nil, nil), "kRopeC:enqueue")

    checkCl(clSetKernelArg(kAttnC, 0, csize_t(sizeof(cl_mem)), addr bufAttOut_C), "kAttnC:0")
    checkCl(clSetKernelArg(kAttnC, 1, csize_t(sizeof(cl_mem)), addr bufQ_C), "kAttnC:1")
    checkCl(clSetKernelArg(kAttnC, 2, csize_t(sizeof(cl_mem)), addr bufKvCache_C), "kAttnC:2")
    checkCl(clSetKernelArg(kAttnC, 3, csize_t(sizeof(int32)), addr lVar), "kAttnC:3")
    checkCl(clSetKernelArg(kAttnC, 4, csize_t(sizeof(int32)), addr posVar), "kAttnC:4")
    checkCl(clEnqueueNDRangeKernel(queue, kAttnC, 1, nil, addr gAttn, addr lAttn, 0, nil, nil), "kAttnC:enqueue")

    checkCl(clSetKernelArg(kMatmulC, 0, csize_t(sizeof(cl_mem)), addr bufXProj_C), "kMatmulC:0")
    checkCl(clSetKernelArg(kMatmulC, 1, csize_t(sizeof(cl_mem)), addr bufAttOut_C), "kMatmulC:1")
    checkCl(clSetKernelArg(kMatmulC, 2, csize_t(sizeof(cl_mem)), addr weightsVramBuf), "kMatmulC:2")
    checkCl(clSetKernelArg(kMatmulC, 3, csize_t(sizeof(uint64)), addr layers[l].attnOut), "kMatmulC:3")
    checkCl(clSetKernelArg(kMatmulC, 4, csize_t(sizeof(int32)), addr dimVar), "kMatmulC:4")
    checkCl(clSetKernelArg(kMatmulC, 5, csize_t(sizeof(int32)), addr dimVar), "kMatmulC:5")
    checkCl(clEnqueueNDRangeKernel(queue, kMatmulC, 1, nil, addr gDim, nil, 0, nil, nil), "kMatmulC:enqueue")

    checkCl(clSetKernelArg(kResAddC, 0, csize_t(sizeof(cl_mem)), addr bufX_C), "kResAddC:0")
    checkCl(clSetKernelArg(kResAddC, 1, csize_t(sizeof(cl_mem)), addr bufXProj_C), "kResAddC:1")
    checkCl(clSetKernelArg(kResAddC, 2, csize_t(sizeof(int32)), addr dimVar), "kResAddC:2")
    checkCl(clEnqueueNDRangeKernel(queue, kResAddC, 1, nil, addr gDim, nil, 0, nil, nil), "kResAddC:enqueue")

    checkCl(clSetKernelArg(kRmsnormC, 0, csize_t(sizeof(cl_mem)), addr bufNormX_C), "kRmsnormC2:0")
    checkCl(clSetKernelArg(kRmsnormC, 1, csize_t(sizeof(cl_mem)), addr bufX_C), "kRmsnormC2:1")
    checkCl(clSetKernelArg(kRmsnormC, 2, csize_t(sizeof(cl_mem)), addr weightsVramBuf), "kRmsnormC2:2")
    checkCl(clSetKernelArg(kRmsnormC, 3, csize_t(sizeof(uint64)), addr layers[l].ffnNorm), "kRmsnormC2:3")
    checkCl(clSetKernelArg(kRmsnormC, 4, csize_t(sizeof(int32)), addr dimVar), "kRmsnormC2:4")
    checkCl(clEnqueueNDRangeKernel(queue, kRmsnormC, 1, nil, addr gDim, nil, 0, nil, nil), "kRmsnormC2:enqueue")

    checkCl(clSetKernelArg(kFfnC, 0, csize_t(sizeof(cl_mem)), addr bufFfnAct_C), "kFfnC:0")
    checkCl(clSetKernelArg(kFfnC, 1, csize_t(sizeof(cl_mem)), addr bufNormX_C), "kFfnC:1")
    checkCl(clSetKernelArg(kFfnC, 2, csize_t(sizeof(cl_mem)), addr weightsVramBuf), "kFfnC:2")
    checkCl(clSetKernelArg(kFfnC, 3, csize_t(sizeof(uint64)), addr layers[l].ffnGate), "kFfnC:3")
    checkCl(clSetKernelArg(kFfnC, 4, csize_t(sizeof(uint64)), addr layers[l].ffnUp), "kFfnC:4")
    checkCl(clSetKernelArg(kFfnC, 5, csize_t(sizeof(int32)), addr dimVar), "kFfnC:5")
    checkCl(clEnqueueNDRangeKernel(queue, kFfnC, 1, nil, addr gFfn, nil, 0, nil, nil), "kFfnC:enqueue")

    checkCl(clSetKernelArg(kMatmulC, 0, csize_t(sizeof(cl_mem)), addr bufXProj_C), "kMatmulC2:0")
    checkCl(clSetKernelArg(kMatmulC, 1, csize_t(sizeof(cl_mem)), addr bufFfnAct_C), "kMatmulC2:1")
    checkCl(clSetKernelArg(kMatmulC, 2, csize_t(sizeof(cl_mem)), addr weightsVramBuf), "kMatmulC2:2")
    checkCl(clSetKernelArg(kMatmulC, 3, csize_t(sizeof(uint64)), addr layers[l].ffnDown), "kMatmulC2:3")
    checkCl(clSetKernelArg(kMatmulC, 4, csize_t(sizeof(int32)), addr dimVar), "kMatmulC2:4")
    checkCl(clSetKernelArg(kMatmulC, 5, csize_t(sizeof(int32)), addr hiddenDimVar), "kMatmulC2:5")
    checkCl(clEnqueueNDRangeKernel(queue, kMatmulC, 1, nil, addr gDim, nil, 0, nil, nil), "kMatmulC2:enqueue")

    checkCl(clSetKernelArg(kResAddC, 0, csize_t(sizeof(cl_mem)), addr bufX_C), "kResAddC2:0")
    checkCl(clSetKernelArg(kResAddC, 1, csize_t(sizeof(cl_mem)), addr bufXProj_C), "kResAddC2:1")
    checkCl(clSetKernelArg(kResAddC, 2, csize_t(sizeof(int32)), addr dimVar), "kResAddC2:2")
    checkCl(clEnqueueNDRangeKernel(queue, kResAddC, 1, nil, addr gDim, nil, 0, nil, nil), "kResAddC2:enqueue")

  # Procedimento para despachar 1 camada na Fase E6 com Fail-Closed
  proc dispatchLayerPhaseE6(l: int32, pos: int32) =
    checkCl(clSetKernelArg(kRmsnormE6, 0, csize_t(sizeof(cl_mem)), addr bufNormX_E6), "kRmsnormE6:0")
    checkCl(clSetKernelArg(kRmsnormE6, 1, csize_t(sizeof(cl_mem)), addr bufX_E6), "kRmsnormE6:1")
    checkCl(clSetKernelArg(kRmsnormE6, 2, csize_t(sizeof(cl_mem)), addr weightsVramBuf), "kRmsnormE6:2")
    checkCl(clSetKernelArg(kRmsnormE6, 3, csize_t(sizeof(uint64)), addr layers[l].attnNorm), "kRmsnormE6:3")
    checkCl(clSetKernelArg(kRmsnormE6, 4, csize_t(sizeof(int32)), addr dimVar), "kRmsnormE6:4")
    checkCl(clEnqueueNDRangeKernel(queue, kRmsnormE6, 1, nil, addr gDim, nil, 0, nil, nil), "kRmsnormE6:enqueue")

    checkCl(clSetKernelArg(kQkvE6, 0, csize_t(sizeof(cl_mem)), addr bufQ_E6), "kQkvE6:0")
    checkCl(clSetKernelArg(kQkvE6, 1, csize_t(sizeof(cl_mem)), addr bufK_E6), "kQkvE6:1")
    checkCl(clSetKernelArg(kQkvE6, 2, csize_t(sizeof(cl_mem)), addr bufV_E6), "kQkvE6:2")
    checkCl(clSetKernelArg(kQkvE6, 3, csize_t(sizeof(cl_mem)), addr bufNormX_E6), "kQkvE6:3")
    checkCl(clSetKernelArg(kQkvE6, 4, csize_t(sizeof(cl_mem)), addr weightsVramBuf), "kQkvE6:4")
    checkCl(clSetKernelArg(kQkvE6, 5, csize_t(sizeof(uint64)), addr layers[l].attnQ), "kQkvE6:5")
    checkCl(clSetKernelArg(kQkvE6, 6, csize_t(sizeof(uint64)), addr layers[l].attnK), "kQkvE6:6")
    checkCl(clSetKernelArg(kQkvE6, 7, csize_t(sizeof(uint64)), addr layers[l].attnV), "kQkvE6:7")
    checkCl(clSetKernelArg(kQkvE6, 8, csize_t(sizeof(int32)), addr dimVar), "kQkvE6:8")
    checkCl(clEnqueueNDRangeKernel(queue, kQkvE6, 1, nil, addr gQkv, addr l256, 0, nil, nil), "kQkvE6:enqueue")

    var lVar = l
    var posVar = pos
    checkCl(clSetKernelArg(kRopeE6, 0, csize_t(sizeof(cl_mem)), addr bufQ_E6), "kRopeE6:0")
    checkCl(clSetKernelArg(kRopeE6, 1, csize_t(sizeof(cl_mem)), addr bufK_E6), "kRopeE6:1")
    checkCl(clSetKernelArg(kRopeE6, 2, csize_t(sizeof(cl_mem)), addr bufV_E6), "kRopeE6:2")
    checkCl(clSetKernelArg(kRopeE6, 3, csize_t(sizeof(cl_mem)), addr bufKvCache_E6), "kRopeE6:3")
    checkCl(clSetKernelArg(kRopeE6, 4, csize_t(sizeof(int32)), addr lVar), "kRopeE6:4")
    checkCl(clSetKernelArg(kRopeE6, 5, csize_t(sizeof(int32)), addr posVar), "kRopeE6:5")
    checkCl(clEnqueueNDRangeKernel(queue, kRopeE6, 1, nil, addr gRope, nil, 0, nil, nil), "kRopeE6:enqueue")

    checkCl(clSetKernelArg(kAttnE6, 0, csize_t(sizeof(cl_mem)), addr bufAttOut_E6), "kAttnE6:0")
    checkCl(clSetKernelArg(kAttnE6, 1, csize_t(sizeof(cl_mem)), addr bufQ_E6), "kAttnE6:1")
    checkCl(clSetKernelArg(kAttnE6, 2, csize_t(sizeof(cl_mem)), addr bufKvCache_E6), "kAttnE6:2")
    checkCl(clSetKernelArg(kAttnE6, 3, csize_t(sizeof(int32)), addr lVar), "kAttnE6:3")
    checkCl(clSetKernelArg(kAttnE6, 4, csize_t(sizeof(int32)), addr posVar), "kAttnE6:4")
    checkCl(clEnqueueNDRangeKernel(queue, kAttnE6, 1, nil, addr gAttn, addr lAttn, 0, nil, nil), "kAttnE6:enqueue")

    checkCl(clSetKernelArg(kMatmulE6, 0, csize_t(sizeof(cl_mem)), addr bufXProj_E6), "kMatmulE6:0")
    checkCl(clSetKernelArg(kMatmulE6, 1, csize_t(sizeof(cl_mem)), addr bufAttOut_E6), "kMatmulE6:1")
    checkCl(clSetKernelArg(kMatmulE6, 2, csize_t(sizeof(cl_mem)), addr weightsVramBuf), "kMatmulE6:2")
    checkCl(clSetKernelArg(kMatmulE6, 3, csize_t(sizeof(uint64)), addr layers[l].attnOut), "kMatmulE6:3")
    checkCl(clSetKernelArg(kMatmulE6, 4, csize_t(sizeof(int32)), addr dimVar), "kMatmulE6:4")
    checkCl(clSetKernelArg(kMatmulE6, 5, csize_t(sizeof(int32)), addr dimVar), "kMatmulE6:5")
    checkCl(clEnqueueNDRangeKernel(queue, kMatmulE6, 1, nil, addr gDim, nil, 0, nil, nil), "kMatmulE6:enqueue")

    checkCl(clSetKernelArg(kResAddE6, 0, csize_t(sizeof(cl_mem)), addr bufX_E6), "kResAddE6:0")
    checkCl(clSetKernelArg(kResAddE6, 1, csize_t(sizeof(cl_mem)), addr bufXProj_E6), "kResAddE6:1")
    checkCl(clSetKernelArg(kResAddE6, 2, csize_t(sizeof(int32)), addr dimVar), "kResAddE6:2")
    checkCl(clEnqueueNDRangeKernel(queue, kResAddE6, 1, nil, addr gDim, nil, 0, nil, nil), "kResAddE6:enqueue")

    checkCl(clSetKernelArg(kRmsnormE6, 0, csize_t(sizeof(cl_mem)), addr bufNormX_E6), "kRmsnormE62:0")
    checkCl(clSetKernelArg(kRmsnormE6, 1, csize_t(sizeof(cl_mem)), addr bufX_E6), "kRmsnormE62:1")
    checkCl(clSetKernelArg(kRmsnormE6, 2, csize_t(sizeof(cl_mem)), addr weightsVramBuf), "kRmsnormE62:2")
    checkCl(clSetKernelArg(kRmsnormE6, 3, csize_t(sizeof(uint64)), addr layers[l].ffnNorm), "kRmsnormE62:3")
    checkCl(clSetKernelArg(kRmsnormE6, 4, csize_t(sizeof(int32)), addr dimVar), "kRmsnormE62:4")
    checkCl(clEnqueueNDRangeKernel(queue, kRmsnormE6, 1, nil, addr gDim, nil, 0, nil, nil), "kRmsnormE62:enqueue")

    checkCl(clSetKernelArg(kFfnE6, 0, csize_t(sizeof(cl_mem)), addr bufFfnAct_E6), "kFfnE6:0")
    checkCl(clSetKernelArg(kFfnE6, 1, csize_t(sizeof(cl_mem)), addr bufNormX_E6), "kFfnE6:1")
    checkCl(clSetKernelArg(kFfnE6, 2, csize_t(sizeof(cl_mem)), addr weightsVramBuf), "kFfnE6:2")
    checkCl(clSetKernelArg(kFfnE6, 3, csize_t(sizeof(uint64)), addr layers[l].ffnGate), "kFfnE6:3")
    checkCl(clSetKernelArg(kFfnE6, 4, csize_t(sizeof(uint64)), addr layers[l].ffnUp), "kFfnE6:4")
    checkCl(clSetKernelArg(kFfnE6, 5, csize_t(sizeof(int32)), addr dimVar), "kFfnE6:5")
    checkCl(clSetKernelArg(kFfnE6, 6, csize_t(sizeof(int32)), addr hiddenDimVar), "kFfnE6:6")
    checkCl(clEnqueueNDRangeKernel(queue, kFfnE6, 1, nil, addr gFfn, addr l256, 0, nil, nil), "kFfnE6:enqueue")

    checkCl(clSetKernelArg(kMatmulE6, 0, csize_t(sizeof(cl_mem)), addr bufXProj_E6), "kMatmulE62:0")
    checkCl(clSetKernelArg(kMatmulE6, 1, csize_t(sizeof(cl_mem)), addr bufFfnAct_E6), "kMatmulE62:1")
    checkCl(clSetKernelArg(kMatmulE6, 2, csize_t(sizeof(cl_mem)), addr weightsVramBuf), "kMatmulE62:2")
    checkCl(clSetKernelArg(kMatmulE6, 3, csize_t(sizeof(uint64)), addr layers[l].ffnDown), "kMatmulE62:3")
    checkCl(clSetKernelArg(kMatmulE6, 4, csize_t(sizeof(int32)), addr dimVar), "kMatmulE62:4")
    checkCl(clSetKernelArg(kMatmulE6, 5, csize_t(sizeof(int32)), addr hiddenDimVar), "kMatmulE62:5")
    checkCl(clEnqueueNDRangeKernel(queue, kMatmulE6, 1, nil, addr gDim, nil, 0, nil, nil), "kMatmulE62:enqueue")

    checkCl(clSetKernelArg(kResAddE6, 0, csize_t(sizeof(cl_mem)), addr bufX_E6), "kResAddE62:0")
    checkCl(clSetKernelArg(kResAddE6, 1, csize_t(sizeof(cl_mem)), addr bufXProj_E6), "kResAddE62:1")
    checkCl(clSetKernelArg(kResAddE6, 2, csize_t(sizeof(int32)), addr dimVar), "kResAddE62:2")
    checkCl(clEnqueueNDRangeKernel(queue, kResAddE6, 1, nil, addr gDim, nil, 0, nil, nil), "kResAddE62:enqueue")

  # Buffer para zerar o KV-cache
  var zeroKv = newSeq[float32](kvCacheBytes div 4)

  # Função para executar a referência Fase C (extraindo todos os logits e tokens)
  proc runPhaseCReference(promptTokens: seq[int32], numGenTokens: int): (seq[int32], seq[float32]) =
    checkCl(clEnqueueWriteBuffer(queue, bufKvCache_C, 1, 0, csize_t(kvCacheBytes), addr zeroKv[0], 0, nil, nil), "zeroKv:C")
    checkCl(clFinish(queue), "clFinish:zeroKv:C")

    # Prefill
    for pos in 0 ..< promptTokens.len - 1:
      let tok = promptTokens[pos]
      checkCl(clSetKernelArg(kEmbedC, 0, csize_t(sizeof(cl_mem)), addr bufX_C), "kEmbedC:0")
      checkCl(clSetKernelArg(kEmbedC, 1, csize_t(sizeof(cl_mem)), addr weightsVramBuf), "kEmbedC:1")
      checkCl(clSetKernelArg(kEmbedC, 2, csize_t(sizeof(uint64)), addr offEmbd), "kEmbedC:2")
      var tokVar = tok
      checkCl(clSetKernelArg(kEmbedC, 3, csize_t(sizeof(int32)), addr tokVar), "kEmbedC:3")
      checkCl(clEnqueueNDRangeKernel(queue, kEmbedC, 1, nil, addr gDim, nil, 0, nil, nil), "kEmbedC:enqueue")
      for l in 0 ..< 22:
        dispatchLayerPhaseC(int32(l), int32(pos))
    checkCl(clFinish(queue), "clFinish:prefill:C")

    var genTokens = newSeq[int32](numGenTokens)
    var allLogits = newSeq[float32](numGenTokens * int(vocabSize))
    var currentTok = promptTokens[^1]

    for step in 0 ..< numGenTokens:
      var currentPos = int32(promptTokens.len - 1 + step)
      checkCl(clSetKernelArg(kEmbedC, 0, csize_t(sizeof(cl_mem)), addr bufX_C), "kEmbedC:step")
      checkCl(clSetKernelArg(kEmbedC, 1, csize_t(sizeof(cl_mem)), addr weightsVramBuf), "kEmbedC:step:w")
      checkCl(clSetKernelArg(kEmbedC, 2, csize_t(sizeof(uint64)), addr offEmbd), "kEmbedC:step:off")
      var tokVar = currentTok
      checkCl(clSetKernelArg(kEmbedC, 3, csize_t(sizeof(int32)), addr tokVar), "kEmbedC:step:tok")
      checkCl(clEnqueueNDRangeKernel(queue, kEmbedC, 1, nil, addr gDim, nil, 0, nil, nil), "kEmbedC:step:enq")

      for l in 0 ..< 22:
        dispatchLayerPhaseC(int32(l), currentPos)

      checkCl(clSetKernelArg(kRmsnormC, 0, csize_t(sizeof(cl_mem)), addr bufNormX_C), "kRmsnormC:out")
      checkCl(clSetKernelArg(kRmsnormC, 1, csize_t(sizeof(cl_mem)), addr bufX_C), "kRmsnormC:out:x")
      checkCl(clSetKernelArg(kRmsnormC, 2, csize_t(sizeof(cl_mem)), addr weightsVramBuf), "kRmsnormC:out:w")
      checkCl(clSetKernelArg(kRmsnormC, 3, csize_t(sizeof(uint64)), addr offOutNorm), "kRmsnormC:out:off")
      checkCl(clSetKernelArg(kRmsnormC, 4, csize_t(sizeof(int32)), addr dimVar), "kRmsnormC:out:dim")
      checkCl(clEnqueueNDRangeKernel(queue, kRmsnormC, 1, nil, addr gDim, nil, 0, nil, nil), "kRmsnormC:out:enq")

      checkCl(clSetKernelArg(kMatmulC, 0, csize_t(sizeof(cl_mem)), addr bufLogits_C), "kMatmulC:lm")
      checkCl(clSetKernelArg(kMatmulC, 1, csize_t(sizeof(cl_mem)), addr bufNormX_C), "kMatmulC:lm:norm")
      checkCl(clSetKernelArg(kMatmulC, 2, csize_t(sizeof(cl_mem)), addr weightsVramBuf), "kMatmulC:lm:w")
      checkCl(clSetKernelArg(kMatmulC, 3, csize_t(sizeof(uint64)), addr offOut), "kMatmulC:lm:off")
      checkCl(clSetKernelArg(kMatmulC, 4, csize_t(sizeof(int32)), addr vocabVar), "kMatmulC:lm:vocab")
      checkCl(clSetKernelArg(kMatmulC, 5, csize_t(sizeof(int32)), addr dimVar), "kMatmulC:lm:dim")
      checkCl(clEnqueueNDRangeKernel(queue, kMatmulC, 1, nil, addr gVocab, nil, 0, nil, nil), "kMatmulC:lm:enq")

      # Ler logits do passo
      let logitsOffset = step * int(vocabSize)
      checkCl(clEnqueueReadBuffer(queue, bufLogits_C, 1, 0, csize_t(vocabSize * 4), addr allLogits[logitsOffset], 0, nil, nil), "readLogits:C")

      # ArgMax
      var bestVal = -1e30f
      var bestIdx = -1
      for v in 0 ..< int(vocabSize):
        let val = allLogits[logitsOffset + v]
        if val > bestVal:
          bestVal = val
          bestIdx = v
      genTokens[step] = int32(bestIdx)
      currentTok = int32(bestIdx)

    return (genTokens, allLogits)

  # Função para executar a Fase E6 Residente
  # Garantia estrutural de residência: dentro do loop `for step in 0 ..< numGenTokens` não há chamadas a
  # clFinish, clWaitForEvents nem clEnqueueReadBuffer; a sincronização e a leitura ocorrem apenas após o loop.
  proc runPhaseE6Resident(promptTokens: seq[int32], numGenTokens: int): tuple[
    tokens: seq[int32],
    logits: seq[float32],
    submitTimeMs: float64,
    siliconTimeMs: float64,
    waitTimeMs: float64,
    totalHostTimeMs: float64
  ] =
    checkCl(clEnqueueWriteBuffer(queue, bufKvCache_E6, 1, 0, csize_t(kvCacheBytes), addr zeroKv[0], 0, nil, nil), "zeroKv:E6")
    checkCl(clFinish(queue), "clFinish:zeroKv:E6")

    # Prefill
    for pos in 0 ..< promptTokens.len - 1:
      let tok = promptTokens[pos]
      checkCl(clSetKernelArg(kEmbedScalE6, 0, csize_t(sizeof(cl_mem)), addr bufX_E6), "kEmbedScalE6:0")
      checkCl(clSetKernelArg(kEmbedScalE6, 1, csize_t(sizeof(cl_mem)), addr weightsVramBuf), "kEmbedScalE6:1")
      checkCl(clSetKernelArg(kEmbedScalE6, 2, csize_t(sizeof(uint64)), addr offEmbd), "kEmbedScalE6:2")
      var tokVar = tok
      checkCl(clSetKernelArg(kEmbedScalE6, 3, csize_t(sizeof(int32)), addr tokVar), "kEmbedScalE6:3")
      checkCl(clEnqueueNDRangeKernel(queue, kEmbedScalE6, 1, nil, addr gDim, nil, 0, nil, nil), "kEmbedScalE6:enq")
      for l in 0 ..< 22:
        dispatchLayerPhaseE6(int32(l), int32(pos))
    checkCl(clFinish(queue), "clFinish:prefill:E6")

    # Gravar primeiro token no buffer residente
    var firstGenTok = promptTokens[^1]
    checkCl(clEnqueueWriteBuffer(queue, bufCurrTok_E6, 1, 0, 4, addr firstGenTok, 0, nil, nil), "writeFirstTok:E6")
    checkCl(clFinish(queue), "clFinish:firstTok:E6")

    var startPos = int32(promptTokens.len - 1)
    var firstEv: cl_event = nil
    var lastEv: cl_event = nil

    let tSubmitStart = getMonoTime()

    for step in 0 ..< numGenTokens:
      var currentPos = startPos + int32(step)

      # 1. Embedding a partir do ponteiro em VRAM
      checkCl(clSetKernelArg(kEmbedVramE6, 0, csize_t(sizeof(cl_mem)), addr bufX_E6), "kEmbedVramE6:0")
      checkCl(clSetKernelArg(kEmbedVramE6, 1, csize_t(sizeof(cl_mem)), addr weightsVramBuf), "kEmbedVramE6:1")
      checkCl(clSetKernelArg(kEmbedVramE6, 2, csize_t(sizeof(uint64)), addr offEmbd), "kEmbedVramE6:2")
      checkCl(clSetKernelArg(kEmbedVramE6, 3, csize_t(sizeof(cl_mem)), addr bufCurrTok_E6), "kEmbedVramE6:3")

      if step == 0:
        checkCl(clEnqueueNDRangeKernel(queue, kEmbedVramE6, 1, nil, addr gDim, nil, 0, nil, addr firstEv), "kEmbedVramE6:firstEv")
        checkNotNull(firstEv, "firstEv")
      else:
        checkCl(clEnqueueNDRangeKernel(queue, kEmbedVramE6, 1, nil, addr gDim, nil, 0, nil, nil), "kEmbedVramE6:enq")

      # 2. 22 Camadas Transformer (10 operadores cada)
      for l in 0 ..< 22:
        dispatchLayerPhaseE6(int32(l), currentPos)

      # 3. Final Output RMSNorm
      checkCl(clSetKernelArg(kRmsnormE6, 0, csize_t(sizeof(cl_mem)), addr bufNormX_E6), "kRmsnormE6:out")
      checkCl(clSetKernelArg(kRmsnormE6, 1, csize_t(sizeof(cl_mem)), addr bufX_E6), "kRmsnormE6:out:x")
      checkCl(clSetKernelArg(kRmsnormE6, 2, csize_t(sizeof(cl_mem)), addr weightsVramBuf), "kRmsnormE6:out:w")
      checkCl(clSetKernelArg(kRmsnormE6, 3, csize_t(sizeof(uint64)), addr offOutNorm), "kRmsnormE6:out:off")
      checkCl(clSetKernelArg(kRmsnormE6, 4, csize_t(sizeof(int32)), addr dimVar), "kRmsnormE6:out:dim")
      checkCl(clEnqueueNDRangeKernel(queue, kRmsnormE6, 1, nil, addr gDim, nil, 0, nil, nil), "kRmsnormE6:out:enq")

      # 4. Projeção LM Head
      checkCl(clSetKernelArg(kMatmulE6, 0, csize_t(sizeof(cl_mem)), addr bufLogits_E6), "kMatmulE6:lm")
      checkCl(clSetKernelArg(kMatmulE6, 1, csize_t(sizeof(cl_mem)), addr bufNormX_E6), "kMatmulE6:lm:norm")
      checkCl(clSetKernelArg(kMatmulE6, 2, csize_t(sizeof(cl_mem)), addr weightsVramBuf), "kMatmulE6:lm:w")
      checkCl(clSetKernelArg(kMatmulE6, 3, csize_t(sizeof(uint64)), addr offOut), "kMatmulE6:lm:off")
      checkCl(clSetKernelArg(kMatmulE6, 4, csize_t(sizeof(int32)), addr vocabVar), "kMatmulE6:lm:vocab")
      checkCl(clSetKernelArg(kMatmulE6, 5, csize_t(sizeof(int32)), addr dimVar), "kMatmulE6:lm:dim")
      checkCl(clEnqueueNDRangeKernel(queue, kMatmulE6, 1, nil, addr gVocab, nil, 0, nil, nil), "kMatmulE6:lm:enq")

      # 5. ArgMax & Seleção em VRAM
      var stepVar = int32(step)
      checkCl(clSetKernelArg(kArgmaxE6, 0, csize_t(sizeof(cl_mem)), addr bufCurrTok_E6), "kArgmaxE6:curr")
      checkCl(clSetKernelArg(kArgmaxE6, 1, csize_t(sizeof(cl_mem)), addr bufHistory_E6), "kArgmaxE6:hist")
      checkCl(clSetKernelArg(kArgmaxE6, 2, csize_t(sizeof(cl_mem)), addr bufLogitsHist_E6), "kArgmaxE6:lhist")
      checkCl(clSetKernelArg(kArgmaxE6, 3, csize_t(sizeof(cl_mem)), addr bufLogits_E6), "kArgmaxE6:logits")
      checkCl(clSetKernelArg(kArgmaxE6, 4, csize_t(sizeof(int32)), addr vocabVar), "kArgmaxE6:vocab")
      checkCl(clSetKernelArg(kArgmaxE6, 5, csize_t(sizeof(int32)), addr stepVar), "kArgmaxE6:step")

      if step == numGenTokens - 1:
        checkCl(clEnqueueNDRangeKernel(queue, kArgmaxE6, 1, nil, addr l256, addr l256, 0, nil, addr lastEv), "kArgmaxE6:lastEv")
        checkNotNull(lastEv, "lastEv")
      else:
        checkCl(clEnqueueNDRangeKernel(queue, kArgmaxE6, 1, nil, addr l256, addr l256, 0, nil, nil), "kArgmaxE6:enq")

    let tSubmitEnd = getMonoTime()
    let submitMs = float64(inMicroseconds(tSubmitEnd - tSubmitStart)) / 1000.0

    # Espera única do host pelo evento final após todo o enfileiramento
    let tWaitStart = getMonoTime()
    checkCl(clWaitForEvents(1, addr lastEv), "clWaitForEvents(lastEv)")
    let tWaitEnd = getMonoTime()
    let waitMs = float64(inMicroseconds(tWaitEnd - tWaitStart)) / 1000.0
    let totalHostMs = float64(inMicroseconds(tWaitEnd - tSubmitStart)) / 1000.0

    # Profiling de hardware dos timers da GPU
    var tStartNs: cl_ulong = 0
    var tEndNs: cl_ulong = 0
    checkCl(clGetEventProfilingInfo(firstEv, CL_PROFILING_COMMAND_START, csize_t(sizeof(cl_ulong)), addr tStartNs, nil), "clGetEventProfilingInfo(start)")
    checkCl(clGetEventProfilingInfo(lastEv, CL_PROFILING_COMMAND_END, csize_t(sizeof(cl_ulong)), addr tEndNs, nil), "clGetEventProfilingInfo(end)")
    if tEndNs < tStartNs:
      echo "[OPENCL FATAL FAIL-CLOSED] Timestamps de profiling inválidos: tEndNs (", tEndNs, ") < tStartNs (", tStartNs, ")"
      quit(1)
    let siliconMs = float64(tEndNs - tStartNs) / 1_000_000.0

    # Leitura única dos resultados finais após conclusão
    var genTokens = newSeq[int32](numGenTokens)
    checkCl(clEnqueueReadBuffer(queue, bufHistory_E6, 1, 0, csize_t(numGenTokens * 4), addr genTokens[0], 0, nil, nil), "readbufHistory_E6")

    var logitsHistory = newSeq[float32](numGenTokens * int(vocabSize))
    checkCl(clEnqueueReadBuffer(queue, bufLogitsHist_E6, 1, 0, csize_t(numGenTokens * vocabSize * 4), addr logitsHistory[0], 0, nil, nil), "readbufLogitsHist_E6")

    # Liberar eventos
    checkCl(clReleaseEvent(firstEv), "clReleaseEvent(firstEv)")
    checkCl(clReleaseEvent(lastEv), "clReleaseEvent(lastEv)")

    return (
      tokens: genTokens,
      logits: logitsHistory,
      submitTimeMs: submitMs,
      siliconTimeMs: siliconMs,
      waitTimeMs: waitMs,
      totalHostTimeMs: totalHostMs
    )

  # ============================================================================
  # BATERIA DE TESTES DA FASE E6 (GPU-LLM-010 HARDENED)
  # ============================================================================

  let prompts = @[
    "The capital of France is",
    "Once upon a time",
    "Explain the difference between CPU and GPU in one sentence:"
  ]

  var parityReports: seq[ParityReport] = @[]
  var scenarioMetricsList: seq[ScenarioMetrics] = @[]

  # ----------------------------------------------------------------------------
  # P0.2 — PARIDADE NUMÉRICA COMPLETA DE LOGITS (E6 vs Referência Fase C)
  # ----------------------------------------------------------------------------
  echo ""
  echo "================================================================================"
  echo "  ETAPA P0.2: AUDITORIA DE PARIDADE COMPLETA DE LOGITS (E6 vs FASE C)"
  echo "================================================================================"

  for pIdx, prompt in prompts:
    let promptTokens = tokenize(prompt, tokenMap)
    let numTokens = 32
    echo fmt"[*] Validando Paridade de Logits para Prompt {pIdx+1}: '{prompt}' ({promptTokens.len} tokens de entrada: {promptTokens}, {numTokens} gerados)..."

    echo "    -> Executando referência Fase C..."
    let (refTokens, refLogits) = runPhaseCReference(promptTokens, numTokens)

    echo "    -> Executando Fase E6 Residente..."
    let e6Res = runPhaseE6Resident(promptTokens, numTokens)

    var maxDiff: float32 = 0.0f
    var maxStep = 0
    var maxVocab = 0
    var sumDiff: float64 = 0.0
    var nanCount = 0
    var infCount = 0
    let totalElements = numTokens * int(vocabSize)

    for s in 0 ..< numTokens:
      for v in 0 ..< int(vocabSize):
        let idx = s * int(vocabSize) + v
        let valRef = refLogits[idx]
        let valE6  = e6Res.logits[idx]

        if classify(valE6) in {fcNan, fcInf, fcNegInf}:
          if classify(valE6) == fcNan: nanCount += 1 else: infCount += 1

        let d = abs(valE6 - valRef)
        if d > maxDiff:
          maxDiff = d
          maxStep = s
          maxVocab = v
        sumDiff += float64(d)

    let mae = float32(sumDiff / float64(totalElements))
    var tokensMatched = true
    for s in 0 ..< numTokens:
      if e6Res.tokens[s] != refTokens[s]:
        tokensMatched = false
        break

    let pass = (maxDiff < MAX_ALLOWED_DIFF) and (mae < MAX_ALLOWED_MEAN) and (nanCount == 0) and (infCount == 0) and tokensMatched
    let statusStr = if pass: "PASS" else: "FAIL"

    var textGen = ""
    for tok in e6Res.tokens: textGen &= cleanToken(modelInfo.tokens[tok])

    echo fmt"    -> Logits Comparados: {totalElements}"
    echo fmt"    -> Divergência Máxima L_inf: {maxDiff:.8f} (Passo: {maxStep}, Vocab: {maxVocab}) [Limite: < 1e-4]"
    echo fmt"    -> Erro Médio Absoluto (MAE): {mae:.8f} [Limite: < 1e-5]"
    echo fmt"    -> Valores Não-Finitos (NaN/Inf): {nanCount + infCount}"
    echo fmt"    -> Paridade Exata de Tokens: {tokensMatched}"
    echo "    -> Texto Gerado E6: \"", textGen, "\""
    echo fmt"    -> Veredito de Paridade: {statusStr}"

    parityReports.add(ParityReport(
      prompt: prompt,
      promptTokenCount: promptTokens.len,
      promptTokenIds: promptTokens,
      tokenCount: numTokens,
      totalLogitsCompared: totalElements,
      maxDiff: maxDiff,
      maxDiffStep: maxStep,
      maxDiffVocab: maxVocab,
      mae: mae,
      nanCount: nanCount,
      infCount: infCount,
      tokensMatch: tokensMatched,
      generatedText: textGen,
      generatedTokenIds: e6Res.tokens,
      status: statusStr
    ))

    if not pass:
      echo "[OPENCL FATAL FAIL-CLOSED] Falha de paridade de logits excedeu os limites contratuais!"
      quit(1)

  # ----------------------------------------------------------------------------
  # P1.1 — ESCALABILIDADE DE SEQUÊNCIAS (5, 32, 128 e 256 tokens) COM TELEMETRIA
  # ----------------------------------------------------------------------------
  echo ""
  echo "================================================================================"
  echo "  ETAPA P1.1: ESCALABILIDADE DE TOKENS (5, 32, 128 E 256 TOKENS) E TELEMETRIA"
  echo "================================================================================"

  let tokenScales = @[5, 32, 128, 256]

  for scale in tokenScales:
    for pIdx, prompt in prompts:
      let promptTokens = tokenize(prompt, tokenMap)
      let totalContext = promptTokens.len - 1 + scale

      if totalContext > MAX_CONTEXT_LIMIT:
        echo fmt"[AVISO] Contexto {totalContext} excede o limite {MAX_CONTEXT_LIMIT}. Pulando cenário..."
        continue

      let numReps = if scale <= 32: 30 elif scale == 128: 10 else: 5
      echo fmt"[*] Cenário: Escala {scale} tokens | Prompt {pIdx+1}: '{prompt}' (Tokens Entrada: {promptTokens.len}, Contexto Total: {totalContext}) | Repetições: {numReps}..."

      var submitSamples: seq[float64] = @[]
      var siliconSamples: seq[float64] = @[]
      var waitSamples: seq[float64] = @[]
      var hostSamples: seq[float64] = @[]
      var siliconTputSamples: seq[float64] = @[]
      var hostTputSamples: seq[float64] = @[]

      # Warmup explícito e verificado
      let warmupRun = runPhaseE6Resident(promptTokens, scale)
      if warmupRun.tokens.len != scale:
        echo "[OPENCL FATAL FAIL-CLOSED] Warmup retornou quantidade inesperada de tokens."
        quit(1)

      var completedReps = 0
      var successReps = 0
      var failedReps = 0
      var deterministicAcrossReps = true

      for rep in 1 .. numReps:
        let run = runPhaseE6Resident(promptTokens, scale)
        completedReps += 1

        var repOk = (run.tokens.len == scale)
        if repOk:
          for tIdx in 0 ..< scale:
            if run.tokens[tIdx] != warmupRun.tokens[tIdx]:
              deterministicAcrossReps = false
              repOk = false
              break
            let baseOff = tIdx * int(vocabSize)
            for vIdx in 0 ..< int(vocabSize):
              if classify(run.logits[baseOff + vIdx]) in {fcNan, fcInf, fcNegInf}:
                repOk = false
                break
            if not repOk:
              break

        if repOk:
          successReps += 1
        else:
          failedReps += 1
          echo "[OPENCL FATAL FAIL-CLOSED] Falha de determinismo ou finitude na repetição ", rep, " (escala=", scale, ", prompt=", pIdx + 1, ")."
          quit(1)

        submitSamples.add(run.submitTimeMs)
        siliconSamples.add(run.siliconTimeMs)
        waitSamples.add(run.waitTimeMs)
        hostSamples.add(run.totalHostTimeMs)
        siliconTputSamples.add(float64(scale) / (run.siliconTimeMs / 1000.0))
        hostTputSamples.add(float64(scale) / (run.totalHostTimeMs / 1000.0))

      let sSubmit = calcStats(submitSamples)
      let sSilicon = calcStats(siliconSamples)
      let sWait = calcStats(waitSamples)
      let sHost = calcStats(hostSamples)
      let sSilTput = calcStats(siliconTputSamples)
      let sHostTput = calcStats(hostTputSamples)

      echo fmt"    -> T_submit  (CPU):      Mediana = {sSubmit.median:.2f} ms [Min: {sSubmit.minVal:.2f}, Max: {sSubmit.maxVal:.2f}, Desv: {sSubmit.stdDev:.3f}]"
      echo fmt"    -> T_silicon (GPU):      Mediana = {sSilicon.median:.2f} ms [Min: {sSilicon.minVal:.2f}, Max: {sSilicon.maxVal:.2f}, Desv: {sSilicon.stdDev:.3f}]"
      echo fmt"    -> T_wait    (Host Wait):Mediana = {sWait.median:.2f} ms [Min: {sWait.minVal:.2f}, Max: {sWait.maxVal:.2f}, Desv: {sWait.stdDev:.3f}]"
      echo fmt"    -> T_total   (Host):     Mediana = {sHost.median:.2f} ms [Min: {sHost.minVal:.2f}, Max: {sHost.maxVal:.2f}, Desv: {sHost.stdDev:.3f}]"
      echo fmt"    -> Throughput Silício:   Mediana = {sSilTput.median:.2f} tokens/s [Max: {sSilTput.maxVal:.2f} tok/s]"
      echo fmt"    -> Throughput Host:      Mediana = {sHostTput.median:.2f} tokens/s"
      echo fmt"    -> Determinismo ({successReps}/{numReps}): {deterministicAcrossReps}"
      echo "    -> Garantia de Residência: Inspeção estrutural do fluxo (0 chamadas clFinish/clWaitForEvents/clEnqueueReadBuffer no loop; sem interceptação dinâmica)"

      scenarioMetricsList.add(ScenarioMetrics(
        prompt: prompt,
        promptTokenCount: promptTokens.len,
        tokenCount: scale,
        commandsEnqueuedPerRun: scale * 224,
        warmupRuns: 1,
        plannedRepetitions: numReps,
        completedRepetitions: completedReps,
        successfulRepetitions: successReps,
        failedRepetitions: failedReps,
        deterministicTokensAcrossReps: deterministicAcrossReps,
        contextLength: totalContext,
        submitTimeMs: sSubmit,
        siliconTimeMs: sSilicon,
        waitTimeMs: sWait,
        totalHostTimeMs: sHost,
        siliconThroughput: sSilTput,
        hostThroughput: sHostTput
      ))

  # ----------------------------------------------------------------------------
  # EXPORTAÇÃO DE MÉTRICAS JSON
  # ----------------------------------------------------------------------------
  echo ""
  echo "[*] Exportando métricas consolidadas para ", outJsonPath, "..."
  var pObjArray = newJArray()
  for p in parityReports:
    pObjArray.add(%*{
      "prompt": p.prompt,
      "prompt_token_count": p.promptTokenCount,
      "prompt_token_ids": p.promptTokenIds,
      "token_count": p.tokenCount,
      "total_logits_compared": p.totalLogitsCompared,
      "max_diff_l_inf": p.maxDiff,
      "max_diff_step": p.maxDiffStep,
      "max_diff_vocab": p.maxDiffVocab,
      "mae": p.mae,
      "nan_count": p.nanCount,
      "inf_count": p.infCount,
      "tokens_match": p.tokensMatch,
      "generated_text": p.generatedText,
      "generated_token_ids": p.generatedTokenIds,
      "status": p.status
    })

  var sObjArray = newJArray()
  for sm in scenarioMetricsList:
    sObjArray.add(%*{
      "prompt": sm.prompt,
      "prompt_token_count": sm.promptTokenCount,
      "token_count": sm.tokenCount,
      "commands_enqueued_per_run": sm.commandsEnqueuedPerRun,
      "warmup_runs": sm.warmupRuns,
      "planned_repetitions": sm.plannedRepetitions,
      "completed_repetitions": sm.completedRepetitions,
      "successful_repetitions": sm.successfulRepetitions,
      "failed_repetitions": sm.failedRepetitions,
      "deterministic_tokens_across_reps": sm.deterministicTokensAcrossReps,
      "context_length": sm.contextLength,
      "submit_time_ms": {
        "median": sm.submitTimeMs.median,
        "min": sm.submitTimeMs.minVal,
        "max": sm.submitTimeMs.maxVal,
        "std_dev": sm.submitTimeMs.stdDev
      },
      "silicon_time_ms": {
        "median": sm.siliconTimeMs.median,
        "min": sm.siliconTimeMs.minVal,
        "max": sm.siliconTimeMs.maxVal,
        "std_dev": sm.siliconTimeMs.stdDev
      },
      "wait_time_ms": {
        "median": sm.waitTimeMs.median,
        "min": sm.waitTimeMs.minVal,
        "max": sm.waitTimeMs.maxVal,
        "std_dev": sm.waitTimeMs.stdDev
      },
      "total_host_time_ms": {
        "median": sm.totalHostTimeMs.median,
        "min": sm.totalHostTimeMs.minVal,
        "max": sm.totalHostTimeMs.maxVal,
        "std_dev": sm.totalHostTimeMs.stdDev
      },
      "silicon_throughput_tokens_per_sec": {
        "median": sm.siliconThroughput.median,
        "min": sm.siliconThroughput.minVal,
        "max": sm.siliconThroughput.maxVal,
        "std_dev": sm.siliconThroughput.stdDev
      },
      "host_throughput_tokens_per_sec": {
        "median": sm.hostThroughput.median,
        "min": sm.hostThroughput.minVal,
        "max": sm.hostThroughput.maxVal,
        "std_dev": sm.hostThroughput.stdDev
      }
    })

  var rootObj = %*{
    "timestamp": $now(),
    "phase": "E6",
    "audit_hardening_id": "GPU-LLM-010",
    "hardware": devNameStr & " (RDNA2 gfx1032, OpenCL 2.0)",
    "fail_closed_opencl_checks": "ENABLED (100% checked, 0 descartes)",
    "residency_guarantee": {
      "verification_method": "structural_code_inspection",
      "dynamic_api_interception": false,
      "generation_loop_contains_clFinish": false,
      "generation_loop_contains_clWaitForEvents": false,
      "generation_loop_contains_clEnqueueReadBuffer": false,
      "post_loop_sync_call": "clWaitForEvents(1, addr lastEv)",
      "post_loop_read_calls": ["clEnqueueReadBuffer(bufHistory_E6)", "clEnqueueReadBuffer(bufLogitsHist_E6)"]
    },
    "timing_intervals_definition": {
      "submit_time_ms": "Host wall time from start to end of the OpenCL enqueue loop (T_submit_end - T_submit_start)",
      "wait_time_ms": "Host wall time blocked in clWaitForEvents(lastEv) after enqueue loop finishes",
      "total_host_time_ms": "Host wall time from start of enqueue loop to completion of clWaitForEvents(lastEv); non-overlapping sum of submit_time_ms + wait_time_ms",
      "silicon_time_ms": "GPU device execution time from CL_PROFILING_COMMAND_START(firstEv) to CL_PROFILING_COMMAND_END(lastEv); overlaps temporally with submit_time_ms and wait_time_ms and must NOT be added to them"
    },
    "parity_validations": pObjArray,
    "scenario_metrics": sObjArray,
    "verdict": "PASS"
  }

  writeFile(outJsonPath, pretty(rootObj))
  echo "[+] Métricas exportadas com sucesso para ", outJsonPath, "."

  # Liberação explícita Fail-Closed de todos os recursos OpenCL
  checkCl(clReleaseMemObject(weightsVramBuf), "clReleaseMemObject(weightsVramBuf)")
  checkCl(clReleaseMemObject(bufX_C), "clReleaseMemObject(bufX_C)")
  checkCl(clReleaseMemObject(bufNormX_C), "clReleaseMemObject(bufNormX_C)")
  checkCl(clReleaseMemObject(bufQ_C), "clReleaseMemObject(bufQ_C)")
  checkCl(clReleaseMemObject(bufK_C), "clReleaseMemObject(bufK_C)")
  checkCl(clReleaseMemObject(bufV_C), "clReleaseMemObject(bufV_C)")
  checkCl(clReleaseMemObject(bufKvCache_C), "clReleaseMemObject(bufKvCache_C)")
  checkCl(clReleaseMemObject(bufAttOut_C), "clReleaseMemObject(bufAttOut_C)")
  checkCl(clReleaseMemObject(bufXProj_C), "clReleaseMemObject(bufXProj_C)")
  checkCl(clReleaseMemObject(bufFfnAct_C), "clReleaseMemObject(bufFfnAct_C)")
  checkCl(clReleaseMemObject(bufLogits_C), "clReleaseMemObject(bufLogits_C)")

  checkCl(clReleaseMemObject(bufX_E6), "clReleaseMemObject(bufX_E6)")
  checkCl(clReleaseMemObject(bufNormX_E6), "clReleaseMemObject(bufNormX_E6)")
  checkCl(clReleaseMemObject(bufQ_E6), "clReleaseMemObject(bufQ_E6)")
  checkCl(clReleaseMemObject(bufK_E6), "clReleaseMemObject(bufK_E6)")
  checkCl(clReleaseMemObject(bufV_E6), "clReleaseMemObject(bufV_E6)")
  checkCl(clReleaseMemObject(bufKvCache_E6), "clReleaseMemObject(bufKvCache_E6)")
  checkCl(clReleaseMemObject(bufAttOut_E6), "clReleaseMemObject(bufAttOut_E6)")
  checkCl(clReleaseMemObject(bufXProj_E6), "clReleaseMemObject(bufXProj_E6)")
  checkCl(clReleaseMemObject(bufFfnAct_E6), "clReleaseMemObject(bufFfnAct_E6)")
  checkCl(clReleaseMemObject(bufLogits_E6), "clReleaseMemObject(bufLogits_E6)")
  checkCl(clReleaseMemObject(bufCurrTok_E6), "clReleaseMemObject(bufCurrTok_E6)")
  checkCl(clReleaseMemObject(bufHistory_E6), "clReleaseMemObject(bufHistory_E6)")
  checkCl(clReleaseMemObject(bufLogitsHist_E6), "clReleaseMemObject(bufLogitsHist_E6)")

  checkCl(clReleaseKernel(kEmbedC), "clReleaseKernel(kEmbedC)")
  checkCl(clReleaseKernel(kRmsnormC), "clReleaseKernel(kRmsnormC)")
  checkCl(clReleaseKernel(kQkvC), "clReleaseKernel(kQkvC)")
  checkCl(clReleaseKernel(kRopeC), "clReleaseKernel(kRopeC)")
  checkCl(clReleaseKernel(kAttnC), "clReleaseKernel(kAttnC)")
  checkCl(clReleaseKernel(kMatmulC), "clReleaseKernel(kMatmulC)")
  checkCl(clReleaseKernel(kResAddC), "clReleaseKernel(kResAddC)")
  checkCl(clReleaseKernel(kFfnC), "clReleaseKernel(kFfnC)")

  checkCl(clReleaseKernel(kEmbedVramE6), "clReleaseKernel(kEmbedVramE6)")
  checkCl(clReleaseKernel(kEmbedScalE6), "clReleaseKernel(kEmbedScalE6)")
  checkCl(clReleaseKernel(kRmsnormE6), "clReleaseKernel(kRmsnormE6)")
  checkCl(clReleaseKernel(kQkvE6), "clReleaseKernel(kQkvE6)")
  checkCl(clReleaseKernel(kRopeE6), "clReleaseKernel(kRopeE6)")
  checkCl(clReleaseKernel(kAttnE6), "clReleaseKernel(kAttnE6)")
  checkCl(clReleaseKernel(kMatmulE6), "clReleaseKernel(kMatmulE6)")
  checkCl(clReleaseKernel(kResAddE6), "clReleaseKernel(kResAddE6)")
  checkCl(clReleaseKernel(kFfnE6), "clReleaseKernel(kFfnE6)")
  checkCl(clReleaseKernel(kArgmaxE6), "clReleaseKernel(kArgmaxE6)")

  checkCl(clReleaseProgram(progC), "clReleaseProgram(progC)")
  checkCl(clReleaseProgram(progE6), "clReleaseProgram(progE6)")
  checkCl(clReleaseCommandQueue(queue), "clReleaseCommandQueue(queue)")
  checkCl(clReleaseContext(context), "clReleaseContext(context)")

  echo ""
  echo "================================================================================"
  echo "  FASE E6 (GPU-LLM-010 HARDENED) CONCLUÍDA COM SUCESSO (PASS)!"
  echo "================================================================================"

main()
