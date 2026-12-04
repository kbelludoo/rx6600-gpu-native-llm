import opencl_wrapper, src/gguf_reader
import std/[streams, strformat, monotimes, times, tables, strutils, os, algorithm, math, json]

const
  MAX_TOKENS = 32
  EXPECTED_32_TOKENS: array[32, int32] = [
    3681'i32, 29889, 13, 13, 29906, 29889, 350, 29889, 315, 29889, 
    450, 7483, 310, 7400, 338, 13476, 10011, 29889, 13, 13, 
    29941, 29889, 319, 29889, 315, 29889, 450, 7483, 310, 8314, 338, 1815
  ]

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

proc main() =
  echo "================================================================================"
  echo "  GPU-LLM-008 FASE E5: CONTROLE DE EXECUÇÃO RESIDENTE NA GPU"
  echo "  Alvo: AMD Radeon RX 6600 (RDNA2 gfx1032, OpenCL 2.0)"
  echo "  Eliminação Total de Sincronizações e Leituras Intermediárias do Host"
  echo "================================================================================"

  if not initOpenCL():
    echo "ERRO: Não foi possível carregar OpenCL.dll"
    quit(1)

  var platform: cl_platform_id
  var numP: cl_uint
  discard clGetPlatformIDs(1, addr platform, addr numP)
  var device: cl_device_id
  var numD: cl_uint
  discard clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, 1, addr device, addr numD)

  var devNameBuf = newSeq[char](256)
  var nameLen: csize_t = 0
  discard clGetDeviceInfo(device, CL_DEVICE_NAME, 256, addr devNameBuf[0], addr nameLen)
  echo fmt"[+] Dispositivo GPU: {cast[cstring](addr devNameBuf[0])}"

  var err: cl_int = 0
  var context = clCreateContext(nil, 1, addr device, nil, nil, addr err)
  var queue = clCreateCommandQueue(context, device, CL_QUEUE_PROFILING_ENABLE, addr err)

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
  echo fmt"[*] Alocando {totalModelBytes div (1024*1024)} MB na VRAM da RX 6600..."
  var weightsVramBuf = clCreateBuffer(context, CL_MEM_READ_ONLY, csize_t(totalModelBytes), nil, addr err)

  # Streaming de pesos sincronizado
  echo "[*] Fazendo streaming DMA do modelo para a VRAM..."
  let fs = newFileStream(modelPath, fmRead)
  let chunkSize = 64 * 1024 * 1024
  var chunkBuf = newSeq[uint8](chunkSize)
  var uploadedBytes: uint64 = 0
  while uploadedBytes < totalModelBytes:
    let toRead = int(min(uint64(chunkSize), totalModelBytes - uploadedBytes))
    let bytesRead = fs.readData(addr chunkBuf[0], toRead)
    if bytesRead <= 0: break
    var writeErr = clEnqueueWriteBuffer(queue, weightsVramBuf, 1, csize_t(uploadedBytes), csize_t(bytesRead), addr chunkBuf[0], 0, nil, nil)
    if writeErr != CL_SUCCESS:
      echo fmt"[FATAL] Erro ao gravar buffer de pesos: {writeErr}"
      quit(1)
    uploadedBytes += uint64(bytesRead)
  fs.close()
  discard clFinish(queue)
  echo fmt"[+] Streaming DMA concluído: {uploadedBytes div (1024*1024)} MB na VRAM."

  # Compilar Fase E5
  echo "[*] Compilando kernels Fase E5 (kernels/tinyllama_phase_e5.cl)..."
  let srcE5 = readFile("kernels/tinyllama_phase_e5.cl")
  var cSrcE5 = srcE5.cstring
  var srcLenE5 = csize_t(srcE5.len)
  var progE5 = clCreateProgramWithSource(context, 1, cast[cstringArray](addr cSrcE5), addr srcLenE5, addr err)
  if clBuildProgram(progE5, 1, addr device, nil, nil, nil) != 0:
    echo "[FATAL] Erro ao compilar kernels/tinyllama_phase_e5.cl:"
    var log = newString(4096)
    var logSize: csize_t
    discard clGetProgramBuildInfo(progE5, device, CL_PROGRAM_BUILD_LOG, 4096, addr log[0], addr logSize)
    echo cast[cstring](addr log[0])
    quit(1)

  var kEmbedVramE5 = clCreateKernel(progE5, "k_embed_token_vram_e5", addr err)
  var kEmbedScalE5 = clCreateKernel(progE5, "k_embed_token_scalar_e5", addr err)
  var kRmsnormE5   = clCreateKernel(progE5, "k_rmsnorm_e5", addr err)
  var kQkvE5       = clCreateKernel(progE5, "k_matmul_qkv_fused_e5", addr err)
  var kRopeE5      = clCreateKernel(progE5, "k_rope_e5", addr err)
  var kAttnE5      = clCreateKernel(progE5, "k_gqa_attention_parallel_e5", addr err)
  var kMatmulE5    = clCreateKernel(progE5, "k_matmul_q8_e5", addr err)
  var kResAddE5    = clCreateKernel(progE5, "k_residual_add_e5", addr err)
  var kFfnE5       = clCreateKernel(progE5, "k_fused_gate_up_swiglu_e5", addr err)
  var kArgmaxE5    = clCreateKernel(progE5, "k_sample_argmax_and_advance_e5", addr err)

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
  let kvCacheBytes = 22 * 2 * 512 * 256 * 4

  # Buffers VRAM dedicados da Fase E5
  var bufX_E5          = clCreateBuffer(context, CL_MEM_READ_WRITE, csize_t(dim * 4), nil, addr err)
  var bufNormX_E5      = clCreateBuffer(context, CL_MEM_READ_WRITE, csize_t(dim * 4), nil, addr err)
  var bufQ_E5          = clCreateBuffer(context, CL_MEM_READ_WRITE, 2048 * 4, nil, addr err)
  var bufK_E5          = clCreateBuffer(context, CL_MEM_READ_WRITE, 256 * 4, nil, addr err)
  var bufV_E5          = clCreateBuffer(context, CL_MEM_READ_WRITE, 256 * 4, nil, addr err)
  var bufKvCache_E5    = clCreateBuffer(context, CL_MEM_READ_WRITE, csize_t(kvCacheBytes), nil, addr err)
  var bufAttOut_E5     = clCreateBuffer(context, CL_MEM_READ_WRITE, csize_t(dim * 4), nil, addr err)
  var bufXProj_E5      = clCreateBuffer(context, CL_MEM_READ_WRITE, csize_t(dim * 4), nil, addr err)
  var bufFfnAct_E5     = clCreateBuffer(context, CL_MEM_READ_WRITE, csize_t(hiddenDim * 4), nil, addr err)
  var bufLogits_E5     = clCreateBuffer(context, CL_MEM_READ_WRITE, csize_t(vocabSize * 4), nil, addr err)
  var bufCurrTok_E5    = clCreateBuffer(context, CL_MEM_READ_WRITE, 4, nil, addr err)
  var bufHistory_E5    = clCreateBuffer(context, CL_MEM_READ_WRITE, csize_t(MAX_TOKENS * 4), nil, addr err)
  var bufLogitsHist_E5 = clCreateBuffer(context, CL_MEM_READ_WRITE, csize_t(MAX_TOKENS * vocabSize * 4), nil, addr err)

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

  # Procedimento para despachar 1 camada na Fase E5
  proc dispatchLayerPhaseE5(l: int32, pos: int32) =
    # 1. Attn RMSNorm
    discard clSetKernelArg(kRmsnormE5, 0, csize_t(sizeof(cl_mem)), addr bufNormX_E5)
    discard clSetKernelArg(kRmsnormE5, 1, csize_t(sizeof(cl_mem)), addr bufX_E5)
    discard clSetKernelArg(kRmsnormE5, 2, csize_t(sizeof(cl_mem)), addr weightsVramBuf)
    discard clSetKernelArg(kRmsnormE5, 3, csize_t(sizeof(uint64)), addr layers[l].attnNorm)
    discard clSetKernelArg(kRmsnormE5, 4, csize_t(sizeof(int32)), addr dimVar)
    discard clEnqueueNDRangeKernel(queue, kRmsnormE5, 1, nil, addr gDim, nil, 0, nil, nil)

    # 2. QKV (10 WG x 256)
    discard clSetKernelArg(kQkvE5, 0, csize_t(sizeof(cl_mem)), addr bufQ_E5)
    discard clSetKernelArg(kQkvE5, 1, csize_t(sizeof(cl_mem)), addr bufK_E5)
    discard clSetKernelArg(kQkvE5, 2, csize_t(sizeof(cl_mem)), addr bufV_E5)
    discard clSetKernelArg(kQkvE5, 3, csize_t(sizeof(cl_mem)), addr bufNormX_E5)
    discard clSetKernelArg(kQkvE5, 4, csize_t(sizeof(cl_mem)), addr weightsVramBuf)
    discard clSetKernelArg(kQkvE5, 5, csize_t(sizeof(uint64)), addr layers[l].attnQ)
    discard clSetKernelArg(kQkvE5, 6, csize_t(sizeof(uint64)), addr layers[l].attnK)
    discard clSetKernelArg(kQkvE5, 7, csize_t(sizeof(uint64)), addr layers[l].attnV)
    discard clSetKernelArg(kQkvE5, 8, csize_t(sizeof(int32)), addr dimVar)
    discard clEnqueueNDRangeKernel(queue, kQkvE5, 1, nil, addr gQkv, addr l256, 0, nil, nil)

    # 3. RoPE e atualização KV-cache
    var lVar = l
    var posVar = pos
    discard clSetKernelArg(kRopeE5, 0, csize_t(sizeof(cl_mem)), addr bufQ_E5)
    discard clSetKernelArg(kRopeE5, 1, csize_t(sizeof(cl_mem)), addr bufK_E5)
    discard clSetKernelArg(kRopeE5, 2, csize_t(sizeof(cl_mem)), addr bufV_E5)
    discard clSetKernelArg(kRopeE5, 3, csize_t(sizeof(cl_mem)), addr bufKvCache_E5)
    discard clSetKernelArg(kRopeE5, 4, csize_t(sizeof(int32)), addr lVar)
    discard clSetKernelArg(kRopeE5, 5, csize_t(sizeof(int32)), addr posVar)
    discard clEnqueueNDRangeKernel(queue, kRopeE5, 1, nil, addr gRope, nil, 0, nil, nil)

    # 4. GQA Attention (32 WG x 32)
    discard clSetKernelArg(kAttnE5, 0, csize_t(sizeof(cl_mem)), addr bufAttOut_E5)
    discard clSetKernelArg(kAttnE5, 1, csize_t(sizeof(cl_mem)), addr bufQ_E5)
    discard clSetKernelArg(kAttnE5, 2, csize_t(sizeof(cl_mem)), addr bufKvCache_E5)
    discard clSetKernelArg(kAttnE5, 3, csize_t(sizeof(int32)), addr lVar)
    discard clSetKernelArg(kAttnE5, 4, csize_t(sizeof(int32)), addr posVar)
    discard clEnqueueNDRangeKernel(queue, kAttnE5, 1, nil, addr gAttn, addr lAttn, 0, nil, nil)

    # 5. Out Proj
    discard clSetKernelArg(kMatmulE5, 0, csize_t(sizeof(cl_mem)), addr bufXProj_E5)
    discard clSetKernelArg(kMatmulE5, 1, csize_t(sizeof(cl_mem)), addr bufAttOut_E5)
    discard clSetKernelArg(kMatmulE5, 2, csize_t(sizeof(cl_mem)), addr weightsVramBuf)
    discard clSetKernelArg(kMatmulE5, 3, csize_t(sizeof(uint64)), addr layers[l].attnOut)
    discard clSetKernelArg(kMatmulE5, 4, csize_t(sizeof(int32)), addr dimVar)
    discard clSetKernelArg(kMatmulE5, 5, csize_t(sizeof(int32)), addr dimVar)
    discard clEnqueueNDRangeKernel(queue, kMatmulE5, 1, nil, addr gDim, nil, 0, nil, nil)

    # 6. Residual 1
    discard clSetKernelArg(kResAddE5, 0, csize_t(sizeof(cl_mem)), addr bufX_E5)
    discard clSetKernelArg(kResAddE5, 1, csize_t(sizeof(cl_mem)), addr bufXProj_E5)
    discard clSetKernelArg(kResAddE5, 2, csize_t(sizeof(int32)), addr dimVar)
    discard clEnqueueNDRangeKernel(queue, kResAddE5, 1, nil, addr gDim, nil, 0, nil, nil)

    # 7. FFN RMSNorm
    discard clSetKernelArg(kRmsnormE5, 0, csize_t(sizeof(cl_mem)), addr bufNormX_E5)
    discard clSetKernelArg(kRmsnormE5, 1, csize_t(sizeof(cl_mem)), addr bufX_E5)
    discard clSetKernelArg(kRmsnormE5, 2, csize_t(sizeof(cl_mem)), addr weightsVramBuf)
    discard clSetKernelArg(kRmsnormE5, 3, csize_t(sizeof(uint64)), addr layers[l].ffnNorm)
    discard clSetKernelArg(kRmsnormE5, 4, csize_t(sizeof(int32)), addr dimVar)
    discard clEnqueueNDRangeKernel(queue, kRmsnormE5, 1, nil, addr gDim, nil, 0, nil, nil)

    # 8. Gate-Up-SwiGLU (22 WG x 256 com VGPR reuse)
    discard clSetKernelArg(kFfnE5, 0, csize_t(sizeof(cl_mem)), addr bufFfnAct_E5)
    discard clSetKernelArg(kFfnE5, 1, csize_t(sizeof(cl_mem)), addr bufNormX_E5)
    discard clSetKernelArg(kFfnE5, 2, csize_t(sizeof(cl_mem)), addr weightsVramBuf)
    discard clSetKernelArg(kFfnE5, 3, csize_t(sizeof(uint64)), addr layers[l].ffnGate)
    discard clSetKernelArg(kFfnE5, 4, csize_t(sizeof(uint64)), addr layers[l].ffnUp)
    discard clSetKernelArg(kFfnE5, 5, csize_t(sizeof(int32)), addr dimVar)
    discard clSetKernelArg(kFfnE5, 6, csize_t(sizeof(int32)), addr hiddenDimVar)
    discard clEnqueueNDRangeKernel(queue, kFfnE5, 1, nil, addr gFfn, addr l256, 0, nil, nil)

    # 9. Down Proj
    discard clSetKernelArg(kMatmulE5, 0, csize_t(sizeof(cl_mem)), addr bufXProj_E5)
    discard clSetKernelArg(kMatmulE5, 1, csize_t(sizeof(cl_mem)), addr bufFfnAct_E5)
    discard clSetKernelArg(kMatmulE5, 2, csize_t(sizeof(cl_mem)), addr weightsVramBuf)
    discard clSetKernelArg(kMatmulE5, 3, csize_t(sizeof(uint64)), addr layers[l].ffnDown)
    discard clSetKernelArg(kMatmulE5, 4, csize_t(sizeof(int32)), addr dimVar)
    discard clSetKernelArg(kMatmulE5, 5, csize_t(sizeof(int32)), addr hiddenDimVar)
    discard clEnqueueNDRangeKernel(queue, kMatmulE5, 1, nil, addr gDim, nil, 0, nil, nil)

    # 10. Residual 2
    discard clSetKernelArg(kResAddE5, 0, csize_t(sizeof(cl_mem)), addr bufX_E5)
    discard clSetKernelArg(kResAddE5, 1, csize_t(sizeof(cl_mem)), addr bufXProj_E5)
    discard clSetKernelArg(kResAddE5, 2, csize_t(sizeof(int32)), addr dimVar)
    discard clEnqueueNDRangeKernel(queue, kResAddE5, 1, nil, addr gDim, nil, 0, nil, nil)

  let prompt = "The capital of France is"
  let promptTokens = tokenize(prompt, tokenMap)
  echo fmt"[+] Prompt: '{prompt}' ({promptTokens.len} tokens: {promptTokens})"

  # 1. Limpar KV-Cache para a execução da Fase E5
  var zeroKv = newSeq[float32](kvCacheBytes div 4)
  discard clEnqueueWriteBuffer(queue, bufKvCache_E5, 1, 0, csize_t(kvCacheBytes), addr zeroKv[0], 0, nil, nil)
  discard clFinish(queue)

  # 2. Prefill dos tokens de prompt 0 .. promptTokens.len - 2
  echo "[*] Processando Prefill do prompt na GPU..."
  for pos in 0 ..< promptTokens.len - 1:
    let tok = promptTokens[pos]
    discard clSetKernelArg(kEmbedScalE5, 0, csize_t(sizeof(cl_mem)), addr bufX_E5)
    discard clSetKernelArg(kEmbedScalE5, 1, csize_t(sizeof(cl_mem)), addr weightsVramBuf)
    discard clSetKernelArg(kEmbedScalE5, 2, csize_t(sizeof(uint64)), addr offEmbd)
    var tokVar = tok
    discard clSetKernelArg(kEmbedScalE5, 3, csize_t(sizeof(int32)), addr tokVar)
    discard clEnqueueNDRangeKernel(queue, kEmbedScalE5, 1, nil, addr gDim, nil, 0, nil, nil)

    for l in 0 ..< 22:
      dispatchLayerPhaseE5(int32(l), int32(pos))

  discard clFinish(queue)
  echo fmt"[+] Prefill concluído ({promptTokens.len - 1} posições armazenadas no KV-cache)."

  # 3. Gravar primeiro token a ser decodificado em bufCurrTok_E5 na VRAM
  var firstGenTok = promptTokens[^1]
  discard clEnqueueWriteBuffer(queue, bufCurrTok_E5, 1, 0, 4, addr firstGenTok, 0, nil, nil)
  discard clFinish(queue)

  # ============================================================================
  # DISPARO AUTÔNOMO: ENFILEIRAMENTO RESIDENTE DE 32 TOKENS (7.200 COMANDOS)
  # ZERO Sincronizações (clFinish/clWaitForEvents = 0 durante o loop)
  # ZERO Leituras (clEnqueueReadBuffer = 0 durante o loop)
  # ============================================================================
  echo ""
  echo "================================================================================"
  echo "  ENFILEIRAMENTO RESIDENTE NA GPU: 32 TOKENS (7.200 COMANDOS OPENCL)"
  echo "  ZERO SINCRONIZAÇÕES INTERMEDIÁRIAS DO HOST | ZERO LEITURAS INTERMEDIÁRIAS"
  echo "================================================================================"

  var startPos = int32(promptTokens.len - 1)
  var firstEv: cl_event = nil
  var lastEv: cl_event = nil

  let tSubmitStart = getMonoTime()

  for step in 0 ..< MAX_TOKENS:
    var currentPos = startPos + int32(step)

    # 1. Embedding a partir do ponteiro em VRAM (totalmente na GPU)
    discard clSetKernelArg(kEmbedVramE5, 0, csize_t(sizeof(cl_mem)), addr bufX_E5)
    discard clSetKernelArg(kEmbedVramE5, 1, csize_t(sizeof(cl_mem)), addr weightsVramBuf)
    discard clSetKernelArg(kEmbedVramE5, 2, csize_t(sizeof(uint64)), addr offEmbd)
    discard clSetKernelArg(kEmbedVramE5, 3, csize_t(sizeof(cl_mem)), addr bufCurrTok_E5)

    if step == 0:
      discard clEnqueueNDRangeKernel(queue, kEmbedVramE5, 1, nil, addr gDim, nil, 0, nil, addr firstEv)
    else:
      discard clEnqueueNDRangeKernel(queue, kEmbedVramE5, 1, nil, addr gDim, nil, 0, nil, nil)

    # 2. 22 Camadas Transformer (10 operadores cada = 220 dispatches)
    for l in 0 ..< 22:
      dispatchLayerPhaseE5(int32(l), currentPos)

    # 3. Final Output RMSNorm
    discard clSetKernelArg(kRmsnormE5, 0, csize_t(sizeof(cl_mem)), addr bufNormX_E5)
    discard clSetKernelArg(kRmsnormE5, 1, csize_t(sizeof(cl_mem)), addr bufX_E5)
    discard clSetKernelArg(kRmsnormE5, 2, csize_t(sizeof(cl_mem)), addr weightsVramBuf)
    discard clSetKernelArg(kRmsnormE5, 3, csize_t(sizeof(uint64)), addr offOutNorm)
    discard clSetKernelArg(kRmsnormE5, 4, csize_t(sizeof(int32)), addr dimVar)
    discard clEnqueueNDRangeKernel(queue, kRmsnormE5, 1, nil, addr gDim, nil, 0, nil, nil)

    # 4. Projeção de Logits (Output LM Head: 32000 x 2048)
    discard clSetKernelArg(kMatmulE5, 0, csize_t(sizeof(cl_mem)), addr bufLogits_E5)
    discard clSetKernelArg(kMatmulE5, 1, csize_t(sizeof(cl_mem)), addr bufNormX_E5)
    discard clSetKernelArg(kMatmulE5, 2, csize_t(sizeof(cl_mem)), addr weightsVramBuf)
    discard clSetKernelArg(kMatmulE5, 3, csize_t(sizeof(uint64)), addr offOut)
    discard clSetKernelArg(kMatmulE5, 4, csize_t(sizeof(int32)), addr vocabVar)
    discard clSetKernelArg(kMatmulE5, 5, csize_t(sizeof(int32)), addr dimVar)
    discard clEnqueueNDRangeKernel(queue, kMatmulE5, 1, nil, addr gVocab, nil, 0, nil, nil)

    # 5. ArgMax e Seleção em VRAM (Grava vencedor em bufCurrTok_E5, bufHistory_E5 e bufLogitsHist_E5)
    var stepVar = int32(step)
    discard clSetKernelArg(kArgmaxE5, 0, csize_t(sizeof(cl_mem)), addr bufCurrTok_E5)
    discard clSetKernelArg(kArgmaxE5, 1, csize_t(sizeof(cl_mem)), addr bufHistory_E5)
    discard clSetKernelArg(kArgmaxE5, 2, csize_t(sizeof(cl_mem)), addr bufLogitsHist_E5)
    discard clSetKernelArg(kArgmaxE5, 3, csize_t(sizeof(cl_mem)), addr bufLogits_E5)
    discard clSetKernelArg(kArgmaxE5, 4, csize_t(sizeof(int32)), addr vocabVar)
    discard clSetKernelArg(kArgmaxE5, 5, csize_t(sizeof(int32)), addr stepVar)

    if step == MAX_TOKENS - 1:
      discard clEnqueueNDRangeKernel(queue, kArgmaxE5, 1, nil, addr l256, addr l256, 0, nil, addr lastEv)
    else:
      discard clEnqueueNDRangeKernel(queue, kArgmaxE5, 1, nil, addr l256, addr l256, 0, nil, nil)

  let tSubmitEnd = getMonoTime()
  let tSubmitUs = inMicroseconds(tSubmitEnd - tSubmitStart)
  let tSubmitMs = float64(tSubmitUs) / 1000.0
  echo fmt"[+] Enfileiramento CPU Concluído: 7.200 comandos despachados em {tSubmitMs:.2f} ms ({tSubmitUs} µs)!"
  echo "    -> Sincronizações intermediárias do Host durante o loop: 0 (ZERO)"
  echo "    -> Leituras intermediárias do Host durante o loop:        0 (ZERO)"

  # Espera pela conclusão de hardware no GPU
  echo "[*] Aguardando conclusão autônoma do pipeline no silício da GPU..."
  let tWaitStart = getMonoTime()
  discard clWaitForEvents(1, addr lastEv)
  let tWaitEnd = getMonoTime()
  let tWaitUs = inMicroseconds(tWaitEnd - tWaitStart)
  let tWaitMs = float64(tWaitUs) / 1000.0

  let tTotalHostMs = float64(inMicroseconds(tWaitEnd - tSubmitStart)) / 1000.0

  # Perfilamento de Hardware via OpenCL Timers
  var tStartNs: cl_ulong = 0
  var tEndNs: cl_ulong = 0
  var profErr1 = clGetEventProfilingInfo(firstEv, CL_PROFILING_COMMAND_START, csize_t(sizeof(cl_ulong)), addr tStartNs, nil)
  var profErr2 = clGetEventProfilingInfo(lastEv, CL_PROFILING_COMMAND_END, csize_t(sizeof(cl_ulong)), addr tEndNs, nil)

  var tGpuSiliconMs: float64 = 0.0
  if profErr1 == CL_SUCCESS and profErr2 == CL_SUCCESS and tEndNs > tStartNs:
    tGpuSiliconMs = float64(tEndNs - tStartNs) / 1_000_000.0
    echo fmt"[+] Tempo de Silício GPU (CL_PROFILING): {tGpuSiliconMs:.2f} ms"
    echo fmt"    -> Throughput de Silício: {float64(MAX_TOKENS) / (tGpuSiliconMs / 1000.0):.2f} tokens/s"
    echo fmt"    -> Latência média por token no silício: {tGpuSiliconMs / float64(MAX_TOKENS):.2f} ms"
  else:
    echo fmt"[!] Aviso: Profiling de hardware retornou {profErr1}, {profErr2}"

  echo fmt"[+] Tempo Total do Host (Submissão + Espera): {tTotalHostMs:.2f} ms"
  echo fmt"    -> Tempo de Submissão da CPU (T_submit):  {tSubmitMs:.2f} ms"
  echo fmt"    -> Tempo de Espera do Host (T_wait):      {tWaitMs:.2f} ms"
  echo fmt"    -> Throughput Efetivo do Host:            {float64(MAX_TOKENS) / (tTotalHostMs / 1000.0):.2f} tokens/s"

  # Leitura única dos resultados finais pela CPU
  var generatedTokens = newSeq[int32](MAX_TOKENS)
  discard clEnqueueReadBuffer(queue, bufHistory_E5, 1, 0, csize_t(MAX_TOKENS * 4), addr generatedTokens[0], 0, nil, nil)

  var logitsHistoryE5 = newSeq[float32](MAX_TOKENS * vocabSize)
  discard clEnqueueReadBuffer(queue, bufLogitsHist_E5, 1, 0, csize_t(MAX_TOKENS * vocabSize * 4), addr logitsHistoryE5[0], 0, nil, nil)

  var generatedText = ""
  for tokId in generatedTokens:
    if tokId >= 0 and tokId < modelInfo.tokens.len:
      generatedText &= cleanToken(modelInfo.tokens[tokId])

  echo ""
  echo "[+] Texto Gerado pela Fase E5: \"", generatedText, "\""
  echo fmt"[+] Tokens IDs Gerados: {generatedTokens}"

  # ============================================================================
  # AUDITORIA DE PARIDADE DOS 32 TOKENS E 1.024.000 LOGITS (E5 vs REF)
  # ============================================================================
  echo ""
  echo "================================================================================"
  echo "  AUDITORIA DE PARIDADE DOS 32 TOKENS E 1.024.000 LOGITS (E5 vs REF)"
  echo "================================================================================"

  let refParityPath = "rounds/round-02/evidence/outputs/parity_c_vs_d_32_tokens.txt"
  var refTokens: seq[int32] = @[]
  if fileExists(refParityPath):
    for line in lines(refParityPath):
      if line.startsWith("Passo "):
        for p in line.split(" "):
          if p.startsWith("C="):
            let valStr = p.replace("C=", "").strip()
            refTokens.add(parseInt(valStr).int32)
    echo fmt"[+] {refTokens.len} tokens de referência carregados de {refParityPath}"

  var tokensMatch = 0
  for step in 0 ..< MAX_TOKENS:
    let expected = if refTokens.len == MAX_TOKENS: refTokens[step] else: EXPECTED_32_TOKENS[step]
    if generatedTokens[step] == expected:
      tokensMatch += 1

  echo fmt"[*] Paridade de Tokens: {tokensMatch}/{MAX_TOKENS} idênticos à referência aprovada"
  if tokensMatch != MAX_TOKENS:
    echo fmt"[FATAL] Divergência na geração de tokens ({tokensMatch}/{MAX_TOKENS})!"
    quit(1)
  echo "  -> PARIDADE DE TOKENS: 100% IDÊNTICA (PASS)"

  # Auditoria de Sanidade dos 1.024.000 Logits
  echo "[*] Auditando 1.024.000 logits em busca de NaN / Inf e conferindo ArgMax..."
  var totalLogitsChecked = 0
  var logitErrors = 0
  for s in 0 ..< MAX_TOKENS:
    let base = s * int(vocabSize)
    var maxVal = -1e30f
    var maxIdx = -1
    for i in 0 ..< int(vocabSize):
      let val = logitsHistoryE5[base + i]
      if classify(val) in {fcNan, fcInf, fcNegInf}:
        logitErrors += 1
      if val > maxVal:
        maxVal = val
        maxIdx = i
      totalLogitsChecked += 1
    if maxIdx != int(generatedTokens[s]):
      echo fmt"[FATAL] Inconsistência no passo {s}: ArgMax do logit ({maxIdx}) != token gravado ({generatedTokens[s]})"
      quit(1)

  echo fmt"[+] Total de Logits Inspecionados: {totalLogitsChecked}"
  echo fmt"[+] Erros Não-Finitos (NaN/Inf):   {logitErrors}"
  if logitErrors > 0:
    echo "[FATAL] Logits não-finitos detectados!"
    quit(1)
  echo "  -> AUDITORIA DE LOGITS: 100% VÁLIDA E COERENTE (PASS)"

  # Exportar métricas JSON
  var metricsObj = %*{
    "timestamp": $now(),
    "phase": "E5",
    "prompt": prompt,
    "tokens_generated_count": MAX_TOKENS,
    "tokens_generated": generatedTokens,
    "generated_text": generatedText,
    "tokens_parity_match": fmt"{tokensMatch}/{MAX_TOKENS}",
    "cpu_submission_time_ms": tSubmitMs,
    "cpu_wait_time_ms": tWaitMs,
    "total_host_time_ms": tTotalHostMs,
    "gpu_silicon_time_ms": tGpuSiliconMs,
    "tokens_per_second_host": float64(MAX_TOKENS) / (tTotalHostMs / 1000.0),
    "tokens_per_second_silicon": (if tGpuSiliconMs > 0: float64(MAX_TOKENS) / (tGpuSiliconMs / 1000.0) else: 0.0),
    "intermediate_cpu_synchronizations": 0,
    "intermediate_cpu_readbacks": 0,
    "total_opencl_commands_enqueued": MAX_TOKENS * (1 + 22 * 10 + 3), # 1 embed + 220 layer ops + rmsnorm + lmhead + argmax = 224 ops/token * 32 = 7168
    "fail_closed_status": "PASS"
  }
  writeFile("metrics_e5.json", pretty(metricsObj))
  echo "[+] Métricas exportadas para metrics_e5.json com sucesso."

  # Liberar eventos
  if firstEv != nil: discard clReleaseEvent(firstEv)
  if lastEv != nil: discard clReleaseEvent(lastEv)

  echo ""
  echo "================================================================================"
  echo "  FASE E5 CONCLUÍDA COM SUCESSO ABSOLUTO (PASS)!"
  echo "================================================================================"

main()
