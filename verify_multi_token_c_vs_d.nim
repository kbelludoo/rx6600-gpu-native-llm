import opencl_wrapper, src/gguf_reader
import std/[streams, strformat, monotimes, times, tables, strutils, os, algorithm, math]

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

  GpuLayerOffsets = object
    attnNorm: uint64
    attnQ: uint64
    attnK: uint64
    attnV: uint64
    attnOut: uint64
    ffnNorm: uint64
    ffnGate: uint64
    ffnUp: uint64
    ffnDown: uint64

  GpuAutoregressiveState = object
    promptLen: int32
    maxNewTokens: int32
    currentPos: int32
    currentToken: int32
    eosToken: int32
    totalTokensGenerated: int32

proc cleanToken(s: string): string =
  result = s.replace("\xE2\x96\x81", " ")
  if result.startsWith("<0x") and result.endsWith(">"):
    try:
      let hexCode = result[3 .. ^2]
      let byteVal = parseHexInt(hexCode)
      result = $chr(byteVal)
    except:
      discard

proc tokenize(prompt: string, tokenMap: Table[string, int32]): seq[int32] =
  result = @[1'i32]
  if prompt.len == 0: return

  var formatted = prompt.replace(" ", "\xE2\x96\x81")
  if not formatted.startsWith("\xE2\x96\x81"):
    formatted = "\xE2\x96\x81" & formatted

  var i = 0
  while i < formatted.len:
    var matched = false
    for l in countdown(min(formatted.len - i, 32), 1):
      let sub = formatted[i ..< i + l]
      if tokenMap.hasKey(sub):
        result.add(tokenMap[sub])
        i += l
        matched = true
        break
    if not matched:
      let b = uint8(formatted[i])
      let hexTok = fmt"<0x{b:02X}>"
      if tokenMap.hasKey(hexTok):
        result.add(tokenMap[hexTok])
      else:
        result.add(0'i32)
      i += 1

proc main() =
  echo "================================================================================"
  echo "  AUDITORIA RIGOROSA: COMPARACAO DE 32 TOKENS E LOGITS (FASE C vs FASE D)"
  echo "  Alvo: AMD Radeon RX 6600 (RDNA2 - gfx1032, 28 CUs)"
  echo "================================================================================"

  let modelPath = "models/tinyllama-1.1b-chat-v1.0.Q8_0.gguf"
  if not fileExists(modelPath): quit(1)

  let modelInfo = inspectLlamaGguf(modelPath)
  var tokenMap = initTable[string, int32]()
  var vocabList = newSeq[string](modelInfo.tokens.len)
  for idx, tok in modelInfo.tokens:
    tokenMap[tok] = int32(idx)
    vocabList[idx] = tok

  if not initOpenCL(): quit(1)
  var platform: cl_platform_id
  var numP: cl_uint
  discard clGetPlatformIDs(1, addr platform, addr numP)
  var device: cl_device_id
  var numD: cl_uint
  discard clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, 1, addr device, addr numD)

  var err: cl_int = 0
  var context = clCreateContext(nil, 1, addr device, nil, nil, addr err)
  var queue = clCreateCommandQueue(context, device, CL_QUEUE_PROFILING_ENABLE, addr err)

  let srcC = readFile("kernels/tinyllama_phase_c.cl")
  var cSrcC = srcC.cstring
  var lenC = csize_t(srcC.len)
  var progC = clCreateProgramWithSource(context, 1, cast[cstringArray](addr cSrcC), addr lenC, addr err)
  discard clBuildProgram(progC, 1, addr device, nil, nil, nil)

  let srcD = readFile("kernels/tinyllama_phase_d_megakernel.cl")
  var cSrcD = srcD.cstring
  var lenD = csize_t(srcD.len)
  var progD = clCreateProgramWithSource(context, 1, cast[cstringArray](addr cSrcD), addr lenD, addr err)
  discard clBuildProgram(progD, 1, addr device, nil, nil, nil)

  var kEmbed = clCreateKernel(progC, "k_embed_token", addr err)
  var kRmsnorm = clCreateKernel(progC, "k_rmsnorm", addr err)
  var kMatmulQkvFused = clCreateKernel(progC, "k_matmul_qkv_fused", addr err)
  var kRope = clCreateKernel(progC, "k_rope", addr err)
  var kAttnParallel = clCreateKernel(progC, "k_gqa_attention_parallel", addr err)
  var kMatmul = clCreateKernel(progC, "k_matmul_q8", addr err)
  var kResAdd = clCreateKernel(progC, "k_residual_add", addr err)
  var kFusedGateUpSwiglu = clCreateKernel(progC, "k_fused_gate_up_swiglu", addr err)
  var kSampleParallel = clCreateKernel(progC, "k_sample_argmax_parallel", addr err)

  var kMegakernel = clCreateKernel(progD, "k_tinyllama_autoregressive_megakernel", addr err)

  const
    dim: int32 = 2048
    hiddenDim: int32 = 5632
    kvDim: int32 = 256
    maxContext: int32 = 512
    vocabSize: int32 = 32000
    N_TOKENS: int = 32

  var xBuf = clCreateBuffer(context, CL_MEM_READ_WRITE, csize_t(dim * sizeof(float32)), nil, addr err)
  var normXBuf = clCreateBuffer(context, CL_MEM_READ_WRITE, csize_t(dim * sizeof(float32)), nil, addr err)
  var qBuf = clCreateBuffer(context, CL_MEM_READ_WRITE, csize_t(dim * sizeof(float32)), nil, addr err)
  var kBuf = clCreateBuffer(context, CL_MEM_READ_WRITE, csize_t(kvDim * sizeof(float32)), nil, addr err)
  var vBuf = clCreateBuffer(context, CL_MEM_READ_WRITE, csize_t(kvDim * sizeof(float32)), nil, addr err)
  var attOutBuf = clCreateBuffer(context, CL_MEM_READ_WRITE, csize_t(dim * sizeof(float32)), nil, addr err)
  var xProjBuf = clCreateBuffer(context, CL_MEM_READ_WRITE, csize_t(dim * sizeof(float32)), nil, addr err)
  var ffnActBuf = clCreateBuffer(context, CL_MEM_READ_WRITE, csize_t(hiddenDim * sizeof(float32)), nil, addr err)
  let kvCacheBytes = 22 * 2 * maxContext * kvDim * sizeof(float32)
  var kvCacheBuf = clCreateBuffer(context, CL_MEM_READ_WRITE, csize_t(kvCacheBytes), nil, addr err)
  var logitsBuf = clCreateBuffer(context, CL_MEM_READ_WRITE, csize_t(vocabSize * sizeof(float32)), nil, addr err)
  var bestTokenBuf = clCreateBuffer(context, CL_MEM_READ_WRITE, csize_t(sizeof(int32)), nil, addr err)

  let totalModelBytes = modelInfo.fileSize
  var weightsVramBuf = clCreateBuffer(context, CL_MEM_READ_ONLY, csize_t(totalModelBytes), nil, addr err)

  let fs = newFileStream(modelPath, fmRead)
  let chunkSize = 64 * 1024 * 1024
  var chunkBuf = newSeq[uint8](chunkSize)
  var uploadedBytes: uint64 = 0
  while uploadedBytes < totalModelBytes:
    let bytesToRead = int(min(uint64(chunkSize), totalModelBytes - uploadedBytes))
    discard fs.readData(addr chunkBuf[0], bytesToRead)
    err = clEnqueueWriteBuffer(queue, weightsVramBuf, 1.cl_uint, csize_t(uploadedBytes), csize_t(bytesToRead), addr chunkBuf[0], 0, nil, nil)
    uploadedBytes += uint64(bytesToRead)
  fs.close()

  var layers = newSeq[LayerOffsets](22)
  var gpuLayers = newSeq[GpuLayerOffsets](22)
  for l in 0 ..< 22:
    let an = modelInfo.dataOffset + modelInfo.tensors[fmt"blk.{l}.attn_norm.weight"].offset
    let aq = modelInfo.dataOffset + modelInfo.tensors[fmt"blk.{l}.attn_q.weight"].offset
    let ak = modelInfo.dataOffset + modelInfo.tensors[fmt"blk.{l}.attn_k.weight"].offset
    let av = modelInfo.dataOffset + modelInfo.tensors[fmt"blk.{l}.attn_v.weight"].offset
    let ao = modelInfo.dataOffset + modelInfo.tensors[fmt"blk.{l}.attn_output.weight"].offset
    let fn = modelInfo.dataOffset + modelInfo.tensors[fmt"blk.{l}.ffn_norm.weight"].offset
    let fg = modelInfo.dataOffset + modelInfo.tensors[fmt"blk.{l}.ffn_gate.weight"].offset
    let fu = modelInfo.dataOffset + modelInfo.tensors[fmt"blk.{l}.ffn_up.weight"].offset
    let fd = modelInfo.dataOffset + modelInfo.tensors[fmt"blk.{l}.ffn_down.weight"].offset
    layers[l] = LayerOffsets(attnNorm: an, attnQ: aq, attnK: ak, attnV: av, attnOut: ao, ffnNorm: fn, ffnGate: fg, ffnUp: fu, ffnDown: fd)
    gpuLayers[l] = GpuLayerOffsets(attnNorm: an, attnQ: aq, attnK: ak, attnV: av, attnOut: ao, ffnNorm: fn, ffnGate: fg, ffnUp: fu, ffnDown: fd)

  var layersBuf = clCreateBuffer(context, CL_MEM_READ_ONLY or CL_MEM_COPY_HOST_PTR, csize_t(22 * sizeof(GpuLayerOffsets)), addr gpuLayers[0], addr err)

  let tokenEmbdOffset = modelInfo.dataOffset + modelInfo.tensors["token_embd.weight"].offset
  let outputNormOffset = modelInfo.dataOffset + modelInfo.tensors["output_norm.weight"].offset
  let outputOffset = modelInfo.dataOffset + modelInfo.tensors["output.weight"].offset

  let prompt = "The capital of France is"
  let promptTokens = tokenize(prompt, tokenMap)
  echo fmt"[+] Prompt: '{prompt}' ({promptTokens.len} tokens: {promptTokens})"

  # ----------------------------------------------------------------------------
  # EXECUÇÃO FASE C: 32 TOKENS COM CAPTURA DE LOGITS PASSO A PASSO
  # ----------------------------------------------------------------------------
  echo fmt"\n[*] Executando Fase C: {N_TOKENS} tokens (Host-driven: 224 despachos por token)..."
  var phaseCTokens: seq[int32] = @[]
  var phaseCLogits = newSeq[seq[float32]](N_TOKENS)
  var currentPos: int32 = 0
  var gDim: csize_t = 2048

  # Prefill na Fase C
  for tok in promptTokens:
    var tokArg = tok
    var embOffArg = tokenEmbdOffset
    discard clSetKernelArg(kEmbed, 0, csize_t(sizeof(cl_mem)), addr xBuf)
    discard clSetKernelArg(kEmbed, 1, csize_t(sizeof(cl_mem)), addr weightsVramBuf)
    discard clSetKernelArg(kEmbed, 2, csize_t(sizeof(uint64)), addr embOffArg)
    discard clSetKernelArg(kEmbed, 3, csize_t(sizeof(int32)), addr tokArg)
    discard clEnqueueNDRangeKernel(queue, kEmbed, 1, nil, addr gDim, nil, 0, nil, nil)

    for l in 0 ..< 22:
      var lIdxArg = int32(l); var posArg = currentPos; var inDimQ: int32 = 2048; var outDimQ: int32 = 2048; var dimArg: int32 = 2048
      var offNorm = layers[l].attnNorm
      discard clSetKernelArg(kRmsnorm, 0, csize_t(sizeof(cl_mem)), addr normXBuf)
      discard clSetKernelArg(kRmsnorm, 1, csize_t(sizeof(cl_mem)), addr xBuf)
      discard clSetKernelArg(kRmsnorm, 2, csize_t(sizeof(cl_mem)), addr weightsVramBuf)
      discard clSetKernelArg(kRmsnorm, 3, csize_t(sizeof(uint64)), addr offNorm)
      discard clSetKernelArg(kRmsnorm, 4, csize_t(sizeof(int32)), addr dimArg)
      discard clEnqueueNDRangeKernel(queue, kRmsnorm, 1, nil, addr gDim, nil, 0, nil, nil)

      var offQ = layers[l].attnQ; var offK = layers[l].attnK; var offV = layers[l].attnV
      discard clSetKernelArg(kMatmulQkvFused, 0, csize_t(sizeof(cl_mem)), addr qBuf)
      discard clSetKernelArg(kMatmulQkvFused, 1, csize_t(sizeof(cl_mem)), addr kBuf)
      discard clSetKernelArg(kMatmulQkvFused, 2, csize_t(sizeof(cl_mem)), addr vBuf)
      discard clSetKernelArg(kMatmulQkvFused, 3, csize_t(sizeof(cl_mem)), addr normXBuf)
      discard clSetKernelArg(kMatmulQkvFused, 4, csize_t(sizeof(cl_mem)), addr weightsVramBuf)
      discard clSetKernelArg(kMatmulQkvFused, 5, csize_t(sizeof(uint64)), addr offQ)
      discard clSetKernelArg(kMatmulQkvFused, 6, csize_t(sizeof(uint64)), addr offK)
      discard clSetKernelArg(kMatmulQkvFused, 7, csize_t(sizeof(uint64)), addr offV)
      discard clSetKernelArg(kMatmulQkvFused, 8, csize_t(sizeof(int32)), addr inDimQ)
      var gQkv: csize_t = 2560
      discard clEnqueueNDRangeKernel(queue, kMatmulQkvFused, 1, nil, addr gQkv, nil, 0, nil, nil)

      discard clSetKernelArg(kRope, 0, csize_t(sizeof(cl_mem)), addr qBuf)
      discard clSetKernelArg(kRope, 1, csize_t(sizeof(cl_mem)), addr kBuf)
      discard clSetKernelArg(kRope, 2, csize_t(sizeof(cl_mem)), addr vBuf)
      discard clSetKernelArg(kRope, 3, csize_t(sizeof(cl_mem)), addr kvCacheBuf)
      discard clSetKernelArg(kRope, 4, csize_t(sizeof(int32)), addr lIdxArg)
      discard clSetKernelArg(kRope, 5, csize_t(sizeof(int32)), addr posArg)
      var gRope: csize_t = 32
      discard clEnqueueNDRangeKernel(queue, kRope, 1, nil, addr gRope, nil, 0, nil, nil)

      discard clSetKernelArg(kAttnParallel, 0, csize_t(sizeof(cl_mem)), addr attOutBuf)
      discard clSetKernelArg(kAttnParallel, 1, csize_t(sizeof(cl_mem)), addr qBuf)
      discard clSetKernelArg(kAttnParallel, 2, csize_t(sizeof(cl_mem)), addr kvCacheBuf)
      discard clSetKernelArg(kAttnParallel, 3, csize_t(sizeof(int32)), addr lIdxArg)
      discard clSetKernelArg(kAttnParallel, 4, csize_t(sizeof(int32)), addr posArg)
      var gAttn: csize_t = 32 * 32; var lAttn: csize_t = 32
      discard clEnqueueNDRangeKernel(queue, kAttnParallel, 1, nil, addr gAttn, addr lAttn, 0, nil, nil)

      var offOut = layers[l].attnOut
      discard clSetKernelArg(kMatmul, 0, csize_t(sizeof(cl_mem)), addr xProjBuf)
      discard clSetKernelArg(kMatmul, 1, csize_t(sizeof(cl_mem)), addr attOutBuf)
      discard clSetKernelArg(kMatmul, 2, csize_t(sizeof(cl_mem)), addr weightsVramBuf)
      discard clSetKernelArg(kMatmul, 3, csize_t(sizeof(uint64)), addr offOut)
      discard clSetKernelArg(kMatmul, 4, csize_t(sizeof(int32)), addr outDimQ)
      discard clSetKernelArg(kMatmul, 5, csize_t(sizeof(int32)), addr inDimQ)
      discard clEnqueueNDRangeKernel(queue, kMatmul, 1, nil, addr gDim, nil, 0, nil, nil)

      discard clSetKernelArg(kResAdd, 0, csize_t(sizeof(cl_mem)), addr xBuf)
      discard clSetKernelArg(kResAdd, 1, csize_t(sizeof(cl_mem)), addr xProjBuf)
      discard clSetKernelArg(kResAdd, 2, csize_t(sizeof(int32)), addr dimArg)
      discard clEnqueueNDRangeKernel(queue, kResAdd, 1, nil, addr gDim, nil, 0, nil, nil)

      var offFfnNorm = layers[l].ffnNorm
      discard clSetKernelArg(kRmsnorm, 0, csize_t(sizeof(cl_mem)), addr normXBuf)
      discard clSetKernelArg(kRmsnorm, 1, csize_t(sizeof(cl_mem)), addr xBuf)
      discard clSetKernelArg(kRmsnorm, 2, csize_t(sizeof(cl_mem)), addr weightsVramBuf)
      discard clSetKernelArg(kRmsnorm, 3, csize_t(sizeof(uint64)), addr offFfnNorm)
      discard clSetKernelArg(kRmsnorm, 4, csize_t(sizeof(int32)), addr dimArg)
      discard clEnqueueNDRangeKernel(queue, kRmsnorm, 1, nil, addr gDim, nil, 0, nil, nil)

      var offGate = layers[l].ffnGate; var offUp = layers[l].ffnUp
      discard clSetKernelArg(kFusedGateUpSwiglu, 0, csize_t(sizeof(cl_mem)), addr ffnActBuf)
      discard clSetKernelArg(kFusedGateUpSwiglu, 1, csize_t(sizeof(cl_mem)), addr normXBuf)
      discard clSetKernelArg(kFusedGateUpSwiglu, 2, csize_t(sizeof(cl_mem)), addr weightsVramBuf)
      discard clSetKernelArg(kFusedGateUpSwiglu, 3, csize_t(sizeof(uint64)), addr offGate)
      discard clSetKernelArg(kFusedGateUpSwiglu, 4, csize_t(sizeof(uint64)), addr offUp)
      discard clSetKernelArg(kFusedGateUpSwiglu, 5, csize_t(sizeof(int32)), addr inDimQ)
      var gFfn: csize_t = 5632
      discard clEnqueueNDRangeKernel(queue, kFusedGateUpSwiglu, 1, nil, addr gFfn, nil, 0, nil, nil)

      var offDown = layers[l].ffnDown; var hDimArg: int32 = 5632
      discard clSetKernelArg(kMatmul, 0, csize_t(sizeof(cl_mem)), addr xProjBuf)
      discard clSetKernelArg(kMatmul, 1, csize_t(sizeof(cl_mem)), addr ffnActBuf)
      discard clSetKernelArg(kMatmul, 2, csize_t(sizeof(cl_mem)), addr weightsVramBuf)
      discard clSetKernelArg(kMatmul, 3, csize_t(sizeof(uint64)), addr offDown)
      discard clSetKernelArg(kMatmul, 4, csize_t(sizeof(int32)), addr dimArg)
      discard clSetKernelArg(kMatmul, 5, csize_t(sizeof(int32)), addr hDimArg)
      discard clEnqueueNDRangeKernel(queue, kMatmul, 1, nil, addr gDim, nil, 0, nil, nil)

      discard clSetKernelArg(kResAdd, 0, csize_t(sizeof(cl_mem)), addr xBuf)
      discard clSetKernelArg(kResAdd, 1, csize_t(sizeof(cl_mem)), addr xProjBuf)
      discard clSetKernelArg(kResAdd, 2, csize_t(sizeof(int32)), addr dimArg)
      discard clEnqueueNDRangeKernel(queue, kResAdd, 1, nil, addr gDim, nil, 0, nil, nil)

    currentPos += 1

  for step in 0 ..< N_TOKENS:
    var dimArg: int32 = 2048
    var offOutNorm = outputNormOffset
    discard clSetKernelArg(kRmsnorm, 0, csize_t(sizeof(cl_mem)), addr normXBuf)
    discard clSetKernelArg(kRmsnorm, 1, csize_t(sizeof(cl_mem)), addr xBuf)
    discard clSetKernelArg(kRmsnorm, 2, csize_t(sizeof(cl_mem)), addr weightsVramBuf)
    discard clSetKernelArg(kRmsnorm, 3, csize_t(sizeof(uint64)), addr offOutNorm)
    discard clSetKernelArg(kRmsnorm, 4, csize_t(sizeof(int32)), addr dimArg)
    discard clEnqueueNDRangeKernel(queue, kRmsnorm, 1, nil, addr gDim, nil, 0, nil, nil)

    var offHead = outputOffset; var outDimVocab: int32 = 32000
    discard clSetKernelArg(kMatmul, 0, csize_t(sizeof(cl_mem)), addr logitsBuf)
    discard clSetKernelArg(kMatmul, 1, csize_t(sizeof(cl_mem)), addr normXBuf)
    discard clSetKernelArg(kMatmul, 2, csize_t(sizeof(cl_mem)), addr weightsVramBuf)
    discard clSetKernelArg(kMatmul, 3, csize_t(sizeof(uint64)), addr offHead)
    discard clSetKernelArg(kMatmul, 4, csize_t(sizeof(int32)), addr outDimVocab)
    discard clSetKernelArg(kMatmul, 5, csize_t(sizeof(int32)), addr dimArg)
    var gVocab: csize_t = 32000
    discard clEnqueueNDRangeKernel(queue, kMatmul, 1, nil, addr gVocab, nil, 0, nil, nil)

    # Captura exata de logits da Fase C
    var curLogits = newSeq[float32](vocabSize)
    discard clEnqueueReadBuffer(queue, logitsBuf, 1.cl_uint, 0, csize_t(vocabSize * sizeof(float32)), addr curLogits[0], 0, nil, nil)
    phaseCLogits[step] = curLogits

    discard clSetKernelArg(kSampleParallel, 0, csize_t(sizeof(cl_mem)), addr bestTokenBuf)
    discard clSetKernelArg(kSampleParallel, 1, csize_t(sizeof(cl_mem)), addr logitsBuf)
    discard clSetKernelArg(kSampleParallel, 2, csize_t(sizeof(int32)), addr outDimVocab)
    var gSample: csize_t = 256; var lSample: csize_t = 256
    discard clEnqueueNDRangeKernel(queue, kSampleParallel, 1, nil, addr gSample, addr lSample, 0, nil, nil)

    var chosenTok: int32 = 0
    discard clEnqueueReadBuffer(queue, bestTokenBuf, 1.cl_uint, 0, csize_t(sizeof(int32)), addr chosenTok, 0, nil, nil)
    phaseCTokens.add(chosenTok)

    # Forward
    var tokArg = chosenTok; var embOffArg = tokenEmbdOffset
    discard clSetKernelArg(kEmbed, 0, csize_t(sizeof(cl_mem)), addr xBuf)
    discard clSetKernelArg(kEmbed, 1, csize_t(sizeof(cl_mem)), addr weightsVramBuf)
    discard clSetKernelArg(kEmbed, 2, csize_t(sizeof(uint64)), addr embOffArg)
    discard clSetKernelArg(kEmbed, 3, csize_t(sizeof(int32)), addr tokArg)
    discard clEnqueueNDRangeKernel(queue, kEmbed, 1, nil, addr gDim, nil, 0, nil, nil)

    for l in 0 ..< 22:
      var lIdxArg = int32(l); var posArg = currentPos; var inDimQ: int32 = 2048; var outDimQ: int32 = 2048
      var offNorm = layers[l].attnNorm
      discard clSetKernelArg(kRmsnorm, 0, csize_t(sizeof(cl_mem)), addr normXBuf)
      discard clSetKernelArg(kRmsnorm, 1, csize_t(sizeof(cl_mem)), addr xBuf)
      discard clSetKernelArg(kRmsnorm, 2, csize_t(sizeof(cl_mem)), addr weightsVramBuf)
      discard clSetKernelArg(kRmsnorm, 3, csize_t(sizeof(uint64)), addr offNorm)
      discard clSetKernelArg(kRmsnorm, 4, csize_t(sizeof(int32)), addr dimArg)
      discard clEnqueueNDRangeKernel(queue, kRmsnorm, 1, nil, addr gDim, nil, 0, nil, nil)

      var offQ = layers[l].attnQ; var offK = layers[l].attnK; var offV = layers[l].attnV
      discard clSetKernelArg(kMatmulQkvFused, 0, csize_t(sizeof(cl_mem)), addr qBuf)
      discard clSetKernelArg(kMatmulQkvFused, 1, csize_t(sizeof(cl_mem)), addr kBuf)
      discard clSetKernelArg(kMatmulQkvFused, 2, csize_t(sizeof(cl_mem)), addr vBuf)
      discard clSetKernelArg(kMatmulQkvFused, 3, csize_t(sizeof(cl_mem)), addr normXBuf)
      discard clSetKernelArg(kMatmulQkvFused, 4, csize_t(sizeof(cl_mem)), addr weightsVramBuf)
      discard clSetKernelArg(kMatmulQkvFused, 5, csize_t(sizeof(uint64)), addr offQ)
      discard clSetKernelArg(kMatmulQkvFused, 6, csize_t(sizeof(uint64)), addr offK)
      discard clSetKernelArg(kMatmulQkvFused, 7, csize_t(sizeof(uint64)), addr offV)
      discard clSetKernelArg(kMatmulQkvFused, 8, csize_t(sizeof(int32)), addr inDimQ)
      var gQkv: csize_t = 2560
      discard clEnqueueNDRangeKernel(queue, kMatmulQkvFused, 1, nil, addr gQkv, nil, 0, nil, nil)

      discard clSetKernelArg(kRope, 0, csize_t(sizeof(cl_mem)), addr qBuf)
      discard clSetKernelArg(kRope, 1, csize_t(sizeof(cl_mem)), addr kBuf)
      discard clSetKernelArg(kRope, 2, csize_t(sizeof(cl_mem)), addr vBuf)
      discard clSetKernelArg(kRope, 3, csize_t(sizeof(cl_mem)), addr kvCacheBuf)
      discard clSetKernelArg(kRope, 4, csize_t(sizeof(int32)), addr lIdxArg)
      discard clSetKernelArg(kRope, 5, csize_t(sizeof(int32)), addr posArg)
      var gRope: csize_t = 32
      discard clEnqueueNDRangeKernel(queue, kRope, 1, nil, addr gRope, nil, 0, nil, nil)

      discard clSetKernelArg(kAttnParallel, 0, csize_t(sizeof(cl_mem)), addr attOutBuf)
      discard clSetKernelArg(kAttnParallel, 1, csize_t(sizeof(cl_mem)), addr qBuf)
      discard clSetKernelArg(kAttnParallel, 2, csize_t(sizeof(cl_mem)), addr kvCacheBuf)
      discard clSetKernelArg(kAttnParallel, 3, csize_t(sizeof(int32)), addr lIdxArg)
      discard clSetKernelArg(kAttnParallel, 4, csize_t(sizeof(int32)), addr posArg)
      var gAttn: csize_t = 32 * 32; var lAttn: csize_t = 32
      discard clEnqueueNDRangeKernel(queue, kAttnParallel, 1, nil, addr gAttn, addr lAttn, 0, nil, nil)

      var offOut = layers[l].attnOut
      discard clSetKernelArg(kMatmul, 0, csize_t(sizeof(cl_mem)), addr xProjBuf)
      discard clSetKernelArg(kMatmul, 1, csize_t(sizeof(cl_mem)), addr attOutBuf)
      discard clSetKernelArg(kMatmul, 2, csize_t(sizeof(cl_mem)), addr weightsVramBuf)
      discard clSetKernelArg(kMatmul, 3, csize_t(sizeof(uint64)), addr offOut)
      discard clSetKernelArg(kMatmul, 4, csize_t(sizeof(int32)), addr outDimQ)
      discard clSetKernelArg(kMatmul, 5, csize_t(sizeof(int32)), addr inDimQ)
      discard clEnqueueNDRangeKernel(queue, kMatmul, 1, nil, addr gDim, nil, 0, nil, nil)

      discard clSetKernelArg(kResAdd, 0, csize_t(sizeof(cl_mem)), addr xBuf)
      discard clSetKernelArg(kResAdd, 1, csize_t(sizeof(cl_mem)), addr xProjBuf)
      discard clSetKernelArg(kResAdd, 2, csize_t(sizeof(int32)), addr dimArg)
      discard clEnqueueNDRangeKernel(queue, kResAdd, 1, nil, addr gDim, nil, 0, nil, nil)

      var offFfnNorm = layers[l].ffnNorm
      discard clSetKernelArg(kRmsnorm, 0, csize_t(sizeof(cl_mem)), addr normXBuf)
      discard clSetKernelArg(kRmsnorm, 1, csize_t(sizeof(cl_mem)), addr xBuf)
      discard clSetKernelArg(kRmsnorm, 2, csize_t(sizeof(cl_mem)), addr weightsVramBuf)
      discard clSetKernelArg(kRmsnorm, 3, csize_t(sizeof(uint64)), addr offFfnNorm)
      discard clSetKernelArg(kRmsnorm, 4, csize_t(sizeof(int32)), addr dimArg)
      discard clEnqueueNDRangeKernel(queue, kRmsnorm, 1, nil, addr gDim, nil, 0, nil, nil)

      var offGate = layers[l].ffnGate; var offUp = layers[l].ffnUp
      discard clSetKernelArg(kFusedGateUpSwiglu, 0, csize_t(sizeof(cl_mem)), addr ffnActBuf)
      discard clSetKernelArg(kFusedGateUpSwiglu, 1, csize_t(sizeof(cl_mem)), addr normXBuf)
      discard clSetKernelArg(kFusedGateUpSwiglu, 2, csize_t(sizeof(cl_mem)), addr weightsVramBuf)
      discard clSetKernelArg(kFusedGateUpSwiglu, 3, csize_t(sizeof(uint64)), addr offGate)
      discard clSetKernelArg(kFusedGateUpSwiglu, 4, csize_t(sizeof(uint64)), addr offUp)
      discard clSetKernelArg(kFusedGateUpSwiglu, 5, csize_t(sizeof(int32)), addr inDimQ)
      var gFfn: csize_t = 5632
      discard clEnqueueNDRangeKernel(queue, kFusedGateUpSwiglu, 1, nil, addr gFfn, nil, 0, nil, nil)

      var offDown = layers[l].ffnDown; var hDimArg: int32 = 5632
      discard clSetKernelArg(kMatmul, 0, csize_t(sizeof(cl_mem)), addr xProjBuf)
      discard clSetKernelArg(kMatmul, 1, csize_t(sizeof(cl_mem)), addr ffnActBuf)
      discard clSetKernelArg(kMatmul, 2, csize_t(sizeof(cl_mem)), addr weightsVramBuf)
      discard clSetKernelArg(kMatmul, 3, csize_t(sizeof(uint64)), addr offDown)
      discard clSetKernelArg(kMatmul, 4, csize_t(sizeof(int32)), addr dimArg)
      discard clSetKernelArg(kMatmul, 5, csize_t(sizeof(int32)), addr hDimArg)
      discard clEnqueueNDRangeKernel(queue, kMatmul, 1, nil, addr gDim, nil, 0, nil, nil)

      discard clSetKernelArg(kResAdd, 0, csize_t(sizeof(cl_mem)), addr xBuf)
      discard clSetKernelArg(kResAdd, 1, csize_t(sizeof(cl_mem)), addr xProjBuf)
      discard clSetKernelArg(kResAdd, 2, csize_t(sizeof(int32)), addr dimArg)
      discard clEnqueueNDRangeKernel(queue, kResAdd, 1, nil, addr gDim, nil, 0, nil, nil)

    currentPos += 1

  echo fmt"[+] Fase C gerou {phaseCTokens.len} tokens com sucesso!"

  # ----------------------------------------------------------------------------
  # EXECUÇÃO FASE D: 32 TOKENS EM 1 ÚNICO DISPATCH COM LOGITS GRAVADOS NA VRAM
  # ----------------------------------------------------------------------------
  echo fmt"\n[*] Executando Fase D: {N_TOKENS} tokens (Megakernel Soberano: 1 UNICO DISPATCH)..."
  var zeroVec = newSeq[float32](kvCacheBytes div sizeof(float32))
  discard clEnqueueWriteBuffer(queue, kvCacheBuf, 1.cl_uint, 0, csize_t(kvCacheBytes), addr zeroVec[0], 0, nil, nil)

  var historyBuf = clCreateBuffer(context, CL_MEM_READ_WRITE, csize_t(maxContext * sizeof(int32)), nil, addr err)
  var initialHistory = newSeq[int32](maxContext)
  for idx, tok in promptTokens:
    initialHistory[idx] = tok
  discard clEnqueueWriteBuffer(queue, historyBuf, 1.cl_uint, 0, csize_t(maxContext * sizeof(int32)), addr initialHistory[0], 0, nil, nil)

  var initState = GpuAutoregressiveState(
    promptLen: int32(promptTokens.len),
    maxNewTokens: int32(N_TOKENS),
    currentPos: 0,
    currentToken: promptTokens[0],
    eosToken: 2'i32,
    totalTokensGenerated: 0
  )
  var stateBuf = clCreateBuffer(context, CL_MEM_READ_WRITE or CL_MEM_COPY_HOST_PTR, csize_t(sizeof(GpuAutoregressiveState)), addr initState, addr err)

  var stepLogitsBuf = clCreateBuffer(context, CL_MEM_READ_WRITE, csize_t(N_TOKENS * vocabSize * sizeof(float32)), nil, addr err)

  var embedOffset = tokenEmbdOffset
  var outNormOff = outputNormOffset
  var outOff = outputOffset

  discard clSetKernelArg(kMegakernel, 0, csize_t(sizeof(cl_mem)), addr stateBuf)
  discard clSetKernelArg(kMegakernel, 1, csize_t(sizeof(cl_mem)), addr historyBuf)
  discard clSetKernelArg(kMegakernel, 2, csize_t(sizeof(cl_mem)), addr layersBuf)
  discard clSetKernelArg(kMegakernel, 3, csize_t(sizeof(cl_mem)), addr weightsVramBuf)
  discard clSetKernelArg(kMegakernel, 4, csize_t(sizeof(uint64)), addr embedOffset)
  discard clSetKernelArg(kMegakernel, 5, csize_t(sizeof(uint64)), addr outNormOff)
  discard clSetKernelArg(kMegakernel, 6, csize_t(sizeof(uint64)), addr outOff)
  discard clSetKernelArg(kMegakernel, 7, csize_t(sizeof(cl_mem)), addr xBuf)
  discard clSetKernelArg(kMegakernel, 8, csize_t(sizeof(cl_mem)), addr normXBuf)
  discard clSetKernelArg(kMegakernel, 9, csize_t(sizeof(cl_mem)), addr qBuf)
  discard clSetKernelArg(kMegakernel, 10, csize_t(sizeof(cl_mem)), addr kBuf)
  discard clSetKernelArg(kMegakernel, 11, csize_t(sizeof(cl_mem)), addr vBuf)
  discard clSetKernelArg(kMegakernel, 12, csize_t(sizeof(cl_mem)), addr attOutBuf)
  discard clSetKernelArg(kMegakernel, 13, csize_t(sizeof(cl_mem)), addr xProjBuf)
  discard clSetKernelArg(kMegakernel, 14, csize_t(sizeof(cl_mem)), addr ffnActBuf)
  discard clSetKernelArg(kMegakernel, 15, csize_t(sizeof(cl_mem)), addr kvCacheBuf)
  discard clSetKernelArg(kMegakernel, 16, csize_t(sizeof(cl_mem)), addr logitsBuf)
  discard clSetKernelArg(kMegakernel, 17, csize_t(sizeof(cl_mem)), addr stepLogitsBuf)

  var gSizeD: csize_t = 256
  var lSizeD: csize_t = 256
  var eventD: cl_event

  let t0 = getMonoTime()
  err = clEnqueueNDRangeKernel(queue, kMegakernel, 1, nil, addr gSizeD, addr lSizeD, 0, nil, addr eventD)
  discard clWaitForEvents(1, addr eventD)
  let t1 = getMonoTime()
  let elapsedMs = inMicroseconds(t1 - t0).float / 1000.0

  var finalStateD: GpuAutoregressiveState
  var finalHistoryD = newSeq[int32](maxContext)
  var allDLogitsFlat = newSeq[float32](N_TOKENS * vocabSize)

  discard clEnqueueReadBuffer(queue, stateBuf, 1.cl_uint, 0, csize_t(sizeof(GpuAutoregressiveState)), addr finalStateD, 0, nil, nil)
  discard clEnqueueReadBuffer(queue, historyBuf, 1.cl_uint, 0, csize_t(maxContext * sizeof(int32)), addr finalHistoryD[0], 0, nil, nil)
  discard clEnqueueReadBuffer(queue, stepLogitsBuf, 1.cl_uint, 0, csize_t(N_TOKENS * vocabSize * sizeof(float32)), addr allDLogitsFlat[0], 0, nil, nil)

  var phaseDTokens: seq[int32] = @[]
  for i in promptTokens.len ..< promptTokens.len + int(finalStateD.totalTokensGenerated):
    phaseDTokens.add(finalHistoryD[i])

  echo fmt"[+] Fase D gerou {phaseDTokens.len} tokens em {elapsedMs:.2f} ms ({phaseDTokens.len.float / (elapsedMs / 1000.0):.2f} tok/s)!"

  # ----------------------------------------------------------------------------
  # COMPARACAO MATEMATICA COMPLETA DE 32 TOKENS E LOGITS (CONTRATO RIGOROSO)
  # ----------------------------------------------------------------------------
  const
    REQUIRED_TOKENS = 32
    MAX_ALLOWED_LOGIT_DIFF: float32 = 1.0e-4'f32 # Tolerância máxima de FP32
    MAX_ALLOWED_MEAN_DIFF: float32  = 1.0e-5'f32 # Tolerância média de FP32

  echo "\n=========================================================================================================="
  echo "  AUDITORIA RIGOROSA: COMPARACAO PASSO A PASSO DE 32 TOKENS E LOGITS (FASE C vs FASE D)"
  echo "  Contrato: Exatamente 32 Tokens, Max Diff <= 1e-4, Mean Diff <= 1e-5, Rejeicao de NaN/Inf"
  echo "=========================================================================================================="
  echo " Passo | Token Fase C       | Token Fase D       | Status Paridade | Max Logit Diff | Mean Logit Diff"
  echo "-------+--------------------+--------------------+-----------------+----------------+-----------------"

  var auditPassed = true
  var failureReason = ""
  var overallMaxDiff = 0.0f
  var overallMeanDiffSum = 0.0f

  if phaseCTokens.len != REQUIRED_TOKENS or phaseDTokens.len != REQUIRED_TOKENS:
    auditPassed = false
    failureReason = fmt"Contagem incorreta de tokens gerados: Fase C = {phaseCTokens.len}, Fase D = {phaseDTokens.len} (Esperado: exatamente {REQUIRED_TOKENS})"

  var stepComparisonList = newSeq[string]()

  for step in 0 ..< REQUIRED_TOKENS:
    if step >= phaseCTokens.len or step >= phaseDTokens.len:
      break

    let tokC = phaseCTokens[step]
    let tokD = phaseDTokens[step]
    let strC = cleanToken(vocabList[tokC]).replace("\n", "\\n")
    let strD = cleanToken(vocabList[tokD]).replace("\n", "\\n")
    let tokenMatch = (tokC == tokD)

    # Compara os 32.000 logits deste passo
    let baseD = step * int(vocabSize)
    var stepMaxDiff = 0.0f
    var stepDiffSum = 0.0f
    var hasNanOrInf = false

    for i in 0 ..< int(vocabSize):
      let valC = phaseCLogits[step][i]
      let valD = allDLogitsFlat[baseD + i]

      if classify(valC) in {fcNan, fcInf, fcNegInf} or classify(valD) in {fcNan, fcInf, fcNegInf}:
        hasNanOrInf = true
        break

      let diff = abs(valC - valD)
      if diff > stepMaxDiff: stepMaxDiff = diff
      stepDiffSum += diff

    let stepMeanDiff = stepDiffSum / float(vocabSize)
    if stepMaxDiff > overallMaxDiff: overallMaxDiff = stepMaxDiff
    overallMeanDiffSum += stepMeanDiff

    var stepStatus = "[EXATO]"
    if hasNanOrInf:
      stepStatus = "[NAN/INF]"
      auditPassed = false
      failureReason = fmt"Detectado valor NaN/Inf no passo {step+1}"
    elif not tokenMatch:
      stepStatus = "[DIVERGENTE]"
      auditPassed = false
      failureReason = fmt"Divergência de token no passo {step+1}: C={tokC} ('{strC}') vs D={tokD} ('{strD}')"
    elif stepMaxDiff > MAX_ALLOWED_LOGIT_DIFF:
      stepStatus = "[DIFF_ALTO]"
      auditPassed = false
      failureReason = fmt"Desvio máximo de logit no passo {step+1} ({stepMaxDiff:.6f}) excedeu teto {MAX_ALLOWED_LOGIT_DIFF:.6f}"
    elif stepMeanDiff > MAX_ALLOWED_MEAN_DIFF:
      stepStatus = "[MEDIA_ALTA]"
      auditPassed = false
      failureReason = fmt"Desvio médio de logit no passo {step+1} ({stepMeanDiff:.8f}) excedeu teto {MAX_ALLOWED_MEAN_DIFF:.8f}"

    echo fmt"  {step+1:2d}   | ID {tokC:5d} ('{strC:^7s}') | ID {tokD:5d} ('{strD:^7s}') | {stepStatus:^15s} | {stepMaxDiff:14.6f} | {stepMeanDiff:15.8f}"
    stepComparisonList.add(fmt"Passo {step+1}: C={tokC} D={tokD} Status={stepStatus} MaxDiff={stepMaxDiff:.6f} MeanDiff={stepMeanDiff:.8f}")

  echo "=========================================================================================================="
  let avgMeanDiff = if REQUIRED_TOKENS > 0: overallMeanDiffSum / float(REQUIRED_TOKENS) else: 0.0f
  echo fmt"[+] Desvio Maximo Global de Logits em 32 Passos: {overallMaxDiff:.6f} (Teto permitido: {MAX_ALLOWED_LOGIT_DIFF:.6f})"
  echo fmt"[+] Desvio Medio Global de Logits em 32 Passos:  {avgMeanDiff:.8f} (Teto permitido: {MAX_ALLOWED_MEAN_DIFF:.8f})"
  echo "----------------------------------------------------------------------------------------------------------"

  # Salva evidência em arquivo bruto para auditoria
  let outDir = "rounds" / "round-02" / "evidence" / "outputs"
  if not dirExists(outDir): createDir(outDir)
  let rawAuditFile = outDir / "parity_c_vs_d_32_tokens.txt"
  var rawOutputContent = fmt"=== AUDITORIA DE PARIDADE C-D 32 TOKENS ===\nData: {now()}\n"
  rawOutputContent &= fmt"Tokens C ({phaseCTokens.len}): {phaseCTokens}\n"
  rawOutputContent &= fmt"Tokens D ({phaseDTokens.len}): {phaseDTokens}\n"
  rawOutputContent &= fmt"Overall Max Logit Diff: {overallMaxDiff:.6f}\n"
  rawOutputContent &= fmt"Overall Mean Logit Diff: {avgMeanDiff:.8f}\n"
  rawOutputContent &= "Detalhes por passo:\n" & stepComparisonList.join("\n") & "\n"
  writeFile(rawAuditFile, rawOutputContent)

  if auditPassed:
    echo "[PASS] PARIDADE MATEMATICA E DETERMINISMO RIGOROSO (32/32 TOKENS & LOGITS COM TOLERANCIA ESTIPULADA) COMPROVADOS!"
  else:
    echo fmt"[FAIL] REPROVADO NA AUDITORIA RIGOROSA: {failureReason}"
    quit(1)

main()
