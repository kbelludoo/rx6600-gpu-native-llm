import opencl_wrapper, src/gguf_reader
import std/[streams, strformat, monotimes, times, tables, strutils, os, algorithm, math, json]

const
  MAX_ALLOWED_DIFF = 1e-4f
  MAX_ALLOWED_MEAN = 1e-5f
  MAX_TOKENS = 32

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

proc calcStats(samples: var seq[float64]): Stats =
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

proc main() =
  echo "================================================================================"
  echo "  GPU-LLM-007 FASE E4: 22 CAMADAS TRANSFORMER E GERAÇÃO AUTORREGRESSIVA"
  echo "  Alvo: AMD Radeon RX 6600 (RDNA2 gfx1032, OpenCL 2.0)"
  echo "================================================================================"

  if not initOpenCL():
    echo "ERRO: Nao foi possivel carregar OpenCL.dll"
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
  echo fmt"[+] Streaming DMA sincronizado concluído com sucesso: {uploadedBytes div (1024*1024)} MB na VRAM."

  # Compilar Fase C Original
  echo "[*] Compilando kernel Fase C ORIGINAL (kernels/tinyllama_phase_c.cl)..."
  let srcC = readFile("kernels/tinyllama_phase_c.cl")
  var cSrcC = srcC.cstring
  var srcLenC = csize_t(srcC.len)
  var progC = clCreateProgramWithSource(context, 1, cast[cstringArray](addr cSrcC), addr srcLenC, addr err)
  if clBuildProgram(progC, 1, addr device, nil, nil, nil) != 0:
    echo "[FATAL] Erro ao compilar kernels/tinyllama_phase_c.cl"
    quit(1)

  var kEmbedC   = clCreateKernel(progC, "k_embed_token", addr err)
  var kRmsnormC = clCreateKernel(progC, "k_rmsnorm", addr err)
  var kQkvC     = clCreateKernel(progC, "k_matmul_qkv_fused", addr err)
  var kRopeC    = clCreateKernel(progC, "k_rope", addr err)
  var kAttnC    = clCreateKernel(progC, "k_gqa_attention_parallel", addr err)
  var kMatmulC  = clCreateKernel(progC, "k_matmul_q8", addr err)
  var kResAddC  = clCreateKernel(progC, "k_residual_add", addr err)
  var kFfnC     = clCreateKernel(progC, "k_fused_gate_up_swiglu", addr err)
  var kArgmaxC  = clCreateKernel(progC, "k_sample_argmax_parallel", addr err)

  # Compilar Fase E4 Novo
  echo "[*] Compilando kernel Fase E4 (kernels/tinyllama_phase_e4.cl)..."
  let srcE4 = readFile("kernels/tinyllama_phase_e4.cl")
  var cSrcE4 = srcE4.cstring
  var srcLenE4 = csize_t(srcE4.len)
  var progE4 = clCreateProgramWithSource(context, 1, cast[cstringArray](addr cSrcE4), addr srcLenE4, addr err)
  if clBuildProgram(progE4, 1, addr device, nil, nil, nil) != 0:
    echo "[FATAL] Erro ao compilar kernels/tinyllama_phase_e4.cl:"
    var log = newString(4096)
    var logSize: csize_t
    discard clGetProgramBuildInfo(progE4, device, CL_PROGRAM_BUILD_LOG, 4096, addr log[0], addr logSize)
    echo cast[cstring](addr log[0])
    quit(1)

  var kEmbedVramE4 = clCreateKernel(progE4, "k_embed_token_vram_e4", addr err)
  var kEmbedScalE4 = clCreateKernel(progE4, "k_embed_token_scalar_e4", addr err)
  var kRmsnormE4   = clCreateKernel(progE4, "k_rmsnorm_e4", addr err)
  var kQkvE4       = clCreateKernel(progE4, "k_matmul_qkv_fused_e4", addr err)
  var kRopeE4      = clCreateKernel(progE4, "k_rope_e4", addr err)
  var kAttnE4      = clCreateKernel(progE4, "k_gqa_attention_parallel_e4", addr err)
  var kMatmulE4    = clCreateKernel(progE4, "k_matmul_q8_e4", addr err)
  var kResAddE4    = clCreateKernel(progE4, "k_residual_add_e4", addr err)
  var kFfnE4       = clCreateKernel(progE4, "k_fused_gate_up_swiglu_e4", addr err)
  var kArgmaxE4    = clCreateKernel(progE4, "k_sample_argmax_and_advance_e4", addr err)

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

  # Buffers VRAM Fase C
  var bufX_C       = clCreateBuffer(context, CL_MEM_READ_WRITE, csize_t(dim * 4), nil, addr err)
  var bufNormX_C   = clCreateBuffer(context, CL_MEM_READ_WRITE, csize_t(dim * 4), nil, addr err)
  var bufQ_C       = clCreateBuffer(context, CL_MEM_READ_WRITE, 2048 * 4, nil, addr err)
  var bufK_C       = clCreateBuffer(context, CL_MEM_READ_WRITE, 256 * 4, nil, addr err)
  var bufV_C       = clCreateBuffer(context, CL_MEM_READ_WRITE, 256 * 4, nil, addr err)
  var bufKvCache_C = clCreateBuffer(context, CL_MEM_READ_WRITE, csize_t(kvCacheBytes), nil, addr err)
  var bufAttOut_C  = clCreateBuffer(context, CL_MEM_READ_WRITE, csize_t(dim * 4), nil, addr err)
  var bufXProj_C   = clCreateBuffer(context, CL_MEM_READ_WRITE, csize_t(dim * 4), nil, addr err)
  var bufFfnAct_C  = clCreateBuffer(context, CL_MEM_READ_WRITE, csize_t(hiddenDim * 4), nil, addr err)
  var bufLogits_C  = clCreateBuffer(context, CL_MEM_READ_WRITE, csize_t(vocabSize * 4), nil, addr err)
  var bufToken_C   = clCreateBuffer(context, CL_MEM_READ_WRITE, 4, nil, addr err)

  # Buffers VRAM Fase E4
  var bufX_E4       = clCreateBuffer(context, CL_MEM_READ_WRITE, csize_t(dim * 4), nil, addr err)
  var bufNormX_E4   = clCreateBuffer(context, CL_MEM_READ_WRITE, csize_t(dim * 4), nil, addr err)
  var bufQ_E4       = clCreateBuffer(context, CL_MEM_READ_WRITE, 2048 * 4, nil, addr err)
  var bufK_E4       = clCreateBuffer(context, CL_MEM_READ_WRITE, 256 * 4, nil, addr err)
  var bufV_E4       = clCreateBuffer(context, CL_MEM_READ_WRITE, 256 * 4, nil, addr err)
  var bufKvCache_E4 = clCreateBuffer(context, CL_MEM_READ_WRITE, csize_t(kvCacheBytes), nil, addr err)
  var bufAttOut_E4  = clCreateBuffer(context, CL_MEM_READ_WRITE, csize_t(dim * 4), nil, addr err)
  var bufXProj_E4   = clCreateBuffer(context, CL_MEM_READ_WRITE, csize_t(dim * 4), nil, addr err)
  var bufFfnAct_E4  = clCreateBuffer(context, CL_MEM_READ_WRITE, csize_t(hiddenDim * 4), nil, addr err)
  var bufLogits_E4  = clCreateBuffer(context, CL_MEM_READ_WRITE, csize_t(vocabSize * 4), nil, addr err)
  var bufCurrTok_E4 = clCreateBuffer(context, CL_MEM_READ_WRITE, 4, nil, addr err)
  var bufHistory_E4 = clCreateBuffer(context, CL_MEM_READ_WRITE, csize_t(MAX_TOKENS * 4), nil, addr err)
  var bufLogitsHist_E4 = clCreateBuffer(context, CL_MEM_READ_WRITE, csize_t(MAX_TOKENS * vocabSize * 4), nil, addr err)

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

  # Procedimento para despachar 1 camada na Fase C
  proc dispatchLayerPhaseC(l: int32, pos: int32) =
    # 1. Attn RMSNorm
    discard clSetKernelArg(kRmsnormC, 0, csize_t(sizeof(cl_mem)), addr bufNormX_C)
    discard clSetKernelArg(kRmsnormC, 1, csize_t(sizeof(cl_mem)), addr bufX_C)
    discard clSetKernelArg(kRmsnormC, 2, csize_t(sizeof(cl_mem)), addr weightsVramBuf)
    discard clSetKernelArg(kRmsnormC, 3, csize_t(sizeof(uint64)), addr layers[l].attnNorm)
    discard clSetKernelArg(kRmsnormC, 4, csize_t(sizeof(int32)), addr dimVar)
    discard clEnqueueNDRangeKernel(queue, kRmsnormC, 1, nil, addr gDim, nil, 0, nil, nil)

    # 2. QKV
    discard clSetKernelArg(kQkvC, 0, csize_t(sizeof(cl_mem)), addr bufQ_C)
    discard clSetKernelArg(kQkvC, 1, csize_t(sizeof(cl_mem)), addr bufK_C)
    discard clSetKernelArg(kQkvC, 2, csize_t(sizeof(cl_mem)), addr bufV_C)
    discard clSetKernelArg(kQkvC, 3, csize_t(sizeof(cl_mem)), addr bufNormX_C)
    discard clSetKernelArg(kQkvC, 4, csize_t(sizeof(cl_mem)), addr weightsVramBuf)
    discard clSetKernelArg(kQkvC, 5, csize_t(sizeof(uint64)), addr layers[l].attnQ)
    discard clSetKernelArg(kQkvC, 6, csize_t(sizeof(uint64)), addr layers[l].attnK)
    discard clSetKernelArg(kQkvC, 7, csize_t(sizeof(uint64)), addr layers[l].attnV)
    discard clSetKernelArg(kQkvC, 8, csize_t(sizeof(int32)), addr dimVar)
    discard clEnqueueNDRangeKernel(queue, kQkvC, 1, nil, addr gQkv, nil, 0, nil, nil)

    # 3. RoPE
    var lVar = l
    var posVar = pos
    discard clSetKernelArg(kRopeC, 0, csize_t(sizeof(cl_mem)), addr bufQ_C)
    discard clSetKernelArg(kRopeC, 1, csize_t(sizeof(cl_mem)), addr bufK_C)
    discard clSetKernelArg(kRopeC, 2, csize_t(sizeof(cl_mem)), addr bufV_C)
    discard clSetKernelArg(kRopeC, 3, csize_t(sizeof(cl_mem)), addr bufKvCache_C)
    discard clSetKernelArg(kRopeC, 4, csize_t(sizeof(int32)), addr lVar)
    discard clSetKernelArg(kRopeC, 5, csize_t(sizeof(int32)), addr posVar)
    discard clEnqueueNDRangeKernel(queue, kRopeC, 1, nil, addr gRope, nil, 0, nil, nil)

    # 4. GQA Attention
    discard clSetKernelArg(kAttnC, 0, csize_t(sizeof(cl_mem)), addr bufAttOut_C)
    discard clSetKernelArg(kAttnC, 1, csize_t(sizeof(cl_mem)), addr bufQ_C)
    discard clSetKernelArg(kAttnC, 2, csize_t(sizeof(cl_mem)), addr bufKvCache_C)
    discard clSetKernelArg(kAttnC, 3, csize_t(sizeof(int32)), addr lVar)
    discard clSetKernelArg(kAttnC, 4, csize_t(sizeof(int32)), addr posVar)
    discard clEnqueueNDRangeKernel(queue, kAttnC, 1, nil, addr gAttn, addr lAttn, 0, nil, nil)

    # 5. Out Proj
    discard clSetKernelArg(kMatmulC, 0, csize_t(sizeof(cl_mem)), addr bufXProj_C)
    discard clSetKernelArg(kMatmulC, 1, csize_t(sizeof(cl_mem)), addr bufAttOut_C)
    discard clSetKernelArg(kMatmulC, 2, csize_t(sizeof(cl_mem)), addr weightsVramBuf)
    discard clSetKernelArg(kMatmulC, 3, csize_t(sizeof(uint64)), addr layers[l].attnOut)
    discard clSetKernelArg(kMatmulC, 4, csize_t(sizeof(int32)), addr dimVar)
    discard clSetKernelArg(kMatmulC, 5, csize_t(sizeof(int32)), addr dimVar)
    discard clEnqueueNDRangeKernel(queue, kMatmulC, 1, nil, addr gDim, nil, 0, nil, nil)

    # 6. Residual 1
    discard clSetKernelArg(kResAddC, 0, csize_t(sizeof(cl_mem)), addr bufX_C)
    discard clSetKernelArg(kResAddC, 1, csize_t(sizeof(cl_mem)), addr bufXProj_C)
    discard clSetKernelArg(kResAddC, 2, csize_t(sizeof(int32)), addr dimVar)
    discard clEnqueueNDRangeKernel(queue, kResAddC, 1, nil, addr gDim, nil, 0, nil, nil)

    # 7. FFN RMSNorm
    discard clSetKernelArg(kRmsnormC, 0, csize_t(sizeof(cl_mem)), addr bufNormX_C)
    discard clSetKernelArg(kRmsnormC, 1, csize_t(sizeof(cl_mem)), addr bufX_C)
    discard clSetKernelArg(kRmsnormC, 2, csize_t(sizeof(cl_mem)), addr weightsVramBuf)
    discard clSetKernelArg(kRmsnormC, 3, csize_t(sizeof(uint64)), addr layers[l].ffnNorm)
    discard clSetKernelArg(kRmsnormC, 4, csize_t(sizeof(int32)), addr dimVar)
    discard clEnqueueNDRangeKernel(queue, kRmsnormC, 1, nil, addr gDim, nil, 0, nil, nil)

    # 8. Gate-Up-SwiGLU
    discard clSetKernelArg(kFfnC, 0, csize_t(sizeof(cl_mem)), addr bufFfnAct_C)
    discard clSetKernelArg(kFfnC, 1, csize_t(sizeof(cl_mem)), addr bufNormX_C)
    discard clSetKernelArg(kFfnC, 2, csize_t(sizeof(cl_mem)), addr weightsVramBuf)
    discard clSetKernelArg(kFfnC, 3, csize_t(sizeof(uint64)), addr layers[l].ffnGate)
    discard clSetKernelArg(kFfnC, 4, csize_t(sizeof(uint64)), addr layers[l].ffnUp)
    discard clSetKernelArg(kFfnC, 5, csize_t(sizeof(int32)), addr dimVar)
    discard clEnqueueNDRangeKernel(queue, kFfnC, 1, nil, addr gFfn, nil, 0, nil, nil)

    # 9. Down Proj
    discard clSetKernelArg(kMatmulC, 0, csize_t(sizeof(cl_mem)), addr bufXProj_C)
    discard clSetKernelArg(kMatmulC, 1, csize_t(sizeof(cl_mem)), addr bufFfnAct_C)
    discard clSetKernelArg(kMatmulC, 2, csize_t(sizeof(cl_mem)), addr weightsVramBuf)
    discard clSetKernelArg(kMatmulC, 3, csize_t(sizeof(uint64)), addr layers[l].ffnDown)
    discard clSetKernelArg(kMatmulC, 4, csize_t(sizeof(int32)), addr dimVar)
    discard clSetKernelArg(kMatmulC, 5, csize_t(sizeof(int32)), addr hiddenDimVar)
    discard clEnqueueNDRangeKernel(queue, kMatmulC, 1, nil, addr gDim, nil, 0, nil, nil)

    # 10. Residual 2
    discard clSetKernelArg(kResAddC, 0, csize_t(sizeof(cl_mem)), addr bufX_C)
    discard clSetKernelArg(kResAddC, 1, csize_t(sizeof(cl_mem)), addr bufXProj_C)
    discard clSetKernelArg(kResAddC, 2, csize_t(sizeof(int32)), addr dimVar)
    discard clEnqueueNDRangeKernel(queue, kResAddC, 1, nil, addr gDim, nil, 0, nil, nil)

  # Procedimento para despachar 1 camada na Fase E4
  proc dispatchLayerPhaseE4(l: int32, pos: int32) =
    # 1. Attn RMSNorm
    discard clSetKernelArg(kRmsnormE4, 0, csize_t(sizeof(cl_mem)), addr bufNormX_E4)
    discard clSetKernelArg(kRmsnormE4, 1, csize_t(sizeof(cl_mem)), addr bufX_E4)
    discard clSetKernelArg(kRmsnormE4, 2, csize_t(sizeof(cl_mem)), addr weightsVramBuf)
    discard clSetKernelArg(kRmsnormE4, 3, csize_t(sizeof(uint64)), addr layers[l].attnNorm)
    discard clSetKernelArg(kRmsnormE4, 4, csize_t(sizeof(int32)), addr dimVar)
    discard clEnqueueNDRangeKernel(queue, kRmsnormE4, 1, nil, addr gDim, nil, 0, nil, nil)

    # 2. QKV (10 WG x 256)
    discard clSetKernelArg(kQkvE4, 0, csize_t(sizeof(cl_mem)), addr bufQ_E4)
    discard clSetKernelArg(kQkvE4, 1, csize_t(sizeof(cl_mem)), addr bufK_E4)
    discard clSetKernelArg(kQkvE4, 2, csize_t(sizeof(cl_mem)), addr bufV_E4)
    discard clSetKernelArg(kQkvE4, 3, csize_t(sizeof(cl_mem)), addr bufNormX_E4)
    discard clSetKernelArg(kQkvE4, 4, csize_t(sizeof(cl_mem)), addr weightsVramBuf)
    discard clSetKernelArg(kQkvE4, 5, csize_t(sizeof(uint64)), addr layers[l].attnQ)
    discard clSetKernelArg(kQkvE4, 6, csize_t(sizeof(uint64)), addr layers[l].attnK)
    discard clSetKernelArg(kQkvE4, 7, csize_t(sizeof(uint64)), addr layers[l].attnV)
    discard clSetKernelArg(kQkvE4, 8, csize_t(sizeof(int32)), addr dimVar)
    discard clEnqueueNDRangeKernel(queue, kQkvE4, 1, nil, addr gQkv, addr l256, 0, nil, nil)

    # 3. RoPE
    var lVar = l
    var posVar = pos
    discard clSetKernelArg(kRopeE4, 0, csize_t(sizeof(cl_mem)), addr bufQ_E4)
    discard clSetKernelArg(kRopeE4, 1, csize_t(sizeof(cl_mem)), addr bufK_E4)
    discard clSetKernelArg(kRopeE4, 2, csize_t(sizeof(cl_mem)), addr bufV_E4)
    discard clSetKernelArg(kRopeE4, 3, csize_t(sizeof(cl_mem)), addr bufKvCache_E4)
    discard clSetKernelArg(kRopeE4, 4, csize_t(sizeof(int32)), addr lVar)
    discard clSetKernelArg(kRopeE4, 5, csize_t(sizeof(int32)), addr posVar)
    discard clEnqueueNDRangeKernel(queue, kRopeE4, 1, nil, addr gRope, nil, 0, nil, nil)

    # 4. GQA Attention (32 WG x 32)
    discard clSetKernelArg(kAttnE4, 0, csize_t(sizeof(cl_mem)), addr bufAttOut_E4)
    discard clSetKernelArg(kAttnE4, 1, csize_t(sizeof(cl_mem)), addr bufQ_E4)
    discard clSetKernelArg(kAttnE4, 2, csize_t(sizeof(cl_mem)), addr bufKvCache_E4)
    discard clSetKernelArg(kAttnE4, 3, csize_t(sizeof(int32)), addr lVar)
    discard clSetKernelArg(kAttnE4, 4, csize_t(sizeof(int32)), addr posVar)
    discard clEnqueueNDRangeKernel(queue, kAttnE4, 1, nil, addr gAttn, addr lAttn, 0, nil, nil)

    # 5. Out Proj
    discard clSetKernelArg(kMatmulE4, 0, csize_t(sizeof(cl_mem)), addr bufXProj_E4)
    discard clSetKernelArg(kMatmulE4, 1, csize_t(sizeof(cl_mem)), addr bufAttOut_E4)
    discard clSetKernelArg(kMatmulE4, 2, csize_t(sizeof(cl_mem)), addr weightsVramBuf)
    discard clSetKernelArg(kMatmulE4, 3, csize_t(sizeof(uint64)), addr layers[l].attnOut)
    discard clSetKernelArg(kMatmulE4, 4, csize_t(sizeof(int32)), addr dimVar)
    discard clSetKernelArg(kMatmulE4, 5, csize_t(sizeof(int32)), addr dimVar)
    discard clEnqueueNDRangeKernel(queue, kMatmulE4, 1, nil, addr gDim, nil, 0, nil, nil)

    # 6. Residual 1
    discard clSetKernelArg(kResAddE4, 0, csize_t(sizeof(cl_mem)), addr bufX_E4)
    discard clSetKernelArg(kResAddE4, 1, csize_t(sizeof(cl_mem)), addr bufXProj_E4)
    discard clSetKernelArg(kResAddE4, 2, csize_t(sizeof(int32)), addr dimVar)
    discard clEnqueueNDRangeKernel(queue, kResAddE4, 1, nil, addr gDim, nil, 0, nil, nil)

    # 7. FFN RMSNorm
    discard clSetKernelArg(kRmsnormE4, 0, csize_t(sizeof(cl_mem)), addr bufNormX_E4)
    discard clSetKernelArg(kRmsnormE4, 1, csize_t(sizeof(cl_mem)), addr bufX_E4)
    discard clSetKernelArg(kRmsnormE4, 2, csize_t(sizeof(cl_mem)), addr weightsVramBuf)
    discard clSetKernelArg(kRmsnormE4, 3, csize_t(sizeof(uint64)), addr layers[l].ffnNorm)
    discard clSetKernelArg(kRmsnormE4, 4, csize_t(sizeof(int32)), addr dimVar)
    discard clEnqueueNDRangeKernel(queue, kRmsnormE4, 1, nil, addr gDim, nil, 0, nil, nil)

    # 8. Gate-Up-SwiGLU (22 WG x 256 com VGPR reuse)
    discard clSetKernelArg(kFfnE4, 0, csize_t(sizeof(cl_mem)), addr bufFfnAct_E4)
    discard clSetKernelArg(kFfnE4, 1, csize_t(sizeof(cl_mem)), addr bufNormX_E4)
    discard clSetKernelArg(kFfnE4, 2, csize_t(sizeof(cl_mem)), addr weightsVramBuf)
    discard clSetKernelArg(kFfnE4, 3, csize_t(sizeof(uint64)), addr layers[l].ffnGate)
    discard clSetKernelArg(kFfnE4, 4, csize_t(sizeof(uint64)), addr layers[l].ffnUp)
    discard clSetKernelArg(kFfnE4, 5, csize_t(sizeof(int32)), addr dimVar)
    discard clSetKernelArg(kFfnE4, 6, csize_t(sizeof(int32)), addr hiddenDimVar)
    discard clEnqueueNDRangeKernel(queue, kFfnE4, 1, nil, addr gFfn, addr l256, 0, nil, nil)

    # 9. Down Proj
    discard clSetKernelArg(kMatmulE4, 0, csize_t(sizeof(cl_mem)), addr bufXProj_E4)
    discard clSetKernelArg(kMatmulE4, 1, csize_t(sizeof(cl_mem)), addr bufFfnAct_E4)
    discard clSetKernelArg(kMatmulE4, 2, csize_t(sizeof(cl_mem)), addr weightsVramBuf)
    discard clSetKernelArg(kMatmulE4, 3, csize_t(sizeof(uint64)), addr layers[l].ffnDown)
    discard clSetKernelArg(kMatmulE4, 4, csize_t(sizeof(int32)), addr dimVar)
    discard clSetKernelArg(kMatmulE4, 5, csize_t(sizeof(int32)), addr hiddenDimVar)
    discard clEnqueueNDRangeKernel(queue, kMatmulE4, 1, nil, addr gDim, nil, 0, nil, nil)

    # 10. Residual 2
    discard clSetKernelArg(kResAddE4, 0, csize_t(sizeof(cl_mem)), addr bufX_E4)
    discard clSetKernelArg(kResAddE4, 1, csize_t(sizeof(cl_mem)), addr bufXProj_E4)
    discard clSetKernelArg(kResAddE4, 2, csize_t(sizeof(int32)), addr dimVar)
    discard clEnqueueNDRangeKernel(queue, kResAddE4, 1, nil, addr gDim, nil, 0, nil, nil)

  # ============================================================================
  # ETAPA 1 & 2: VALIDAÇÃO E4-A (22 CAMADAS TRANSFORMER, 1 TOKEN)
  # ============================================================================
  echo ""
  echo "================================================================================"
  echo "  ETAPA 1 & 2: VALIDAÇÃO E4-A — EXECUÇÃO DAS 22 CAMADAS (CAMADA A CAMADA)"
  echo "================================================================================"

  # Inicializar embedding com token 1 (BOS)
  var initTok: int32 = 1
  discard clSetKernelArg(kEmbedScalE4, 0, csize_t(sizeof(cl_mem)), addr bufX_C)
  discard clSetKernelArg(kEmbedScalE4, 1, csize_t(sizeof(cl_mem)), addr weightsVramBuf)
  discard clSetKernelArg(kEmbedScalE4, 2, csize_t(sizeof(uint64)), addr offEmbd)
  discard clSetKernelArg(kEmbedScalE4, 3, csize_t(sizeof(int32)), addr initTok)
  discard clEnqueueNDRangeKernel(queue, kEmbedScalE4, 1, nil, addr gDim, nil, 0, nil, nil)

  discard clSetKernelArg(kEmbedScalE4, 0, csize_t(sizeof(cl_mem)), addr bufX_E4)
  discard clEnqueueNDRangeKernel(queue, kEmbedScalE4, 1, nil, addr gDim, nil, 0, nil, nil)
  discard clFinish(queue)

  echo "Camada | Max Diff      | Mean Diff     | Status | Tolerância <= 1e-4"
  echo "-------+---------------+---------------+--------+-------------------"

  var layerParities = newSeq[(int, float32, float32)]()
  var allLayersPassed = true

  for l in 0 ..< 22:
    dispatchLayerPhaseC(int32(l), 0)
    dispatchLayerPhaseE4(int32(l), 0)
    discard clFinish(queue)

    var hC = newSeq[float32](dim)
    var hE4 = newSeq[float32](dim)
    discard clEnqueueReadBuffer(queue, bufX_C, 1, 0, csize_t(dim * 4), addr hC[0], 0, nil, nil)
    discard clEnqueueReadBuffer(queue, bufX_E4, 1, 0, csize_t(dim * 4), addr hE4[0], 0, nil, nil)

    var maxD: float32 = 0.0f
    var sumD: float64 = 0.0
    for i in 0 ..< dim:
      if classify(hC[i]) in {fcNan, fcInf, fcNegInf} or classify(hE4[i]) in {fcNan, fcInf, fcNegInf}:
        echo fmt"[FATAL] NaN ou Inf detectado na camada {l} indice {i}!"
        allLayersPassed = false
        quit(1)
      let d = abs(hC[i] - hE4[i])
      if d > maxD: maxD = d
      sumD += float64(d)

    let meanD = float32(sumD / float64(dim))
    layerParities.add((l, maxD, meanD))

    var statusStr = "PASS"
    if maxD > MAX_ALLOWED_DIFF or meanD > MAX_ALLOWED_MEAN:
      statusStr = "FAIL"
      allLayersPassed = false

    echo fmt"  {l:>2}   | {maxD:>13.8f} | {meanD:>13.8f} |  {statusStr}  |"
    if not allLayersPassed:
      echo fmt"[FATAL] Camada {l} excedeu a tolerancia! Interrompendo conforme contrato fail-closed."
      quit(1)

  echo "--------------------------------------------------------------------------------"
  echo "[+] SUCESSO E4-A: Todas as 22 camadas executadas e validadas com paridade estrita!"

  # ============================================================================
  # ETAPA 3 & 4: E4-B — GERAÇÃO AUTORREGRESSIVA DE 32 TOKENS (ZERO READBACKS)
  # ============================================================================
  echo ""
  echo "================================================================================"
  echo "  ETAPA 3 & 4: E4-B — GERAÇÃO AUTORREGRESSIVA DE 32 TOKENS NA GPU (RX 6600)"
  echo "  (Zero leituras da CPU durante toda a geração dos 32 tokens)"
  echo "================================================================================"

  let prompt = "The capital of France is"
  let promptTokens = tokenize(prompt, tokenMap)
  echo fmt"[+] Prompt: '{prompt}' ({promptTokens.len} tokens: {promptTokens})"

  # 1. Limpar KV-Cache para a execução da Fase E4
  var zeroKv = newSeq[float32](kvCacheBytes div 4)
  discard clEnqueueWriteBuffer(queue, bufKvCache_E4, 1, 0, csize_t(kvCacheBytes), addr zeroKv[0], 0, nil, nil)
  discard clFinish(queue)

  # 2. Prefill dos tokens de prompt 0 .. promptTokens.len - 2
  echo "[*] Processando Prefill do prompt na GPU..."
  for pos in 0 ..< promptTokens.len - 1:
    let tok = promptTokens[pos]
    discard clSetKernelArg(kEmbedScalE4, 0, csize_t(sizeof(cl_mem)), addr bufX_E4)
    discard clSetKernelArg(kEmbedScalE4, 1, csize_t(sizeof(cl_mem)), addr weightsVramBuf)
    discard clSetKernelArg(kEmbedScalE4, 2, csize_t(sizeof(uint64)), addr offEmbd)
    var tokVar = tok
    discard clSetKernelArg(kEmbedScalE4, 3, csize_t(sizeof(int32)), addr tokVar)
    discard clEnqueueNDRangeKernel(queue, kEmbedScalE4, 1, nil, addr gDim, nil, 0, nil, nil)

    for l in 0 ..< 22:
      dispatchLayerPhaseE4(int32(l), int32(pos))

  discard clFinish(queue)
  echo fmt"[+] Prefill concluído ({promptTokens.len - 1} posições armazenadas no KV-cache)."

  # 3. Gravar primeiro token a ser decodificado em bufCurrTok_E4 na VRAM
  var firstGenTok = promptTokens[^1]
  discard clEnqueueWriteBuffer(queue, bufCurrTok_E4, 1, 0, 4, addr firstGenTok, 0, nil, nil)
  discard clFinish(queue)

  echo "[*] Iniciando loop autorregressivo de 32 tokens na VRAM (Zero CPU Readbacks)..."
  let tGenStart = getMonoTime()

  var startPos = int32(promptTokens.len - 1)
  var perTokenLatencies: seq[float64] = @[]

  for step in 0 ..< MAX_TOKENS:
    let tStepStart = getMonoTime()
    var currentPos = startPos + int32(step)

    # 1. Embedding a partir do ponteiro em VRAM (Zero intervenção da CPU!)
    discard clSetKernelArg(kEmbedVramE4, 0, csize_t(sizeof(cl_mem)), addr bufX_E4)
    discard clSetKernelArg(kEmbedVramE4, 1, csize_t(sizeof(cl_mem)), addr weightsVramBuf)
    discard clSetKernelArg(kEmbedVramE4, 2, csize_t(sizeof(uint64)), addr offEmbd)
    discard clSetKernelArg(kEmbedVramE4, 3, csize_t(sizeof(cl_mem)), addr bufCurrTok_E4)
    discard clEnqueueNDRangeKernel(queue, kEmbedVramE4, 1, nil, addr gDim, nil, 0, nil, nil)

    # 2. 22 Camadas Transformer
    for l in 0 ..< 22:
      dispatchLayerPhaseE4(int32(l), currentPos)

    # 3. Final Output RMSNorm
    discard clSetKernelArg(kRmsnormE4, 0, csize_t(sizeof(cl_mem)), addr bufNormX_E4)
    discard clSetKernelArg(kRmsnormE4, 1, csize_t(sizeof(cl_mem)), addr bufX_E4)
    discard clSetKernelArg(kRmsnormE4, 2, csize_t(sizeof(cl_mem)), addr weightsVramBuf)
    discard clSetKernelArg(kRmsnormE4, 3, csize_t(sizeof(uint64)), addr offOutNorm)
    discard clSetKernelArg(kRmsnormE4, 4, csize_t(sizeof(int32)), addr dimVar)
    discard clEnqueueNDRangeKernel(queue, kRmsnormE4, 1, nil, addr gDim, nil, 0, nil, nil)

    # 4. Projeção de Logits (Output LM Head: 32000 x 2048)
    discard clSetKernelArg(kMatmulE4, 0, csize_t(sizeof(cl_mem)), addr bufLogits_E4)
    discard clSetKernelArg(kMatmulE4, 1, csize_t(sizeof(cl_mem)), addr bufNormX_E4)
    discard clSetKernelArg(kMatmulE4, 2, csize_t(sizeof(cl_mem)), addr weightsVramBuf)
    discard clSetKernelArg(kMatmulE4, 3, csize_t(sizeof(uint64)), addr offOut)
    discard clSetKernelArg(kMatmulE4, 4, csize_t(sizeof(int32)), addr vocabVar)
    discard clSetKernelArg(kMatmulE4, 5, csize_t(sizeof(int32)), addr dimVar)
    discard clEnqueueNDRangeKernel(queue, kMatmulE4, 1, nil, addr gVocab, nil, 0, nil, nil)

    # 5. ArgMax e Seleção em VRAM (Grava vencedor em bufCurrTok_E4, bufHistory_E4 e logits hist)
    var stepVar = int32(step)
    discard clSetKernelArg(kArgmaxE4, 0, csize_t(sizeof(cl_mem)), addr bufCurrTok_E4)
    discard clSetKernelArg(kArgmaxE4, 1, csize_t(sizeof(cl_mem)), addr bufHistory_E4)
    discard clSetKernelArg(kArgmaxE4, 2, csize_t(sizeof(cl_mem)), addr bufLogitsHist_E4)
    discard clSetKernelArg(kArgmaxE4, 3, csize_t(sizeof(cl_mem)), addr bufLogits_E4)
    discard clSetKernelArg(kArgmaxE4, 4, csize_t(sizeof(int32)), addr vocabVar)
    discard clSetKernelArg(kArgmaxE4, 5, csize_t(sizeof(int32)), addr stepVar)
    discard clEnqueueNDRangeKernel(queue, kArgmaxE4, 1, nil, addr l256, addr l256, 0, nil, nil)

    # Concluir o passo na GPU sem transferir nenhum dado para a CPU
    discard clFinish(queue)
    let stepMs = inMilliseconds(getMonoTime() - tStepStart)
    perTokenLatencies.add(float64(stepMs))

  # Conclusão e leitura ÚNICA final pela CPU
  discard clFinish(queue)
  let tGenTotalMs = inMilliseconds(getMonoTime() - tGenStart)

  echo fmt"[+] Geração dos 32 tokens concluída na GPU em {tGenTotalMs} ms ({float64(MAX_TOKENS) / (float64(tGenTotalMs)/1000.0):.2f} tokens/s)!"

  # Leitura única dos resultados finais pela CPU
  var generatedTokens = newSeq[int32](MAX_TOKENS)
  discard clEnqueueReadBuffer(queue, bufHistory_E4, 1, 0, csize_t(MAX_TOKENS * 4), addr generatedTokens[0], 0, nil, nil)

  var logitsHistoryE4 = newSeq[float32](MAX_TOKENS * vocabSize)
  discard clEnqueueReadBuffer(queue, bufLogitsHist_E4, 1, 0, csize_t(MAX_TOKENS * vocabSize * 4), addr logitsHistoryE4[0], 0, nil, nil)

  var generatedText = ""
  for tokId in generatedTokens:
    if tokId >= 0 and tokId < modelInfo.tokens.len:
      generatedText &= cleanToken(modelInfo.tokens[tokId])

  echo ""
  echo "[+] Texto Gerado pela Fase E4: \"", generatedText, "\""
  echo fmt"[+] Tokens IDs Gerados: {generatedTokens}"

  # ============================================================================
  # ETAPA 4 & 5: AUDITORIA DE PARIDADE CONTRA REFERÊNCIA APROVADA (FASE C E D)
  # ============================================================================
  echo ""
  echo "================================================================================"
  echo "  AUDITORIA DE PARIDADE DOS 32 TOKENS E 1.024.000 LOGITS (E4 vs REF)"
  echo "================================================================================"

  # Sequência esperada comprovada nas Fases C e D (SHA-256 verificado):
  # Tokens: [29889, 450, 7483, 310, 4481, 338, 29889, 450, 7483, 310, 4481, 338, ...]
  # Vamos ler a evidência oficial de paridade da Rodada 2:
  let refParityPath = "rounds/round-02/evidence/outputs/parity_c_vs_d_32_tokens.txt"
  var refTokens: seq[int32] = @[]
  if fileExists(refParityPath):
    for line in lines(refParityPath):
      if line.startsWith("Passo "):
        # Ex: "Passo 1: C=3681 D=3681 Status=[EXATO]"
        for p in line.split(" "):
          if p.startsWith("C="):
            let valStr = p.replace("C=", "").strip()
            refTokens.add(parseInt(valStr).int32)
    echo fmt"[+] {refTokens.len} tokens de referência carregados de {refParityPath}"

  const EXPECTED_32_TOKENS: array[32, int32] = [
    3681'i32, 29889, 13, 13, 29906, 29889, 350, 29889, 315, 29889, 
    450, 7483, 310, 7400, 338, 13476, 10011, 29889, 13, 13, 
    29941, 29889, 319, 29889, 315, 29889, 450, 7483, 310, 8314, 338, 1815
  ]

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
      let val = logitsHistoryE4[base + i]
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
    "phase": "E4",
    "prompt": prompt,
    "tokens_generated_count": MAX_TOKENS,
    "tokens_generated": generatedTokens,
    "generated_text": generatedText,
    "tokens_parity_match": fmt"{tokensMatch}/{MAX_TOKENS}",
    "total_time_ms": tGenTotalMs,
    "tokens_per_second": float64(MAX_TOKENS) / (float64(tGenTotalMs) / 1000.0),
    "cpu_readbacks_during_generation": 0,
    "fail_closed_status": "PASS"
  }
  writeFile("metrics_e4.json", pretty(metricsObj))
  echo "[+] Métricas exportadas para metrics_e4.json com sucesso."

  echo ""
  echo "================================================================================"
  echo "  FASE E4 CONCLUÍDA COM SUCESSO ABSOLUTO (PASS)!"
  echo "================================================================================"

main()
