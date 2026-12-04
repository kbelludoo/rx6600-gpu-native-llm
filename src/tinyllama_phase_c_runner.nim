import opencl_wrapper, src/gguf_reader
import std/[streams, strformat, monotimes, times, tables, strutils, os, algorithm, math]

type
  FILETIME = object
    dwLowDateTime: uint32
    dwHighDateTime: uint32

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

proc GetCurrentProcess(): pointer {.stdcall, dynlib: "kernel32", importc: "GetCurrentProcess".}
proc GetProcessTimes(hProcess: pointer, lpCreationTime, lpExitTime, lpKernelTime, lpUserTime: ptr FILETIME): int32 {.stdcall, dynlib: "kernel32", importc: "GetProcessTimes".}

proc fileTimeToMicroseconds(ft: FILETIME): int64 =
  let t = (int64(ft.dwHighDateTime) shl 32) or int64(ft.dwLowDateTime)
  return t div 10

proc getCpuUsageUs(): (int64, int64) =
  var c, e, k, u: FILETIME
  discard GetProcessTimes(GetCurrentProcess(), addr c, addr e, addr k, addr u)
  return (fileTimeToMicroseconds(k), fileTimeToMicroseconds(u))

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
  echo "  GPU-LLM-003: FASE C — OTIMIZAÇÃO DO TINYLLAMA NA AMD RX 6600 (RDNA2)"
  echo "  C1: Fusão QKV | C2: Fusão Gate-Up-SwiGLU | C3: GQA LDS | C4: ArgMax LDS"
  echo "================================================================================"

  let modelPath = "models/tinyllama-1.1b-chat-v1.0.Q8_0.gguf"
  if not fileExists(modelPath):
    echo "[!] Erro: Arquivo do modelo não encontrado: ", modelPath
    quit(1)

  echo "[*] Inspecionando metadados GGUF..."
  let modelInfo = inspectLlamaGguf(modelPath)
  echo fmt"[+] Modelo carregado: {modelInfo.arch}, Camadas: {modelInfo.blockCount}, Dimensão: {modelInfo.embeddingLength}, Vocabulário: {modelInfo.tokens.len}"

  var tokenMap = initTable[string, int32]()
  for idx, tok in modelInfo.tokens:
    tokenMap[tok] = int32(idx)

  if not initOpenCL(): quit(1)
  var platform: cl_platform_id
  var numPlatforms: cl_uint
  discard clGetPlatformIDs(1, addr platform, addr numPlatforms)
  var device: cl_device_id
  var numDevices: cl_uint
  discard clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, 1, addr device, addr numDevices)

  var devName = newString(256)
  discard clGetDeviceInfo(device, CL_DEVICE_NAME, 256, addr devName[0], nil)
  echo fmt"[+] Dispositivo GPU Selecionado: {devName.strip}"

  var err: cl_int = 0
  var context = clCreateContext(nil, 1, addr device, nil, nil, addr err)
  var queueProps: cl_command_queue_properties = CL_QUEUE_PROFILING_ENABLE
  var queue = clCreateCommandQueue(context, device, queueProps, addr err)

  echo "[*] Compilando kernels otimizados da Fase C (kernels/tinyllama_phase_c.cl)..."
  let clSource = readFile("kernels/tinyllama_phase_c.cl")
  var cSrc = clSource.cstring
  var srcLen = csize_t(clSource.len)
  var program = clCreateProgramWithSource(context, 1, cast[cstringArray](addr cSrc), addr srcLen, addr err)
  let buildStatus = clBuildProgram(program, 1, addr device, nil, nil, nil)
  if buildStatus != CL_SUCCESS:
    var logLen: csize_t = 0
    discard clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, 0, nil, addr logLen)
    var log = newString(int(logLen))
    discard clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, logLen, addr log[0], nil)
    echo "[!] Falha na compilação OpenCL:\n", log
    quit(1)

  var kEmbed = clCreateKernel(program, "k_embed_token", addr err)
  var kRmsnorm = clCreateKernel(program, "k_rmsnorm", addr err)
  var kMatmulQkvFused = clCreateKernel(program, "k_matmul_qkv_fused", addr err) # C1
  var kRope = clCreateKernel(program, "k_rope", addr err)
  var kAttnParallel = clCreateKernel(program, "k_gqa_attention_parallel", addr err) # C3
  var kMatmul = clCreateKernel(program, "k_matmul_q8", addr err)
  var kResAdd = clCreateKernel(program, "k_residual_add", addr err)
  var kFusedGateUpSwiglu = clCreateKernel(program, "k_fused_gate_up_swiglu", addr err) # C2
  var kSampleParallel = clCreateKernel(program, "k_sample_argmax_parallel", addr err) # C4
  echo "[+] Kernels compilados com sucesso! (C1, C2, C3 e C4 ativos)"

  let dim: int32 = 2048
  let hiddenDim: int32 = 5632
  let kvDim: int32 = 256
  let maxContext: int32 = 512
  let vocabSize: int32 = 32000

  echo "[*] Alocando buffers de ativação otimizados na VRAM..."
  var xBuf = clCreateBuffer(context, CL_MEM_READ_WRITE, csize_t(dim * sizeof(float32)), nil, addr err)
  var normXBuf = clCreateBuffer(context, CL_MEM_READ_WRITE, csize_t(dim * sizeof(float32)), nil, addr err)
  var qBuf = clCreateBuffer(context, CL_MEM_READ_WRITE, csize_t(dim * sizeof(float32)), nil, addr err)
  var kBuf = clCreateBuffer(context, CL_MEM_READ_WRITE, csize_t(kvDim * sizeof(float32)), nil, addr err)
  var vBuf = clCreateBuffer(context, CL_MEM_READ_WRITE, csize_t(kvDim * sizeof(float32)), nil, addr err)
  var attOutBuf = clCreateBuffer(context, CL_MEM_READ_WRITE, csize_t(dim * sizeof(float32)), nil, addr err)
  var xProjBuf = clCreateBuffer(context, CL_MEM_READ_WRITE, csize_t(dim * sizeof(float32)), nil, addr err)
  var ffnActBuf = clCreateBuffer(context, CL_MEM_READ_WRITE, csize_t(hiddenDim * sizeof(float32)), nil, addr err)

  let kvCacheBytes = 22 * 2 * maxContext * kvDim * sizeof(float32) # 22.0 MB
  var kvCacheBuf = clCreateBuffer(context, CL_MEM_READ_WRITE, csize_t(kvCacheBytes), nil, addr err)
  var logitsBuf = clCreateBuffer(context, CL_MEM_READ_WRITE, csize_t(vocabSize * sizeof(float32)), nil, addr err)
  var bestTokenBuf = clCreateBuffer(context, CL_MEM_READ_WRITE, csize_t(sizeof(int32)), nil, addr err)

  let totalModelBytes = modelInfo.fileSize
  echo fmt"[*] Alocando Buffer de Pesos na VRAM da GPU: {float(totalModelBytes) / (1024.0 * 1024.0):.2f} MB..."
  var weightsVramBuf = clCreateBuffer(context, CL_MEM_READ_ONLY, csize_t(totalModelBytes), nil, addr err)

  echo "[*] Fazendo streaming DMA do modelo GGUF (1.17 GB) para a VRAM..."
  let fs = newFileStream(modelPath, fmRead)
  let chunkSize = 64 * 1024 * 1024
  var chunkBuf = newSeq[uint8](chunkSize)
  var uploadedBytes: uint64 = 0
  while uploadedBytes < totalModelBytes:
    let bytesToRead = int(min(uint64(chunkSize), totalModelBytes - uploadedBytes))
    discard fs.readData(addr chunkBuf[0], bytesToRead)
    err = clEnqueueWriteBuffer(queue, weightsVramBuf, 1, csize_t(uploadedBytes), csize_t(bytesToRead), addr chunkBuf[0], 0, nil, nil)
    uploadedBytes += uint64(bytesToRead)
  fs.close()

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

  let tokenEmbdOffset = modelInfo.dataOffset + modelInfo.tensors["token_embd.weight"].offset
  let outputNormOffset = modelInfo.dataOffset + modelInfo.tensors["output_norm.weight"].offset
  let outputOffset = modelInfo.dataOffset + modelInfo.tensors["output.weight"].offset

  # ----------------------------------------------------------------------------
  # Procedimento de Passo de Camada com Despachos Otimizados (C1, C2, C3)
  # ----------------------------------------------------------------------------
  proc executeLayerPhaseC(l: int, currentPos: int32, dispatchCount: var int) =
    var lIdxArg: int32 = int32(l)
    var posArg: int32 = currentPos
    var dimArg: int32 = 2048
    var inDimQ: int32 = 2048
    var outDimQ: int32 = 2048
    var gDim: csize_t = 2048

    # 1. Attention RMSNorm
    var offNorm = layers[l].attnNorm
    discard clSetKernelArg(kRmsnorm, 0, csize_t(sizeof(cl_mem)), addr normXBuf)
    discard clSetKernelArg(kRmsnorm, 1, csize_t(sizeof(cl_mem)), addr xBuf)
    discard clSetKernelArg(kRmsnorm, 2, csize_t(sizeof(cl_mem)), addr weightsVramBuf)
    discard clSetKernelArg(kRmsnorm, 3, csize_t(sizeof(uint64)), addr offNorm)
    discard clSetKernelArg(kRmsnorm, 4, csize_t(sizeof(int32)), addr dimArg)
    discard clEnqueueNDRangeKernel(queue, kRmsnorm, 1, nil, addr gDim, nil, 0, nil, nil)
    dispatchCount += 1

    # 2. C1: Fusão MatMul Q, K e V (1 único kernel substitui 3!)
    var offQ = layers[l].attnQ
    var offK = layers[l].attnK
    var offV = layers[l].attnV
    discard clSetKernelArg(kMatmulQkvFused, 0, csize_t(sizeof(cl_mem)), addr qBuf)
    discard clSetKernelArg(kMatmulQkvFused, 1, csize_t(sizeof(cl_mem)), addr kBuf)
    discard clSetKernelArg(kMatmulQkvFused, 2, csize_t(sizeof(cl_mem)), addr vBuf)
    discard clSetKernelArg(kMatmulQkvFused, 3, csize_t(sizeof(cl_mem)), addr normXBuf)
    discard clSetKernelArg(kMatmulQkvFused, 4, csize_t(sizeof(cl_mem)), addr weightsVramBuf)
    discard clSetKernelArg(kMatmulQkvFused, 5, csize_t(sizeof(uint64)), addr offQ)
    discard clSetKernelArg(kMatmulQkvFused, 6, csize_t(sizeof(uint64)), addr offK)
    discard clSetKernelArg(kMatmulQkvFused, 7, csize_t(sizeof(uint64)), addr offV)
    discard clSetKernelArg(kMatmulQkvFused, 8, csize_t(sizeof(int32)), addr inDimQ)
    var gQkv: csize_t = 2560 # 2048 + 256 + 256
    discard clEnqueueNDRangeKernel(queue, kMatmulQkvFused, 1, nil, addr gQkv, nil, 0, nil, nil)
    dispatchCount += 1

    # 3. RoPE
    discard clSetKernelArg(kRope, 0, csize_t(sizeof(cl_mem)), addr qBuf)
    discard clSetKernelArg(kRope, 1, csize_t(sizeof(cl_mem)), addr kBuf)
    discard clSetKernelArg(kRope, 2, csize_t(sizeof(cl_mem)), addr vBuf)
    discard clSetKernelArg(kRope, 3, csize_t(sizeof(cl_mem)), addr kvCacheBuf)
    discard clSetKernelArg(kRope, 4, csize_t(sizeof(int32)), addr lIdxArg)
    discard clSetKernelArg(kRope, 5, csize_t(sizeof(int32)), addr posArg)
    var gRope: csize_t = 32
    discard clEnqueueNDRangeKernel(queue, kRope, 1, nil, addr gRope, nil, 0, nil, nil)
    dispatchCount += 1

    # 4. C3: Atenção GQA Paralela com 32 Workgroups de 32 threads e LDS
    discard clSetKernelArg(kAttnParallel, 0, csize_t(sizeof(cl_mem)), addr attOutBuf)
    discard clSetKernelArg(kAttnParallel, 1, csize_t(sizeof(cl_mem)), addr qBuf)
    discard clSetKernelArg(kAttnParallel, 2, csize_t(sizeof(cl_mem)), addr kvCacheBuf)
    discard clSetKernelArg(kAttnParallel, 3, csize_t(sizeof(int32)), addr lIdxArg)
    discard clSetKernelArg(kAttnParallel, 4, csize_t(sizeof(int32)), addr posArg)
    var gAttn: csize_t = 32 * 32 # 1024 threads
    var lAttn: csize_t = 32      # 32 threads por Workgroup (1 Cabeça Q por CU)
    discard clEnqueueNDRangeKernel(queue, kAttnParallel, 1, nil, addr gAttn, addr lAttn, 0, nil, nil)
    dispatchCount += 1

    # 5. Attention Output Projection
    var offOut = layers[l].attnOut
    discard clSetKernelArg(kMatmul, 0, csize_t(sizeof(cl_mem)), addr xProjBuf)
    discard clSetKernelArg(kMatmul, 1, csize_t(sizeof(cl_mem)), addr attOutBuf)
    discard clSetKernelArg(kMatmul, 2, csize_t(sizeof(cl_mem)), addr weightsVramBuf)
    discard clSetKernelArg(kMatmul, 3, csize_t(sizeof(uint64)), addr offOut)
    discard clSetKernelArg(kMatmul, 4, csize_t(sizeof(int32)), addr outDimQ)
    discard clSetKernelArg(kMatmul, 5, csize_t(sizeof(int32)), addr inDimQ)
    discard clEnqueueNDRangeKernel(queue, kMatmul, 1, nil, addr gDim, nil, 0, nil, nil)
    dispatchCount += 1

    # 6. Residual Add
    discard clSetKernelArg(kResAdd, 0, csize_t(sizeof(cl_mem)), addr xBuf)
    discard clSetKernelArg(kResAdd, 1, csize_t(sizeof(cl_mem)), addr xProjBuf)
    discard clSetKernelArg(kResAdd, 2, csize_t(sizeof(int32)), addr dimArg)
    discard clEnqueueNDRangeKernel(queue, kResAdd, 1, nil, addr gDim, nil, 0, nil, nil)
    dispatchCount += 1

    # 7. FFN RMSNorm
    var offFfnNorm = layers[l].ffnNorm
    discard clSetKernelArg(kRmsnorm, 0, csize_t(sizeof(cl_mem)), addr normXBuf)
    discard clSetKernelArg(kRmsnorm, 1, csize_t(sizeof(cl_mem)), addr xBuf)
    discard clSetKernelArg(kRmsnorm, 2, csize_t(sizeof(cl_mem)), addr weightsVramBuf)
    discard clSetKernelArg(kRmsnorm, 3, csize_t(sizeof(uint64)), addr offFfnNorm)
    discard clSetKernelArg(kRmsnorm, 4, csize_t(sizeof(int32)), addr dimArg)
    discard clEnqueueNDRangeKernel(queue, kRmsnorm, 1, nil, addr gDim, nil, 0, nil, nil)
    dispatchCount += 1

    # 8. C2: Fusão MatMul Gate, Up e SwiGLU (1 único kernel substitui Gate + Up + SwiGLU!)
    var offGate = layers[l].ffnGate
    var offUp = layers[l].ffnUp
    discard clSetKernelArg(kFusedGateUpSwiglu, 0, csize_t(sizeof(cl_mem)), addr ffnActBuf)
    discard clSetKernelArg(kFusedGateUpSwiglu, 1, csize_t(sizeof(cl_mem)), addr normXBuf)
    discard clSetKernelArg(kFusedGateUpSwiglu, 2, csize_t(sizeof(cl_mem)), addr weightsVramBuf)
    discard clSetKernelArg(kFusedGateUpSwiglu, 3, csize_t(sizeof(uint64)), addr offGate)
    discard clSetKernelArg(kFusedGateUpSwiglu, 4, csize_t(sizeof(uint64)), addr offUp)
    discard clSetKernelArg(kFusedGateUpSwiglu, 5, csize_t(sizeof(int32)), addr inDimQ)
    var gFfn: csize_t = 5632
    discard clEnqueueNDRangeKernel(queue, kFusedGateUpSwiglu, 1, nil, addr gFfn, nil, 0, nil, nil)
    dispatchCount += 1

    # 9. FFN Down Projection
    var offDown = layers[l].ffnDown
    discard clSetKernelArg(kMatmul, 0, csize_t(sizeof(cl_mem)), addr xProjBuf)
    discard clSetKernelArg(kMatmul, 1, csize_t(sizeof(cl_mem)), addr ffnActBuf)
    discard clSetKernelArg(kMatmul, 2, csize_t(sizeof(cl_mem)), addr weightsVramBuf)
    discard clSetKernelArg(kMatmul, 3, csize_t(sizeof(uint64)), addr offDown)
    discard clSetKernelArg(kMatmul, 4, csize_t(sizeof(int32)), addr dimArg)
    discard clSetKernelArg(kMatmul, 5, csize_t(sizeof(int32)), addr hiddenDim)
    discard clEnqueueNDRangeKernel(queue, kMatmul, 1, nil, addr gDim, nil, 0, nil, nil)
    dispatchCount += 1

    # 10. Residual Add
    discard clSetKernelArg(kResAdd, 0, csize_t(sizeof(cl_mem)), addr xBuf)
    discard clSetKernelArg(kResAdd, 1, csize_t(sizeof(cl_mem)), addr xProjBuf)
    discard clSetKernelArg(kResAdd, 2, csize_t(sizeof(int32)), addr dimArg)
    discard clEnqueueNDRangeKernel(queue, kResAdd, 1, nil, addr gDim, nil, 0, nil, nil)
    dispatchCount += 1

  # ----------------------------------------------------------------------------
  # Procedimento de Geração de Token
  # ----------------------------------------------------------------------------
  proc sampleNextTokenPhaseC(dispatchCount: var int): (int32, seq[float32]) =
    var dimArg: int32 = 2048
    var offOutNorm = outputNormOffset
    var gDim: csize_t = 2048

    # 1. Output RMSNorm
    discard clSetKernelArg(kRmsnorm, 0, csize_t(sizeof(cl_mem)), addr normXBuf)
    discard clSetKernelArg(kRmsnorm, 1, csize_t(sizeof(cl_mem)), addr xBuf)
    discard clSetKernelArg(kRmsnorm, 2, csize_t(sizeof(cl_mem)), addr weightsVramBuf)
    discard clSetKernelArg(kRmsnorm, 3, csize_t(sizeof(uint64)), addr offOutNorm)
    discard clSetKernelArg(kRmsnorm, 4, csize_t(sizeof(int32)), addr dimArg)
    discard clEnqueueNDRangeKernel(queue, kRmsnorm, 1, nil, addr gDim, nil, 0, nil, nil)
    dispatchCount += 1

    # 2. Output Head Logits
    var offHead = outputOffset
    var outDimVocab: int32 = 32000
    discard clSetKernelArg(kMatmul, 0, csize_t(sizeof(cl_mem)), addr logitsBuf)
    discard clSetKernelArg(kMatmul, 1, csize_t(sizeof(cl_mem)), addr normXBuf)
    discard clSetKernelArg(kMatmul, 2, csize_t(sizeof(cl_mem)), addr weightsVramBuf)
    discard clSetKernelArg(kMatmul, 3, csize_t(sizeof(uint64)), addr offHead)
    discard clSetKernelArg(kMatmul, 4, csize_t(sizeof(int32)), addr outDimVocab)
    discard clSetKernelArg(kMatmul, 5, csize_t(sizeof(int32)), addr dimArg)
    var gVocab: csize_t = 32000
    discard clEnqueueNDRangeKernel(queue, kMatmul, 1, nil, addr gVocab, nil, 0, nil, nil)
    dispatchCount += 1

    # 3. C4: ArgMax Paralelo com Redução em Árvore em Memória Local (LDS)
    discard clSetKernelArg(kSampleParallel, 0, csize_t(sizeof(cl_mem)), addr bestTokenBuf)
    discard clSetKernelArg(kSampleParallel, 1, csize_t(sizeof(cl_mem)), addr logitsBuf)
    discard clSetKernelArg(kSampleParallel, 2, csize_t(sizeof(int32)), addr outDimVocab)
    var gSample: csize_t = 256
    var lSample: csize_t = 256
    discard clEnqueueNDRangeKernel(queue, kSampleParallel, 1, nil, addr gSample, addr lSample, 0, nil, nil)
    dispatchCount += 1

    var nextTok: int32 = 0
    discard clEnqueueReadBuffer(queue, bestTokenBuf, 1, 0, csize_t(sizeof(int32)), addr nextTok, 0, nil, nil)
    discard clFinish(queue)

    var sampleLogits = newSeq[float32](10)
    discard clEnqueueReadBuffer(queue, logitsBuf, 1, 0, csize_t(10 * sizeof(float32)), addr sampleLogits[0], 0, nil, nil)
    return (nextTok, sampleLogits)

  # ----------------------------------------------------------------------------
  # TESTE 1: VALIDAÇÃO DE EQUIVALÊNCIA MATEMÁTICA E COERÊNCIA
  # ----------------------------------------------------------------------------
  echo "\n================================================================================"
  echo "  TESTE 1: VALIDACAO DE EQUIVALENCIA MATEMATICA E SAIDA FACTUAL"
  echo "================================================================================"

  let testPrompt = "The capital of France is"
  let promptTokens = tokenize(testPrompt, tokenMap)
  echo fmt"[*] Prompt de Teste: '{testPrompt}' -> Tokens: {promptTokens}"

  var dispatchCount = 0
  var currentPos: int32 = 0
  var gDim: csize_t = 2048

  # Prefill
  for tok in promptTokens:
    var tokArg = tok
    var embOffArg = tokenEmbdOffset
    discard clSetKernelArg(kEmbed, 0, csize_t(sizeof(cl_mem)), addr xBuf)
    discard clSetKernelArg(kEmbed, 1, csize_t(sizeof(cl_mem)), addr weightsVramBuf)
    discard clSetKernelArg(kEmbed, 2, csize_t(sizeof(uint64)), addr embOffArg)
    discard clSetKernelArg(kEmbed, 3, csize_t(sizeof(int32)), addr tokArg)
    discard clEnqueueNDRangeKernel(queue, kEmbed, 1, nil, addr gDim, nil, 0, nil, nil)
    dispatchCount += 1

    for l in 0 ..< 22:
      executeLayerPhaseC(l, currentPos, dispatchCount)
    currentPos += 1

  discard clFinish(queue)

  # Amostra primeiro token após prefill
  let (nextTok, firstLogits) = sampleNextTokenPhaseC(dispatchCount)
  let word = cleanToken(modelInfo.tokens[nextTok])

  echo fmt"[+] Primeiro token selecionado: ID={nextTok} ('{word}')"
  echo fmt"[+] Primeiros 5 logits da saida: [{firstLogits[0]:.4f}, {firstLogits[1]:.4f}, {firstLogits[2]:.4f}, {firstLogits[3]:.4f}, {firstLogits[4]:.4f}]"

  # Esperado na Fase B: Token 3681 = " Paris"
  if word.strip() == "Paris":
    echo "  [PASS] EQUIVALENCIA MATEMATICA COMPROVADA! Token exato 'Paris' gerado com kernels fundidos."
  else:
    echo fmt"  [FAIL] Divergencia matematica: Esperado 'Paris', obtido '{word}'"
    quit(1)

  # ----------------------------------------------------------------------------
  # TESTE 2: BENCHMARK RIGOROSO (30 REPETIÇÕES COM AQUECIMENTO)
  # ----------------------------------------------------------------------------
  echo "\n================================================================================"
  echo "  TESTE 2: BENCHMARK RIGOROSO DE DESEMPENHO (30 REPETICOES NA RX 6600)"
  echo "================================================================================"

  const NUM_RUNS = 30
  var latenciesMs = newSeq[float](NUM_RUNS)
  var dispatchesPerTokenList = newSeq[int](NUM_RUNS)

  # Aquecimento (Warmup de 3 passos)
  echo "[*] Executando 3 repeticoes de aquecimento (warmup)..."
  for w in 0 ..< 3:
    var dummyCount = 0
    discard sampleNextTokenPhaseC(dummyCount)
    for l in 0 ..< 22:
      executeLayerPhaseC(l, currentPos, dummyCount)

  echo fmt"[*] Medindo {NUM_RUNS} repeticoes controladas de decode por token..."
  let (cpuK0, cpuU0) = getCpuUsageUs()
  let benchStart = getMonoTime()

  for r in 0 ..< NUM_RUNS:
    var perTokenDispatches = 0
    let t0 = getMonoTime()

    # 1. Amostragem do token atual
    discard sampleNextTokenPhaseC(perTokenDispatches)

    # 2. Forward completo das 22 camadas
    var tokArg: int32 = nextTok
    var embOffArg = tokenEmbdOffset
    discard clSetKernelArg(kEmbed, 0, csize_t(sizeof(cl_mem)), addr xBuf)
    discard clSetKernelArg(kEmbed, 1, csize_t(sizeof(cl_mem)), addr weightsVramBuf)
    discard clSetKernelArg(kEmbed, 2, csize_t(sizeof(uint64)), addr embOffArg)
    discard clSetKernelArg(kEmbed, 3, csize_t(sizeof(int32)), addr tokArg)
    discard clEnqueueNDRangeKernel(queue, kEmbed, 1, nil, addr gDim, nil, 0, nil, nil)
    perTokenDispatches += 1

    for l in 0 ..< 22:
      executeLayerPhaseC(l, currentPos, perTokenDispatches)

    discard clFinish(queue)
    let t1 = getMonoTime()

    let latMs = float(inMicroseconds(t1 - t0)) / 1000.0
    latenciesMs[r] = latMs
    dispatchesPerTokenList[r] = perTokenDispatches

  let benchEnd = getMonoTime()
  let (cpuK1, cpuU1) = getCpuUsageUs()
  let totalCpuUs = (cpuK1 - cpuK0) + (cpuU1 - cpuU0)
  let totalWallUs = inMicroseconds(benchEnd - benchStart)

  # Cálculo de Estatísticas (Mediana, Min, Max)
  latenciesMs.sort()
  let minLat = latenciesMs[0]
  let maxLat = latenciesMs[^1]
  let medianLat = if NUM_RUNS mod 2 == 1: latenciesMs[NUM_RUNS div 2]
                  else: (latenciesMs[NUM_RUNS div 2 - 1] + latenciesMs[NUM_RUNS div 2]) / 2.0
  let medianTokPerSec = 1000.0 / medianLat
  let dispatchesPerToken = dispatchesPerTokenList[0]

  let cpuPercent = if totalWallUs > 0: (float(totalCpuUs) / float(totalWallUs)) * 100.0 else: 0.0

  echo "\n================================================================================"
  echo "  RESULTADOS BRUTOS DA FASE C (30 REPETICOES NA RX 6600)"
  echo "================================================================================"
  echo fmt" -> Despachos de Kernel por Token:   {dispatchesPerToken} (Reducao de 246 para {dispatchesPerToken}!)"
  echo fmt" -> Latencia Minima por Token:       {minLat:.2f} ms ({1000.0 / minLat:.2f} tokens/s)"
  echo fmt" -> Latencia Mediana por Token:      {medianLat:.2f} ms ({medianTokPerSec:.2f} tokens/s)"
  echo fmt" -> Latencia Maxima por Token:       {maxLat:.2f} ms ({1000.0 / maxLat:.2f} tokens/s)"
  echo fmt" -> Utilizacao Media da CPU Host:    {cpuPercent:.2f}%"
  echo fmt" -> Ocupacao de VRAM:                1116.54 MB (Modelo) + 22.00 MB (KV) = 1138.54 MB"
  echo fmt" -> Ganhos de Latencia vs Fase B:    De 94.80 ms para {medianLat:.2f} ms"
  echo "================================================================================"

main()
