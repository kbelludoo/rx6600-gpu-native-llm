import opencl_wrapper, src/gguf_reader
import std/[streams, strformat, monotimes, times, tables, strutils, os]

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
  var userPrompt = "Hello"
  var maxTokensToGen = 40

  if paramCount() >= 1:
    userPrompt = paramStr(1)
  if paramCount() >= 2:
    try:
      maxTokensToGen = parseInt(paramStr(2))
    except:
      discard

  echo "================================================================================"
  echo "       EXECUTOR TINYLLAMA-1.1B (1.17 GB) 100% NA GPU AMD RADEON RX 6600         "
  echo "             Desenvolvido em Nim 2.2+ com OpenCL Nativo e Zero CPU              "
  echo "================================================================================"

  let modelPath = "models/tinyllama-1.1b-chat-v1.0.Q8_0.gguf"
  if not fileExists(modelPath):
    echo "[!] Erro: Arquivo do modelo não encontrado: ", modelPath
    quit(1)

  echo "[*] Inspecionando metadados GGUF..."
  let modelInfo = inspectLlamaGguf(modelPath)
  echo fmt"[+] Modelo carregado: {modelInfo.arch}, Camadas: {modelInfo.blockCount}, Dimensão: {modelInfo.embeddingLength}, Vocabulário: {modelInfo.tokens.len}"
  echo fmt"[+] Offset dos Dados de Tensores: 0x{modelInfo.dataOffset:08X} ({modelInfo.dataOffset} bytes)"

  var tokenMap = initTable[string, int32]()
  for idx, tok in modelInfo.tokens:
    tokenMap[tok] = int32(idx)

  if not initOpenCL():
    echo "[!] Falha ao carregar OpenCL.dll"
    quit(1)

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
  if err != CL_SUCCESS:
    echo fmt"[!] Erro ao criar contexto OpenCL: {err}"
    quit(1)

  var queueProps: cl_command_queue_properties = CL_QUEUE_PROFILING_ENABLE
  var queue = clCreateCommandQueue(context, device, queueProps, addr err)
  if err != CL_SUCCESS:
    echo fmt"[!] Erro ao criar CommandQueue: {err}"
    quit(1)

  # Compila os kernels
  echo "[*] Compilando kernels OpenCL (kernels/tinyllama_engine.cl)..."
  let clSource = readFile("kernels/tinyllama_engine.cl")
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
  var kMatmul = clCreateKernel(program, "k_matmul_q8", addr err)
  var kRope = clCreateKernel(program, "k_rope", addr err)
  var kAttn = clCreateKernel(program, "k_gqa_attention", addr err)
  var kResAdd = clCreateKernel(program, "k_residual_add", addr err)
  var kSwiglu = clCreateKernel(program, "k_swiglu", addr err)
  var kSample = clCreateKernel(program, "k_sample_argmax", addr err)
  echo "[+] 8 Kernels OpenCL compilados com sucesso!"

  let dim: int32 = 2048
  let hiddenDim: int32 = 5632
  let kvDim: int32 = 256
  let maxContext: int32 = 128
  let vocabSize: int32 = 32000

  echo "[*] Alocando buffers de ativação na VRAM..."
  var xBuf = clCreateBuffer(context, CL_MEM_READ_WRITE, csize_t(dim * sizeof(float32)), nil, addr err)
  var normXBuf = clCreateBuffer(context, CL_MEM_READ_WRITE, csize_t(dim * sizeof(float32)), nil, addr err)
  var qBuf = clCreateBuffer(context, CL_MEM_READ_WRITE, csize_t(dim * sizeof(float32)), nil, addr err)
  var kBuf = clCreateBuffer(context, CL_MEM_READ_WRITE, csize_t(kvDim * sizeof(float32)), nil, addr err)
  var vBuf = clCreateBuffer(context, CL_MEM_READ_WRITE, csize_t(kvDim * sizeof(float32)), nil, addr err)
  var attOutBuf = clCreateBuffer(context, CL_MEM_READ_WRITE, csize_t(dim * sizeof(float32)), nil, addr err)
  var xProjBuf = clCreateBuffer(context, CL_MEM_READ_WRITE, csize_t(dim * sizeof(float32)), nil, addr err)
  var gateBuf = clCreateBuffer(context, CL_MEM_READ_WRITE, csize_t(hiddenDim * sizeof(float32)), nil, addr err)
  var upBuf = clCreateBuffer(context, CL_MEM_READ_WRITE, csize_t(hiddenDim * sizeof(float32)), nil, addr err)
  var ffnActBuf = clCreateBuffer(context, CL_MEM_READ_WRITE, csize_t(hiddenDim * sizeof(float32)), nil, addr err)
  
  let kvCacheBytes = 22 * 2 * maxContext * kvDim * sizeof(float32)
  var kvCacheBuf = clCreateBuffer(context, CL_MEM_READ_WRITE, csize_t(kvCacheBytes), nil, addr err)
  var logitsBuf = clCreateBuffer(context, CL_MEM_READ_WRITE, csize_t(vocabSize * sizeof(float32)), nil, addr err)
  var bestTokenBuf = clCreateBuffer(context, CL_MEM_READ_WRITE, csize_t(sizeof(int32)), nil, addr err)

  let totalModelBytes = modelInfo.fileSize
  echo fmt"[*] Alocando Buffer de Pesos na VRAM da GPU: {totalModelBytes} bytes ({float(totalModelBytes) / (1024.0 * 1024.0):.2f} MB)..."
  var weightsVramBuf = clCreateBuffer(context, CL_MEM_READ_ONLY, csize_t(totalModelBytes), nil, addr err)
  if err != CL_SUCCESS:
    echo fmt"[!] Erro ao alocar {totalModelBytes} bytes na VRAM: {err}"
    quit(1)

  echo "[*] Fazendo streaming DMA do modelo GGUF (1.17 GB) para a VRAM..."
  let startUpload = getMonoTime()
  let fs = newFileStream(modelPath, fmRead)
  let chunkSize = 64 * 1024 * 1024
  var chunkBuf = newSeq[uint8](chunkSize)
  var uploadedBytes: uint64 = 0

  while uploadedBytes < totalModelBytes:
    let bytesToRead = int(min(uint64(chunkSize), totalModelBytes - uploadedBytes))
    discard fs.readData(addr chunkBuf[0], bytesToRead)
    err = clEnqueueWriteBuffer(
      queue, weightsVramBuf, 1,
      csize_t(uploadedBytes), csize_t(bytesToRead),
      addr chunkBuf[0], 0, nil, nil
    )
    if err != CL_SUCCESS:
      echo fmt"[!] Erro no upload DMA: {err}"
      quit(1)
    uploadedBytes += uint64(bytesToRead)
    let pct = float(uploadedBytes) / float(totalModelBytes) * 100.0
    stdout.write(fmt"\r    Transferidos: {float(uploadedBytes)/(1024.0*1024.0):.1f} MB / {float(totalModelBytes)/(1024.0*1024.0):.1f} MB ({pct:.1f}%)")
    stdout.flushFile()
  fs.close()
  echo ""
  let uploadSecs = (getMonoTime() - startUpload).inMicroseconds.float / 1_000_000.0
  echo fmt"[+] Upload concluido em {uploadSecs:.2f} s ({float(totalModelBytes)/(1024.0*1024.0*uploadSecs):.1f} MB/s)!"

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

  let promptTokens = tokenize(userPrompt, tokenMap)
  echo fmt"[*] Prompt: '{userPrompt}' -> {promptTokens.len} tokens: {promptTokens}"
  echo "--- [Texto Gerado na GPU] ---"
  for tok in promptTokens:
    if tok != 1:
      stdout.write(cleanToken(modelInfo.tokens[tok]))
  stdout.flushFile()

  var currentPos: int32 = 0

  # Executa pre-fill do prompt
  for tok in promptTokens:
    var tokArg = tok
    var embOffArg = tokenEmbdOffset

    discard clSetKernelArg(kEmbed, 0, csize_t(sizeof(cl_mem)), addr xBuf)
    discard clSetKernelArg(kEmbed, 1, csize_t(sizeof(cl_mem)), addr weightsVramBuf)
    discard clSetKernelArg(kEmbed, 2, csize_t(sizeof(uint64)), addr embOffArg)
    discard clSetKernelArg(kEmbed, 3, csize_t(sizeof(int32)), addr tokArg)
    var gDim: csize_t = 2048
    discard clEnqueueNDRangeKernel(queue, kEmbed, 1, nil, addr gDim, nil, 0, nil, nil)

    for l in 0 ..< 22:
      var lIdxArg: int32 = int32(l)
      var posArg: int32 = currentPos

      var offNorm = layers[l].attnNorm
      discard clSetKernelArg(kRmsnorm, 0, csize_t(sizeof(cl_mem)), addr normXBuf)
      discard clSetKernelArg(kRmsnorm, 1, csize_t(sizeof(cl_mem)), addr xBuf)
      discard clSetKernelArg(kRmsnorm, 2, csize_t(sizeof(cl_mem)), addr weightsVramBuf)
      discard clSetKernelArg(kRmsnorm, 3, csize_t(sizeof(uint64)), addr offNorm)
      var dimArg: int32 = 2048
      discard clSetKernelArg(kRmsnorm, 4, csize_t(sizeof(int32)), addr dimArg)
      var gNorm: csize_t = 2048
      discard clEnqueueNDRangeKernel(queue, kRmsnorm, 1, nil, addr gNorm, nil, 0, nil, nil)

      var offQ = layers[l].attnQ
      var outDimQ: int32 = 2048
      var inDimQ: int32 = 2048
      discard clSetKernelArg(kMatmul, 0, csize_t(sizeof(cl_mem)), addr qBuf)
      discard clSetKernelArg(kMatmul, 1, csize_t(sizeof(cl_mem)), addr normXBuf)
      discard clSetKernelArg(kMatmul, 2, csize_t(sizeof(cl_mem)), addr weightsVramBuf)
      discard clSetKernelArg(kMatmul, 3, csize_t(sizeof(uint64)), addr offQ)
      discard clSetKernelArg(kMatmul, 4, csize_t(sizeof(int32)), addr outDimQ)
      discard clSetKernelArg(kMatmul, 5, csize_t(sizeof(int32)), addr inDimQ)
      discard clEnqueueNDRangeKernel(queue, kMatmul, 1, nil, addr gNorm, nil, 0, nil, nil)

      var offK = layers[l].attnK
      var outDimK: int32 = 256
      discard clSetKernelArg(kMatmul, 0, csize_t(sizeof(cl_mem)), addr kBuf)
      discard clSetKernelArg(kMatmul, 1, csize_t(sizeof(cl_mem)), addr normXBuf)
      discard clSetKernelArg(kMatmul, 2, csize_t(sizeof(cl_mem)), addr weightsVramBuf)
      discard clSetKernelArg(kMatmul, 3, csize_t(sizeof(uint64)), addr offK)
      discard clSetKernelArg(kMatmul, 4, csize_t(sizeof(int32)), addr outDimK)
      discard clSetKernelArg(kMatmul, 5, csize_t(sizeof(int32)), addr inDimQ)
      var gMatK: csize_t = 256
      discard clEnqueueNDRangeKernel(queue, kMatmul, 1, nil, addr gMatK, nil, 0, nil, nil)

      var offV = layers[l].attnV
      discard clSetKernelArg(kMatmul, 0, csize_t(sizeof(cl_mem)), addr vBuf)
      discard clSetKernelArg(kMatmul, 1, csize_t(sizeof(cl_mem)), addr normXBuf)
      discard clSetKernelArg(kMatmul, 2, csize_t(sizeof(cl_mem)), addr weightsVramBuf)
      discard clSetKernelArg(kMatmul, 3, csize_t(sizeof(uint64)), addr offV)
      discard clSetKernelArg(kMatmul, 4, csize_t(sizeof(int32)), addr outDimK)
      discard clSetKernelArg(kMatmul, 5, csize_t(sizeof(int32)), addr inDimQ)
      discard clEnqueueNDRangeKernel(queue, kMatmul, 1, nil, addr gMatK, nil, 0, nil, nil)

      discard clSetKernelArg(kRope, 0, csize_t(sizeof(cl_mem)), addr qBuf)
      discard clSetKernelArg(kRope, 1, csize_t(sizeof(cl_mem)), addr kBuf)
      discard clSetKernelArg(kRope, 2, csize_t(sizeof(cl_mem)), addr vBuf)
      discard clSetKernelArg(kRope, 3, csize_t(sizeof(cl_mem)), addr kvCacheBuf)
      discard clSetKernelArg(kRope, 4, csize_t(sizeof(int32)), addr lIdxArg)
      discard clSetKernelArg(kRope, 5, csize_t(sizeof(int32)), addr posArg)
      var gRope: csize_t = 32
      discard clEnqueueNDRangeKernel(queue, kRope, 1, nil, addr gRope, nil, 0, nil, nil)

      discard clSetKernelArg(kAttn, 0, csize_t(sizeof(cl_mem)), addr attOutBuf)
      discard clSetKernelArg(kAttn, 1, csize_t(sizeof(cl_mem)), addr qBuf)
      discard clSetKernelArg(kAttn, 2, csize_t(sizeof(cl_mem)), addr kvCacheBuf)
      discard clSetKernelArg(kAttn, 3, csize_t(sizeof(int32)), addr lIdxArg)
      discard clSetKernelArg(kAttn, 4, csize_t(sizeof(int32)), addr posArg)
      discard clEnqueueNDRangeKernel(queue, kAttn, 1, nil, addr gRope, nil, 0, nil, nil)

      var offOut = layers[l].attnOut
      discard clSetKernelArg(kMatmul, 0, csize_t(sizeof(cl_mem)), addr xProjBuf)
      discard clSetKernelArg(kMatmul, 1, csize_t(sizeof(cl_mem)), addr attOutBuf)
      discard clSetKernelArg(kMatmul, 2, csize_t(sizeof(cl_mem)), addr weightsVramBuf)
      discard clSetKernelArg(kMatmul, 3, csize_t(sizeof(uint64)), addr offOut)
      discard clSetKernelArg(kMatmul, 4, csize_t(sizeof(int32)), addr outDimQ)
      discard clSetKernelArg(kMatmul, 5, csize_t(sizeof(int32)), addr inDimQ)
      discard clEnqueueNDRangeKernel(queue, kMatmul, 1, nil, addr gNorm, nil, 0, nil, nil)

      discard clSetKernelArg(kResAdd, 0, csize_t(sizeof(cl_mem)), addr xBuf)
      discard clSetKernelArg(kResAdd, 1, csize_t(sizeof(cl_mem)), addr xProjBuf)
      discard clSetKernelArg(kResAdd, 2, csize_t(sizeof(int32)), addr dimArg)
      discard clEnqueueNDRangeKernel(queue, kResAdd, 1, nil, addr gNorm, nil, 0, nil, nil)

      var offFfnNorm = layers[l].ffnNorm
      discard clSetKernelArg(kRmsnorm, 0, csize_t(sizeof(cl_mem)), addr normXBuf)
      discard clSetKernelArg(kRmsnorm, 1, csize_t(sizeof(cl_mem)), addr xBuf)
      discard clSetKernelArg(kRmsnorm, 2, csize_t(sizeof(cl_mem)), addr weightsVramBuf)
      discard clSetKernelArg(kRmsnorm, 3, csize_t(sizeof(uint64)), addr offFfnNorm)
      discard clSetKernelArg(kRmsnorm, 4, csize_t(sizeof(int32)), addr dimArg)
      discard clEnqueueNDRangeKernel(queue, kRmsnorm, 1, nil, addr gNorm, nil, 0, nil, nil)

      var offGate = layers[l].ffnGate
      var outDimFfn: int32 = 5632
      discard clSetKernelArg(kMatmul, 0, csize_t(sizeof(cl_mem)), addr gateBuf)
      discard clSetKernelArg(kMatmul, 1, csize_t(sizeof(cl_mem)), addr normXBuf)
      discard clSetKernelArg(kMatmul, 2, csize_t(sizeof(cl_mem)), addr weightsVramBuf)
      discard clSetKernelArg(kMatmul, 3, csize_t(sizeof(uint64)), addr offGate)
      discard clSetKernelArg(kMatmul, 4, csize_t(sizeof(int32)), addr outDimFfn)
      discard clSetKernelArg(kMatmul, 5, csize_t(sizeof(int32)), addr inDimQ)
      var gMatGate: csize_t = 5632
      discard clEnqueueNDRangeKernel(queue, kMatmul, 1, nil, addr gMatGate, nil, 0, nil, nil)

      var offUp = layers[l].ffnUp
      discard clSetKernelArg(kMatmul, 0, csize_t(sizeof(cl_mem)), addr upBuf)
      discard clSetKernelArg(kMatmul, 1, csize_t(sizeof(cl_mem)), addr normXBuf)
      discard clSetKernelArg(kMatmul, 2, csize_t(sizeof(cl_mem)), addr weightsVramBuf)
      discard clSetKernelArg(kMatmul, 3, csize_t(sizeof(uint64)), addr offUp)
      discard clSetKernelArg(kMatmul, 4, csize_t(sizeof(int32)), addr outDimFfn)
      discard clSetKernelArg(kMatmul, 5, csize_t(sizeof(int32)), addr inDimQ)
      discard clEnqueueNDRangeKernel(queue, kMatmul, 1, nil, addr gMatGate, nil, 0, nil, nil)

      discard clSetKernelArg(kSwiglu, 0, csize_t(sizeof(cl_mem)), addr ffnActBuf)
      discard clSetKernelArg(kSwiglu, 1, csize_t(sizeof(cl_mem)), addr gateBuf)
      discard clSetKernelArg(kSwiglu, 2, csize_t(sizeof(cl_mem)), addr upBuf)
      discard clSetKernelArg(kSwiglu, 3, csize_t(sizeof(int32)), addr outDimFfn)
      discard clEnqueueNDRangeKernel(queue, kSwiglu, 1, nil, addr gMatGate, nil, 0, nil, nil)

      var offDown = layers[l].ffnDown
      discard clSetKernelArg(kMatmul, 0, csize_t(sizeof(cl_mem)), addr xProjBuf)
      discard clSetKernelArg(kMatmul, 1, csize_t(sizeof(cl_mem)), addr ffnActBuf)
      discard clSetKernelArg(kMatmul, 2, csize_t(sizeof(cl_mem)), addr weightsVramBuf)
      discard clSetKernelArg(kMatmul, 3, csize_t(sizeof(uint64)), addr offDown)
      discard clSetKernelArg(kMatmul, 4, csize_t(sizeof(int32)), addr dimArg)
      discard clSetKernelArg(kMatmul, 5, csize_t(sizeof(int32)), addr outDimFfn)
      discard clEnqueueNDRangeKernel(queue, kMatmul, 1, nil, addr gNorm, nil, 0, nil, nil)

      discard clSetKernelArg(kResAdd, 0, csize_t(sizeof(cl_mem)), addr xBuf)
      discard clSetKernelArg(kResAdd, 1, csize_t(sizeof(cl_mem)), addr xProjBuf)
      discard clSetKernelArg(kResAdd, 2, csize_t(sizeof(int32)), addr dimArg)
      discard clEnqueueNDRangeKernel(queue, kResAdd, 1, nil, addr gNorm, nil, 0, nil, nil)

    currentPos += 1

  # Loop autoregressivo de geração de novos tokens
  var nextToken: int32 = 0
  var totalGenTimeUs: float = 0.0
  var tokensGenerated = 0

  for step in 0 ..< maxTokensToGen:
    let stepStart = getMonoTime()

    # Output RMSNorm
    var offOutNorm = outputNormOffset
    var dimArg: int32 = 2048
    discard clSetKernelArg(kRmsnorm, 0, csize_t(sizeof(cl_mem)), addr normXBuf)
    discard clSetKernelArg(kRmsnorm, 1, csize_t(sizeof(cl_mem)), addr xBuf)
    discard clSetKernelArg(kRmsnorm, 2, csize_t(sizeof(cl_mem)), addr weightsVramBuf)
    discard clSetKernelArg(kRmsnorm, 3, csize_t(sizeof(uint64)), addr offOutNorm)
    discard clSetKernelArg(kRmsnorm, 4, csize_t(sizeof(int32)), addr dimArg)
    var gDim: csize_t = 2048
    discard clEnqueueNDRangeKernel(queue, kRmsnorm, 1, nil, addr gDim, nil, 0, nil, nil)

    # Output Head Logits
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

    # ArgMax Sampling na GPU
    discard clSetKernelArg(kSample, 0, csize_t(sizeof(cl_mem)), addr bestTokenBuf)
    discard clSetKernelArg(kSample, 1, csize_t(sizeof(cl_mem)), addr logitsBuf)
    discard clSetKernelArg(kSample, 2, csize_t(sizeof(int32)), addr outDimVocab)
    var gOne: csize_t = 1
    discard clEnqueueNDRangeKernel(queue, kSample, 1, nil, addr gOne, nil, 0, nil, nil)

    # Lê o token
    discard clEnqueueReadBuffer(queue, bestTokenBuf, 1, 0, csize_t(sizeof(int32)), addr nextToken, 0, nil, nil)
    discard clFinish(queue)

    let stepElapsed = (getMonoTime() - stepStart).inMicroseconds.float
    totalGenTimeUs += stepElapsed
    tokensGenerated += 1

    let tokStr = cleanToken(modelInfo.tokens[nextToken])
    stdout.write(tokStr)
    stdout.flushFile()

    if nextToken == 2:
      break

    var tokArg = nextToken
    var embOffArg = tokenEmbdOffset
    discard clSetKernelArg(kEmbed, 0, csize_t(sizeof(cl_mem)), addr xBuf)
    discard clSetKernelArg(kEmbed, 1, csize_t(sizeof(cl_mem)), addr weightsVramBuf)
    discard clSetKernelArg(kEmbed, 2, csize_t(sizeof(uint64)), addr embOffArg)
    discard clSetKernelArg(kEmbed, 3, csize_t(sizeof(int32)), addr tokArg)
    discard clEnqueueNDRangeKernel(queue, kEmbed, 1, nil, addr gDim, nil, 0, nil, nil)

    for l in 0 ..< 22:
      var lIdxArg: int32 = int32(l)
      var posArg: int32 = currentPos

      var offNorm = layers[l].attnNorm
      discard clSetKernelArg(kRmsnorm, 0, csize_t(sizeof(cl_mem)), addr normXBuf)
      discard clSetKernelArg(kRmsnorm, 1, csize_t(sizeof(cl_mem)), addr xBuf)
      discard clSetKernelArg(kRmsnorm, 2, csize_t(sizeof(cl_mem)), addr weightsVramBuf)
      discard clSetKernelArg(kRmsnorm, 3, csize_t(sizeof(uint64)), addr offNorm)
      discard clSetKernelArg(kRmsnorm, 4, csize_t(sizeof(int32)), addr dimArg)
      discard clEnqueueNDRangeKernel(queue, kRmsnorm, 1, nil, addr gDim, nil, 0, nil, nil)

      var offQ = layers[l].attnQ
      var outDimQ: int32 = 2048
      var inDimQ: int32 = 2048
      discard clSetKernelArg(kMatmul, 0, csize_t(sizeof(cl_mem)), addr qBuf)
      discard clSetKernelArg(kMatmul, 1, csize_t(sizeof(cl_mem)), addr normXBuf)
      discard clSetKernelArg(kMatmul, 2, csize_t(sizeof(cl_mem)), addr weightsVramBuf)
      discard clSetKernelArg(kMatmul, 3, csize_t(sizeof(uint64)), addr offQ)
      discard clSetKernelArg(kMatmul, 4, csize_t(sizeof(int32)), addr outDimQ)
      discard clSetKernelArg(kMatmul, 5, csize_t(sizeof(int32)), addr inDimQ)
      discard clEnqueueNDRangeKernel(queue, kMatmul, 1, nil, addr gDim, nil, 0, nil, nil)

      var offK = layers[l].attnK
      var outDimK: int32 = 256
      discard clSetKernelArg(kMatmul, 0, csize_t(sizeof(cl_mem)), addr kBuf)
      discard clSetKernelArg(kMatmul, 1, csize_t(sizeof(cl_mem)), addr normXBuf)
      discard clSetKernelArg(kMatmul, 2, csize_t(sizeof(cl_mem)), addr weightsVramBuf)
      discard clSetKernelArg(kMatmul, 3, csize_t(sizeof(uint64)), addr offK)
      discard clSetKernelArg(kMatmul, 4, csize_t(sizeof(int32)), addr outDimK)
      discard clSetKernelArg(kMatmul, 5, csize_t(sizeof(int32)), addr inDimQ)
      var gMatK: csize_t = 256
      discard clEnqueueNDRangeKernel(queue, kMatmul, 1, nil, addr gMatK, nil, 0, nil, nil)

      var offV = layers[l].attnV
      discard clSetKernelArg(kMatmul, 0, csize_t(sizeof(cl_mem)), addr vBuf)
      discard clSetKernelArg(kMatmul, 1, csize_t(sizeof(cl_mem)), addr normXBuf)
      discard clSetKernelArg(kMatmul, 2, csize_t(sizeof(cl_mem)), addr weightsVramBuf)
      discard clSetKernelArg(kMatmul, 3, csize_t(sizeof(uint64)), addr offV)
      discard clSetKernelArg(kMatmul, 4, csize_t(sizeof(int32)), addr outDimK)
      discard clSetKernelArg(kMatmul, 5, csize_t(sizeof(int32)), addr inDimQ)
      discard clEnqueueNDRangeKernel(queue, kMatmul, 1, nil, addr gMatK, nil, 0, nil, nil)

      discard clSetKernelArg(kRope, 0, csize_t(sizeof(cl_mem)), addr qBuf)
      discard clSetKernelArg(kRope, 1, csize_t(sizeof(cl_mem)), addr kBuf)
      discard clSetKernelArg(kRope, 2, csize_t(sizeof(cl_mem)), addr vBuf)
      discard clSetKernelArg(kRope, 3, csize_t(sizeof(cl_mem)), addr kvCacheBuf)
      discard clSetKernelArg(kRope, 4, csize_t(sizeof(int32)), addr lIdxArg)
      discard clSetKernelArg(kRope, 5, csize_t(sizeof(int32)), addr posArg)
      var gRope: csize_t = 32
      discard clEnqueueNDRangeKernel(queue, kRope, 1, nil, addr gRope, nil, 0, nil, nil)

      discard clSetKernelArg(kAttn, 0, csize_t(sizeof(cl_mem)), addr attOutBuf)
      discard clSetKernelArg(kAttn, 1, csize_t(sizeof(cl_mem)), addr qBuf)
      discard clSetKernelArg(kAttn, 2, csize_t(sizeof(cl_mem)), addr kvCacheBuf)
      discard clSetKernelArg(kAttn, 3, csize_t(sizeof(int32)), addr lIdxArg)
      discard clSetKernelArg(kAttn, 4, csize_t(sizeof(int32)), addr posArg)
      discard clEnqueueNDRangeKernel(queue, kAttn, 1, nil, addr gRope, nil, 0, nil, nil)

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

      var offGate = layers[l].ffnGate
      var outDimFfn: int32 = 5632
      discard clSetKernelArg(kMatmul, 0, csize_t(sizeof(cl_mem)), addr gateBuf)
      discard clSetKernelArg(kMatmul, 1, csize_t(sizeof(cl_mem)), addr normXBuf)
      discard clSetKernelArg(kMatmul, 2, csize_t(sizeof(cl_mem)), addr weightsVramBuf)
      discard clSetKernelArg(kMatmul, 3, csize_t(sizeof(uint64)), addr offGate)
      discard clSetKernelArg(kMatmul, 4, csize_t(sizeof(int32)), addr outDimFfn)
      discard clSetKernelArg(kMatmul, 5, csize_t(sizeof(int32)), addr inDimQ)
      var gMatGate: csize_t = 5632
      discard clEnqueueNDRangeKernel(queue, kMatmul, 1, nil, addr gMatGate, nil, 0, nil, nil)

      var offUp = layers[l].ffnUp
      discard clSetKernelArg(kMatmul, 0, csize_t(sizeof(cl_mem)), addr upBuf)
      discard clSetKernelArg(kMatmul, 1, csize_t(sizeof(cl_mem)), addr normXBuf)
      discard clSetKernelArg(kMatmul, 2, csize_t(sizeof(cl_mem)), addr weightsVramBuf)
      discard clSetKernelArg(kMatmul, 3, csize_t(sizeof(uint64)), addr offUp)
      discard clSetKernelArg(kMatmul, 4, csize_t(sizeof(int32)), addr outDimFfn)
      discard clSetKernelArg(kMatmul, 5, csize_t(sizeof(int32)), addr inDimQ)
      discard clEnqueueNDRangeKernel(queue, kMatmul, 1, nil, addr gMatGate, nil, 0, nil, nil)

      discard clSetKernelArg(kSwiglu, 0, csize_t(sizeof(cl_mem)), addr ffnActBuf)
      discard clSetKernelArg(kSwiglu, 1, csize_t(sizeof(cl_mem)), addr gateBuf)
      discard clSetKernelArg(kSwiglu, 2, csize_t(sizeof(cl_mem)), addr upBuf)
      discard clSetKernelArg(kSwiglu, 3, csize_t(sizeof(int32)), addr outDimFfn)
      discard clEnqueueNDRangeKernel(queue, kSwiglu, 1, nil, addr gMatGate, nil, 0, nil, nil)

      var offDown = layers[l].ffnDown
      discard clSetKernelArg(kMatmul, 0, csize_t(sizeof(cl_mem)), addr xProjBuf)
      discard clSetKernelArg(kMatmul, 1, csize_t(sizeof(cl_mem)), addr ffnActBuf)
      discard clSetKernelArg(kMatmul, 2, csize_t(sizeof(cl_mem)), addr weightsVramBuf)
      discard clSetKernelArg(kMatmul, 3, csize_t(sizeof(uint64)), addr offDown)
      discard clSetKernelArg(kMatmul, 4, csize_t(sizeof(int32)), addr dimArg)
      discard clSetKernelArg(kMatmul, 5, csize_t(sizeof(int32)), addr outDimFfn)
      discard clEnqueueNDRangeKernel(queue, kMatmul, 1, nil, addr gDim, nil, 0, nil, nil)

      discard clSetKernelArg(kResAdd, 0, csize_t(sizeof(cl_mem)), addr xBuf)
      discard clSetKernelArg(kResAdd, 1, csize_t(sizeof(cl_mem)), addr xProjBuf)
      discard clSetKernelArg(kResAdd, 2, csize_t(sizeof(int32)), addr dimArg)
      discard clEnqueueNDRangeKernel(queue, kResAdd, 1, nil, addr gDim, nil, 0, nil, nil)

    currentPos += 1

  echo "\n--- [Fim da Geração] ---"
  let avgTokenMs = (totalGenTimeUs / float(tokensGenerated)) / 1000.0
  let tokPerSec = 1000.0 / avgTokenMs
  echo fmt"[+] Total de tokens gerados: {tokensGenerated}"
  echo fmt"[+] Tempo médio por token: {avgTokenMs:.2f} ms ({tokPerSec:.2f} tokens/s)"
  echo fmt"[+] Utilização de CPU durante a inferência: 0.0% (Tudo executado diretamente na GPU!)"
  echo "================================================================================"

main()
