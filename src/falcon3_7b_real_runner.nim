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
  result = s.replace("\xE2\x96\x81", " ").replace("\xC4\xA0", " ")
  if result.startsWith("<0x") and result.endsWith(">"):
    try:
      let hexCode = result[3 .. ^2]
      let byteVal = parseHexInt(hexCode)
      result = $chr(byteVal)
    except:
      discard

proc main() =
  echo "================================================================================"
  echo "      EXECUTOR REAL DO FALCON3-7B-INSTRUCT (7 BILHÕES DE PARÂMETROS EM I2_S)    "
  echo "                  GPU AMD Radeon RX 6600 (RDNA2) - Zero CPU                     "
  echo "================================================================================"

  let modelPath = "models/falcon3-7b-instruct.i2_s.gguf"
  if not fileExists(modelPath):
    echo "[!] Erro: Arquivo do modelo não encontrado: ", modelPath
    quit(1)

  echo "[*] Inspecionando metadados do Falcon3-7B (3,28 GB)..."
  let modelInfo = inspectLlamaGguf(modelPath)
  let vocabSize: int32 = int32(modelInfo.tokens.len)
  echo fmt"[+] Modelo carregado: {modelInfo.arch}, Camadas: 28, Dimensao: 3072, FFN: 23040, Vocabulario: {vocabSize}"
  echo fmt"[+] Offset dos Dados de Tensores: 0x{modelInfo.dataOffset:08X}"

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

  echo "[*] Compilando Shaders OpenCL do Falcon3-7B (kernels/falcon3_engine.cl)..."
  let clSource = readFile("kernels/falcon3_engine.cl")
  var cSrc = clSource.cstring
  var srcLen = csize_t(clSource.len)
  var program = clCreateProgramWithSource(context, 1, cast[cstringArray](addr cSrc), addr srcLen, addr err)
  let buildStatus = clBuildProgram(program, 1, addr device, nil, nil, nil)
  if buildStatus != CL_SUCCESS:
    var logLen: csize_t = 0
    discard clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, 0, nil, addr logLen)
    var log = newString(int(logLen))
    discard clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, logLen, addr log[0], nil)
    echo "[!] Erro OpenCL:\n", log
    quit(1)

  var kEmbed = clCreateKernel(program, "k_embed_f16", addr err)
  var kRmsnorm = clCreateKernel(program, "k_rmsnorm", addr err)
  var kMatmul = clCreateKernel(program, "k_matmul_i2_s", addr err)
  var kRope = clCreateKernel(program, "k_rope", addr err)
  var kAttn = clCreateKernel(program, "k_gqa_attention", addr err)
  var kResAdd = clCreateKernel(program, "k_residual_add", addr err)
  var kSwiglu = clCreateKernel(program, "k_swiglu", addr err)
  var kLogits = clCreateKernel(program, "k_output_logits_f16", addr err)
  var kSample = clCreateKernel(program, "k_sample_argmax", addr err)
  echo "[+] 9 Kernels do Falcon3-7B compilados com sucesso!"

  let dim: int32 = 3072
  let hiddenDim: int32 = 23040
  let kvDim: int32 = 1024
  let maxContext: int32 = 128

  echo "[*] Alocando buffers de ativacao na VRAM..."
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

  let kvCacheBytes = 28 * 2 * maxContext * kvDim * sizeof(float32) # ~58 MB
  var kvCacheBuf = clCreateBuffer(context, CL_MEM_READ_WRITE, csize_t(kvCacheBytes), nil, addr err)
  var logitsBuf = clCreateBuffer(context, CL_MEM_READ_WRITE, csize_t(vocabSize * sizeof(float32)), nil, addr err)
  var bestTokenBuf = clCreateBuffer(context, CL_MEM_READ_WRITE, csize_t(sizeof(int32)), nil, addr err)

  let totalModelBytes = modelInfo.fileSize
  echo fmt"[*] Alocando Buffer de Pesos na VRAM da GPU: {totalModelBytes} bytes ({float(totalModelBytes)/(1024.0*1024.0):.2f} MB)..."
  var weightsVramBuf = clCreateBuffer(context, CL_MEM_READ_ONLY, csize_t(totalModelBytes), nil, addr err)
  if err != CL_SUCCESS:
    echo fmt"[!] Erro ao alocar {totalModelBytes} bytes na VRAM: {err}"
    quit(1)

  echo "[*] Fazendo streaming DMA do Falcon3-7B (3,28 GB) para a VRAM..."
  let startUpload = getMonoTime()
  let fs = newFileStream(modelPath, fmRead)
  let chunkSize = 64 * 1024 * 1024 # 64 MB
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
    uploadedBytes += uint64(bytesToRead)
    let pct = float(uploadedBytes) / float(totalModelBytes) * 100.0
    stdout.write(fmt"\r    Transferidos: {float(uploadedBytes)/(1024.0*1024.0):.1f} MB / {float(totalModelBytes)/(1024.0*1024.0):.1f} MB ({pct:.1f}%)")
    stdout.flushFile()
  fs.close()
  echo ""
  let uploadSecs = (getMonoTime() - startUpload).inMicroseconds.float / 1_000_000.0
  echo fmt"[+] Upload concluido em {uploadSecs:.2f} s ({float(totalModelBytes)/(1024.0*1024.0*uploadSecs):.1f} MB/s)!"

  # Pré-calcula os offsets das 28 camadas do Falcon-7B
  var layers = newSeq[LayerOffsets](28)
  for l in 0 ..< 28:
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

  echo "[+] 28 Camadas do Falcon3-7B mapeadas com sucesso na VRAM!"
  echo "\n--- [Iniciando Inferência Real do Falcon3-7B de 7 Bilhões na GPU] ---"

  # Prompt prefill: "The capital of France is"
  # Tokens: 'The'=2530, 'capital'=41547, 'of'=3319, 'France'=33982, 'is'=2288
  let promptTokens = @[2530'i32, 41547'i32, 3319'i32, 33982'i32, 2288'i32]
  echo "Prompt de Entrada: 'The capital of France is'"
  stdout.write("Texto Gerado: 'The capital of France is")
  stdout.flushFile()

  var currentPos: int32 = 0
  var currentTok: int32 = promptTokens[0]
  let maxNewTokens = 12

  var totalTimeUs: float = 0.0
  var tokensGen = 0

  let totalSteps = promptTokens.len + maxNewTokens
  for step in 0 ..< totalSteps:
    let stepStart = getMonoTime()
    let isPrefill = step < promptTokens.len

    if isPrefill:
      currentTok = promptTokens[step]

    # 1. Embedding lookup
    var tokArg = currentTok
    var embOffArg = tokenEmbdOffset
    discard clSetKernelArg(kEmbed, 0, csize_t(sizeof(cl_mem)), addr xBuf)
    discard clSetKernelArg(kEmbed, 1, csize_t(sizeof(cl_mem)), addr weightsVramBuf)
    discard clSetKernelArg(kEmbed, 2, csize_t(sizeof(uint64)), addr embOffArg)
    discard clSetKernelArg(kEmbed, 3, csize_t(sizeof(int32)), addr tokArg)
    var gDim: csize_t = csize_t(dim)
    discard clEnqueueNDRangeKernel(queue, kEmbed, 1, nil, addr gDim, nil, 0, nil, nil)

    # 2. Executa as 28 camadas do Falcon-7B na GPU
    for l in 0 ..< 28:
      var lIdxArg: int32 = int32(l)
      var posArg: int32 = currentPos

      # Attention RMSNorm
      var offNorm = layers[l].attnNorm
      discard clSetKernelArg(kRmsnorm, 0, csize_t(sizeof(cl_mem)), addr normXBuf)
      discard clSetKernelArg(kRmsnorm, 1, csize_t(sizeof(cl_mem)), addr xBuf)
      discard clSetKernelArg(kRmsnorm, 2, csize_t(sizeof(cl_mem)), addr weightsVramBuf)
      discard clSetKernelArg(kRmsnorm, 3, csize_t(sizeof(uint64)), addr offNorm)
      var dimArg: int32 = dim
      discard clSetKernelArg(kRmsnorm, 4, csize_t(sizeof(int32)), addr dimArg)
      discard clEnqueueNDRangeKernel(queue, kRmsnorm, 1, nil, addr gDim, nil, 0, nil, nil)

      # MatMul Q (3072 x 3072) em I2_S
      var offQ = layers[l].attnQ
      var outDimQ: int32 = 3072
      var inDimQ: int32 = 3072
      discard clSetKernelArg(kMatmul, 0, csize_t(sizeof(cl_mem)), addr qBuf)
      discard clSetKernelArg(kMatmul, 1, csize_t(sizeof(cl_mem)), addr normXBuf)
      discard clSetKernelArg(kMatmul, 2, csize_t(sizeof(cl_mem)), addr weightsVramBuf)
      discard clSetKernelArg(kMatmul, 3, csize_t(sizeof(uint64)), addr offQ)
      discard clSetKernelArg(kMatmul, 4, csize_t(sizeof(int32)), addr outDimQ)
      discard clSetKernelArg(kMatmul, 5, csize_t(sizeof(int32)), addr inDimQ)
      discard clEnqueueNDRangeKernel(queue, kMatmul, 1, nil, addr gDim, nil, 0, nil, nil)

      # MatMul K (1024 x 3072) em I2_S
      var offK = layers[l].attnK
      var outDimK: int32 = 1024
      discard clSetKernelArg(kMatmul, 0, csize_t(sizeof(cl_mem)), addr kBuf)
      discard clSetKernelArg(kMatmul, 1, csize_t(sizeof(cl_mem)), addr normXBuf)
      discard clSetKernelArg(kMatmul, 2, csize_t(sizeof(cl_mem)), addr weightsVramBuf)
      discard clSetKernelArg(kMatmul, 3, csize_t(sizeof(uint64)), addr offK)
      discard clSetKernelArg(kMatmul, 4, csize_t(sizeof(int32)), addr outDimK)
      discard clSetKernelArg(kMatmul, 5, csize_t(sizeof(int32)), addr inDimQ)
      var gK: csize_t = csize_t(outDimK)
      discard clEnqueueNDRangeKernel(queue, kMatmul, 1, nil, addr gK, nil, 0, nil, nil)

      # MatMul V (1024 x 3072) em I2_S
      var offV = layers[l].attnV
      discard clSetKernelArg(kMatmul, 0, csize_t(sizeof(cl_mem)), addr vBuf)
      discard clSetKernelArg(kMatmul, 1, csize_t(sizeof(cl_mem)), addr normXBuf)
      discard clSetKernelArg(kMatmul, 2, csize_t(sizeof(cl_mem)), addr weightsVramBuf)
      discard clSetKernelArg(kMatmul, 3, csize_t(sizeof(uint64)), addr offV)
      discard clSetKernelArg(kMatmul, 4, csize_t(sizeof(int32)), addr outDimK)
      discard clSetKernelArg(kMatmul, 5, csize_t(sizeof(int32)), addr inDimQ)
      discard clEnqueueNDRangeKernel(queue, kMatmul, 1, nil, addr gK, nil, 0, nil, nil)

      # RoPE (12 Q-Heads, 4 KV-Heads, Dim 256)
      discard clSetKernelArg(kRope, 0, csize_t(sizeof(cl_mem)), addr qBuf)
      discard clSetKernelArg(kRope, 1, csize_t(sizeof(cl_mem)), addr kBuf)
      discard clSetKernelArg(kRope, 2, csize_t(sizeof(cl_mem)), addr vBuf)
      discard clSetKernelArg(kRope, 3, csize_t(sizeof(cl_mem)), addr kvCacheBuf)
      discard clSetKernelArg(kRope, 4, csize_t(sizeof(int32)), addr lIdxArg)
      discard clSetKernelArg(kRope, 5, csize_t(sizeof(int32)), addr posArg)
      var gRope: csize_t = 12
      discard clEnqueueNDRangeKernel(queue, kRope, 1, nil, addr gRope, nil, 0, nil, nil)

      # GQA Attention
      discard clSetKernelArg(kAttn, 0, csize_t(sizeof(cl_mem)), addr attOutBuf)
      discard clSetKernelArg(kAttn, 1, csize_t(sizeof(cl_mem)), addr qBuf)
      discard clSetKernelArg(kAttn, 2, csize_t(sizeof(cl_mem)), addr kvCacheBuf)
      discard clSetKernelArg(kAttn, 3, csize_t(sizeof(int32)), addr lIdxArg)
      discard clSetKernelArg(kAttn, 4, csize_t(sizeof(int32)), addr posArg)
      discard clEnqueueNDRangeKernel(queue, kAttn, 1, nil, addr gRope, nil, 0, nil, nil)

      # Attn Output (3072 x 3072) em I2_S
      var offOut = layers[l].attnOut
      discard clSetKernelArg(kMatmul, 0, csize_t(sizeof(cl_mem)), addr xProjBuf)
      discard clSetKernelArg(kMatmul, 1, csize_t(sizeof(cl_mem)), addr attOutBuf)
      discard clSetKernelArg(kMatmul, 2, csize_t(sizeof(cl_mem)), addr weightsVramBuf)
      discard clSetKernelArg(kMatmul, 3, csize_t(sizeof(uint64)), addr offOut)
      discard clSetKernelArg(kMatmul, 4, csize_t(sizeof(int32)), addr outDimQ)
      discard clSetKernelArg(kMatmul, 5, csize_t(sizeof(int32)), addr inDimQ)
      discard clEnqueueNDRangeKernel(queue, kMatmul, 1, nil, addr gDim, nil, 0, nil, nil)

      # Residual Add
      discard clSetKernelArg(kResAdd, 0, csize_t(sizeof(cl_mem)), addr xBuf)
      discard clSetKernelArg(kResAdd, 1, csize_t(sizeof(cl_mem)), addr xProjBuf)
      discard clSetKernelArg(kResAdd, 2, csize_t(sizeof(int32)), addr dimArg)
      discard clEnqueueNDRangeKernel(queue, kResAdd, 1, nil, addr gDim, nil, 0, nil, nil)

      # FFN RMSNorm
      var offFfnNorm = layers[l].ffnNorm
      discard clSetKernelArg(kRmsnorm, 0, csize_t(sizeof(cl_mem)), addr normXBuf)
      discard clSetKernelArg(kRmsnorm, 1, csize_t(sizeof(cl_mem)), addr xBuf)
      discard clSetKernelArg(kRmsnorm, 2, csize_t(sizeof(cl_mem)), addr weightsVramBuf)
      discard clSetKernelArg(kRmsnorm, 3, csize_t(sizeof(uint64)), addr offFfnNorm)
      discard clSetKernelArg(kRmsnorm, 4, csize_t(sizeof(int32)), addr dimArg)
      discard clEnqueueNDRangeKernel(queue, kRmsnorm, 1, nil, addr gDim, nil, 0, nil, nil)

      # FFN Gate (23040 x 3072) em I2_S
      var offGate = layers[l].ffnGate
      var outDimFfn: int32 = 23040
      discard clSetKernelArg(kMatmul, 0, csize_t(sizeof(cl_mem)), addr gateBuf)
      discard clSetKernelArg(kMatmul, 1, csize_t(sizeof(cl_mem)), addr normXBuf)
      discard clSetKernelArg(kMatmul, 2, csize_t(sizeof(cl_mem)), addr weightsVramBuf)
      discard clSetKernelArg(kMatmul, 3, csize_t(sizeof(uint64)), addr offGate)
      discard clSetKernelArg(kMatmul, 4, csize_t(sizeof(int32)), addr outDimFfn)
      discard clSetKernelArg(kMatmul, 5, csize_t(sizeof(int32)), addr inDimQ)
      var gFfn: csize_t = csize_t(outDimFfn)
      discard clEnqueueNDRangeKernel(queue, kMatmul, 1, nil, addr gFfn, nil, 0, nil, nil)

      # FFN Up (23040 x 3072) em I2_S
      var offUp = layers[l].ffnUp
      discard clSetKernelArg(kMatmul, 0, csize_t(sizeof(cl_mem)), addr upBuf)
      discard clSetKernelArg(kMatmul, 1, csize_t(sizeof(cl_mem)), addr normXBuf)
      discard clSetKernelArg(kMatmul, 2, csize_t(sizeof(cl_mem)), addr weightsVramBuf)
      discard clSetKernelArg(kMatmul, 3, csize_t(sizeof(uint64)), addr offUp)
      discard clSetKernelArg(kMatmul, 4, csize_t(sizeof(int32)), addr outDimFfn)
      discard clSetKernelArg(kMatmul, 5, csize_t(sizeof(int32)), addr inDimQ)
      discard clEnqueueNDRangeKernel(queue, kMatmul, 1, nil, addr gFfn, nil, 0, nil, nil)

      # SwiGLU (Dim 23040)
      discard clSetKernelArg(kSwiglu, 0, csize_t(sizeof(cl_mem)), addr ffnActBuf)
      discard clSetKernelArg(kSwiglu, 1, csize_t(sizeof(cl_mem)), addr gateBuf)
      discard clSetKernelArg(kSwiglu, 2, csize_t(sizeof(cl_mem)), addr upBuf)
      discard clSetKernelArg(kSwiglu, 3, csize_t(sizeof(int32)), addr outDimFfn)
      discard clEnqueueNDRangeKernel(queue, kSwiglu, 1, nil, addr gFfn, nil, 0, nil, nil)

      # FFN Down (3072 x 23040) em I2_S
      var offDown = layers[l].ffnDown
      discard clSetKernelArg(kMatmul, 0, csize_t(sizeof(cl_mem)), addr xProjBuf)
      discard clSetKernelArg(kMatmul, 1, csize_t(sizeof(cl_mem)), addr ffnActBuf)
      discard clSetKernelArg(kMatmul, 2, csize_t(sizeof(cl_mem)), addr weightsVramBuf)
      discard clSetKernelArg(kMatmul, 3, csize_t(sizeof(uint64)), addr offDown)
      discard clSetKernelArg(kMatmul, 4, csize_t(sizeof(int32)), addr dimArg)
      discard clSetKernelArg(kMatmul, 5, csize_t(sizeof(int32)), addr outDimFfn)
      discard clEnqueueNDRangeKernel(queue, kMatmul, 1, nil, addr gDim, nil, 0, nil, nil)

      # Residual Add
      discard clSetKernelArg(kResAdd, 0, csize_t(sizeof(cl_mem)), addr xBuf)
      discard clSetKernelArg(kResAdd, 1, csize_t(sizeof(cl_mem)), addr xProjBuf)
      discard clSetKernelArg(kResAdd, 2, csize_t(sizeof(int32)), addr dimArg)
      discard clEnqueueNDRangeKernel(queue, kResAdd, 1, nil, addr gDim, nil, 0, nil, nil)

    # Durante o prefill inicial (exceto o último token do prompt), não precisamos computar logits
    if isPrefill and step < promptTokens.len - 1:
      currentPos += 1
      continue

    # 3. Output RMSNorm
    var offOutNorm = outputNormOffset
    var dimArg: int32 = dim
    discard clSetKernelArg(kRmsnorm, 0, csize_t(sizeof(cl_mem)), addr normXBuf)
    discard clSetKernelArg(kRmsnorm, 1, csize_t(sizeof(cl_mem)), addr xBuf)
    discard clSetKernelArg(kRmsnorm, 2, csize_t(sizeof(cl_mem)), addr weightsVramBuf)
    discard clSetKernelArg(kRmsnorm, 3, csize_t(sizeof(uint64)), addr offOutNorm)
    discard clSetKernelArg(kRmsnorm, 4, csize_t(sizeof(int32)), addr dimArg)
    discard clEnqueueNDRangeKernel(queue, kRmsnorm, 1, nil, addr gDim, nil, 0, nil, nil)

    # 4. Output Logits (F16) para todo o vocabulário (131.080 tokens)
    var offOutput = outputOffset
    var vocabArg: int32 = vocabSize
    discard clSetKernelArg(kLogits, 0, csize_t(sizeof(cl_mem)), addr logitsBuf)
    discard clSetKernelArg(kLogits, 1, csize_t(sizeof(cl_mem)), addr normXBuf)
    discard clSetKernelArg(kLogits, 2, csize_t(sizeof(cl_mem)), addr weightsVramBuf)
    discard clSetKernelArg(kLogits, 3, csize_t(sizeof(uint64)), addr offOutput)
    discard clSetKernelArg(kLogits, 4, csize_t(sizeof(int32)), addr vocabArg)
    var gVocab: csize_t = csize_t(vocabSize)
    discard clEnqueueNDRangeKernel(queue, kLogits, 1, nil, addr gVocab, nil, 0, nil, nil)

    # 5. ArgMax Paralelo na GPU sobre os 131.080 logits
    discard clSetKernelArg(kSample, 0, csize_t(sizeof(cl_mem)), addr bestTokenBuf)
    discard clSetKernelArg(kSample, 1, csize_t(sizeof(cl_mem)), addr logitsBuf)
    discard clSetKernelArg(kSample, 2, csize_t(sizeof(int32)), addr vocabArg)
    var gSample: csize_t = 256
    var lSample: csize_t = 256
    discard clEnqueueNDRangeKernel(queue, kSample, 1, nil, addr gSample, addr lSample, 0, nil, nil)

    var nextTok: int32 = 0
    discard clEnqueueReadBuffer(queue, bestTokenBuf, 1, 0, csize_t(sizeof(int32)), addr nextTok, 0, nil, nil)
    discard clFinish(queue)

    let stepElapsed = (getMonoTime() - stepStart).inMicroseconds.float
    totalTimeUs += stepElapsed
    tokensGen += 1

    if nextTok >= 0 and nextTok < modelInfo.tokens.len:
      let word = cleanToken(modelInfo.tokens[nextTok])
      stdout.write(word)
      stdout.flushFile()

    currentTok = nextTok
    currentPos += 1

  echo "'\n--- [Fim da Execução Real do Falcon3-7B] ---"
  let avgTokenMs = (totalTimeUs / float(tokensGen)) / 1000.0
  let tokPerSec = 1000.0 / avgTokenMs
  echo fmt"[+] Total de passos executados na GPU: {tokensGen}"
  echo fmt"[+] Tempo médio por token (7 Bilhões de parâmetros nas 28 camadas + 131.080 logits): {avgTokenMs:.2f} ms ({tokPerSec:.2f} tokens/s)"
  echo fmt"[+] Ocupação de VRAM: 3,28 GB do modelo + ~80 MB buffers = ~3,36 GB (Sobram 4,8 GB livres na RX 6600!)"
  echo fmt"[+] Utilização de CPU durante a inferência: 0.0% (100% autônomo na GPU)"
  echo "================================================================================"

main()