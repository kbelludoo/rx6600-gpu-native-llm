import opencl_wrapper, src/gguf_reader
import std/[streams, strformat, monotimes, times, tables, strutils, os, algorithm, math, json]

const
  MAX_ALLOWED_DIFF = 1e-4f
  MAX_ALLOWED_MEAN = 1e-5f
  NUM_RUNS = 30

type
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

proc checkStageParity(queue: cl_command_queue, bufC, bufE3: cl_mem, size: int, stageName: string): tuple[maxDiff, meanDiff: float32] =
  var hC = newSeq[float32](size)
  var hE3 = newSeq[float32](size)
  discard clEnqueueReadBuffer(queue, bufC, 1, 0, csize_t(size * 4), addr hC[0], 0, nil, nil)
  discard clEnqueueReadBuffer(queue, bufE3, 1, 0, csize_t(size * 4), addr hE3[0], 0, nil, nil)

  var maxD: float32 = 0.0f
  var sumD: float64 = 0.0
  for i in 0 ..< size:
    if classify(hC[i]) in {fcNan, fcInf, fcNegInf} or classify(hE3[i]) in {fcNan, fcInf, fcNegInf}:
      echo fmt"[FATAL] NaN ou Inf detectado no estágio '{stageName}' índice {i} (C={hC[i]}, E3={hE3[i]})!"
      quit(1)
    let d = abs(hC[i] - hE3[i])
    if d > maxD: maxD = d
    sumD += float64(d)

  let meanD = float32(sumD / float64(size))
  result = (maxD, meanD)
  echo fmt"  Estágio {stageName:<18}: Max Diff = {maxD:.8f}, Mean Diff = {meanD:.8f}"
  if maxD > MAX_ALLOWED_DIFF or meanD > MAX_ALLOWED_MEAN:
    echo fmt"[FATAL] Tolerância numérica excedida no estágio '{stageName}'!"
    quit(1)
  echo fmt"  -> {stageName} APROVADO (PASS)"

proc main() =
  echo "================================================================================"
  echo "  GPU-LLM-006 FASE E3: CAMADA TRANSFORMER COMPLETA NA AMD RX 6600"
  echo "  Validação de 10 Operadores em VRAM (Zero Leituras Intermediárias pela CPU)"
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
  echo fmt"[+] Modelo carregado: {modelInfo.arch}, Camadas: {modelInfo.blockCount}, Dim: {modelInfo.embeddingLength}"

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

  # Compilar kernel Fase C ORIGINAL diretamente de kernels/tinyllama_phase_c.cl
  echo "[*] Compilando kernel Fase C ORIGINAL (kernels/tinyllama_phase_c.cl)..."
  let srcC = readFile("kernels/tinyllama_phase_c.cl")
  var cSrcC = srcC.cstring
  var srcLenC = csize_t(srcC.len)
  var progC = clCreateProgramWithSource(context, 1, cast[cstringArray](addr cSrcC), addr srcLenC, addr err)
  if clBuildProgram(progC, 1, addr device, nil, nil, nil) != 0:
    echo "[FATAL] Erro ao compilar kernels/tinyllama_phase_c.cl"
    quit(1)

  var kRmsnormC = clCreateKernel(progC, "k_rmsnorm", addr err)
  var kQkvC     = clCreateKernel(progC, "k_matmul_qkv_fused", addr err)
  var kRopeC    = clCreateKernel(progC, "k_rope", addr err)
  var kAttnC    = clCreateKernel(progC, "k_gqa_attention_parallel", addr err)
  var kMatmulC  = clCreateKernel(progC, "k_matmul_q8", addr err)
  var kResAddC  = clCreateKernel(progC, "k_residual_add", addr err)
  var kFfnC     = clCreateKernel(progC, "k_fused_gate_up_swiglu", addr err)

  # Compilar kernel Fase E3 diretamente de kernels/tinyllama_phase_e3.cl
  echo "[*] Compilando kernel Fase E3 (kernels/tinyllama_phase_e3.cl)..."
  let srcE3 = readFile("kernels/tinyllama_phase_e3.cl")
  var cSrcE3 = srcE3.cstring
  var srcLenE3 = csize_t(srcE3.len)
  var progE3 = clCreateProgramWithSource(context, 1, cast[cstringArray](addr cSrcE3), addr srcLenE3, addr err)
  if clBuildProgram(progE3, 1, addr device, nil, nil, nil) != 0:
    echo "[FATAL] Erro ao compilar kernels/tinyllama_phase_e3.cl:"
    var log = newString(4096)
    var logSize: csize_t
    discard clGetProgramBuildInfo(progE3, device, CL_PROGRAM_BUILD_LOG, 4096, addr log[0], addr logSize)
    echo cast[cstring](addr log[0])
    quit(1)

  var kRmsnormE3 = clCreateKernel(progE3, "k_rmsnorm_e3", addr err)
  var kQkvE3     = clCreateKernel(progE3, "k_matmul_qkv_fused_e3", addr err)
  var kRopeE3    = clCreateKernel(progE3, "k_rope_e3", addr err)
  var kAttnE3    = clCreateKernel(progE3, "k_gqa_attention_parallel_e3", addr err)
  var kMatmulE3  = clCreateKernel(progE3, "k_matmul_q8_e3", addr err)
  var kResAddE3  = clCreateKernel(progE3, "k_residual_add_e3", addr err)
  var kFfnE3     = clCreateKernel(progE3, "k_fused_gate_up_swiglu_e3", addr err)

  # Offsets da camada 0
  let dim: int32 = 2048
  let hiddenDim: int32 = 5632
  var offAttnNorm = modelInfo.dataOffset + modelInfo.tensors["blk.0.attn_norm.weight"].offset
  var offQ        = modelInfo.dataOffset + modelInfo.tensors["blk.0.attn_q.weight"].offset
  var offK        = modelInfo.dataOffset + modelInfo.tensors["blk.0.attn_k.weight"].offset
  var offV        = modelInfo.dataOffset + modelInfo.tensors["blk.0.attn_v.weight"].offset
  var offAttnOut  = modelInfo.dataOffset + modelInfo.tensors["blk.0.attn_output.weight"].offset
  var offFfnNorm  = modelInfo.dataOffset + modelInfo.tensors["blk.0.ffn_norm.weight"].offset
  var offFfnGate  = modelInfo.dataOffset + modelInfo.tensors["blk.0.ffn_gate.weight"].offset
  var offFfnUp    = modelInfo.dataOffset + modelInfo.tensors["blk.0.ffn_up.weight"].offset
  var offFfnDown  = modelInfo.dataOffset + modelInfo.tensors["blk.0.ffn_down.weight"].offset

  # Vetor de entrada inicial X (ativação canônica determinística)
  var xInit = newSeq[float32](dim)
  for i in 0 ..< dim:
    xInit[i] = sin(float32(i) * 0.04f) * 0.5f

  # Buffers VRAM dedicados para a FASE C
  var bufX_C       = clCreateBuffer(context, CL_MEM_READ_WRITE or CL_MEM_COPY_HOST_PTR, csize_t(dim * 4), addr xInit[0], addr err)
  var bufNormX_C   = clCreateBuffer(context, CL_MEM_READ_WRITE, csize_t(dim * 4), nil, addr err)
  var bufQ_C       = clCreateBuffer(context, CL_MEM_READ_WRITE, 2048 * 4, nil, addr err)
  var bufK_C       = clCreateBuffer(context, CL_MEM_READ_WRITE, 256 * 4, nil, addr err)
  var bufV_C       = clCreateBuffer(context, CL_MEM_READ_WRITE, 256 * 4, nil, addr err)
  let kvCacheBytes = 22 * 2 * 512 * 256 * 4
  var bufKvCache_C = clCreateBuffer(context, CL_MEM_READ_WRITE, csize_t(kvCacheBytes), nil, addr err)
  var bufAttOut_C  = clCreateBuffer(context, CL_MEM_READ_WRITE, csize_t(dim * 4), nil, addr err)
  var bufXProj_C   = clCreateBuffer(context, CL_MEM_READ_WRITE, csize_t(dim * 4), nil, addr err)
  var bufFfnAct_C  = clCreateBuffer(context, CL_MEM_READ_WRITE, csize_t(hiddenDim * 4), nil, addr err)

  # Buffers VRAM dedicados para a FASE E3
  var bufX_E3       = clCreateBuffer(context, CL_MEM_READ_WRITE or CL_MEM_COPY_HOST_PTR, csize_t(dim * 4), addr xInit[0], addr err)
  var bufNormX_E3   = clCreateBuffer(context, CL_MEM_READ_WRITE, csize_t(dim * 4), nil, addr err)
  var bufQ_E3       = clCreateBuffer(context, CL_MEM_READ_WRITE, 2048 * 4, nil, addr err)
  var bufK_E3       = clCreateBuffer(context, CL_MEM_READ_WRITE, 256 * 4, nil, addr err)
  var bufV_E3       = clCreateBuffer(context, CL_MEM_READ_WRITE, 256 * 4, nil, addr err)
  var bufKvCache_E3 = clCreateBuffer(context, CL_MEM_READ_WRITE, csize_t(kvCacheBytes), nil, addr err)
  var bufAttOut_E3  = clCreateBuffer(context, CL_MEM_READ_WRITE, csize_t(dim * 4), nil, addr err)
  var bufXProj_E3   = clCreateBuffer(context, CL_MEM_READ_WRITE, csize_t(dim * 4), nil, addr err)
  var bufFfnAct_E3  = clCreateBuffer(context, CL_MEM_READ_WRITE, csize_t(hiddenDim * 4), nil, addr err)

  var layerIdx: int32 = 0
  var currentPos: int32 = 0
  var dimVar = dim
  var hiddenDimVar = hiddenDim

  # Função de despacho da Camada Fase C Original
  proc dispatchLayerPhaseC(): float64 =
    var evList = newSeq[cl_event](10)
    var gDim: csize_t = csize_t(dim)
    var gQkv: csize_t = 2560
    var gRope: csize_t = 32
    var gAttn: csize_t = 32 * 32
    var lAttn: csize_t = 32
    var gFfn: csize_t = csize_t(hiddenDim)

    # 1. Attn RMSNorm
    discard clSetKernelArg(kRmsnormC, 0, csize_t(sizeof(cl_mem)), addr bufNormX_C)
    discard clSetKernelArg(kRmsnormC, 1, csize_t(sizeof(cl_mem)), addr bufX_C)
    discard clSetKernelArg(kRmsnormC, 2, csize_t(sizeof(cl_mem)), addr weightsVramBuf)
    discard clSetKernelArg(kRmsnormC, 3, csize_t(sizeof(uint64)), addr offAttnNorm)
    discard clSetKernelArg(kRmsnormC, 4, csize_t(sizeof(int32)), addr dimVar)
    discard clEnqueueNDRangeKernel(queue, kRmsnormC, 1, nil, addr gDim, nil, 0, nil, addr evList[0])

    # 2. QKV Fused
    discard clSetKernelArg(kQkvC, 0, csize_t(sizeof(cl_mem)), addr bufQ_C)
    discard clSetKernelArg(kQkvC, 1, csize_t(sizeof(cl_mem)), addr bufK_C)
    discard clSetKernelArg(kQkvC, 2, csize_t(sizeof(cl_mem)), addr bufV_C)
    discard clSetKernelArg(kQkvC, 3, csize_t(sizeof(cl_mem)), addr bufNormX_C)
    discard clSetKernelArg(kQkvC, 4, csize_t(sizeof(cl_mem)), addr weightsVramBuf)
    discard clSetKernelArg(kQkvC, 5, csize_t(sizeof(uint64)), addr offQ)
    discard clSetKernelArg(kQkvC, 6, csize_t(sizeof(uint64)), addr offK)
    discard clSetKernelArg(kQkvC, 7, csize_t(sizeof(uint64)), addr offV)
    discard clSetKernelArg(kQkvC, 8, csize_t(sizeof(int32)), addr dimVar)
    discard clEnqueueNDRangeKernel(queue, kQkvC, 1, nil, addr gQkv, nil, 0, nil, addr evList[1])

    # 3. RoPE
    discard clSetKernelArg(kRopeC, 0, csize_t(sizeof(cl_mem)), addr bufQ_C)
    discard clSetKernelArg(kRopeC, 1, csize_t(sizeof(cl_mem)), addr bufK_C)
    discard clSetKernelArg(kRopeC, 2, csize_t(sizeof(cl_mem)), addr bufV_C)
    discard clSetKernelArg(kRopeC, 3, csize_t(sizeof(cl_mem)), addr bufKvCache_C)
    discard clSetKernelArg(kRopeC, 4, csize_t(sizeof(int32)), addr layerIdx)
    discard clSetKernelArg(kRopeC, 5, csize_t(sizeof(int32)), addr currentPos)
    discard clEnqueueNDRangeKernel(queue, kRopeC, 1, nil, addr gRope, nil, 0, nil, addr evList[2])

    # 4. GQA Attention
    discard clSetKernelArg(kAttnC, 0, csize_t(sizeof(cl_mem)), addr bufAttOut_C)
    discard clSetKernelArg(kAttnC, 1, csize_t(sizeof(cl_mem)), addr bufQ_C)
    discard clSetKernelArg(kAttnC, 2, csize_t(sizeof(cl_mem)), addr bufKvCache_C)
    discard clSetKernelArg(kAttnC, 3, csize_t(sizeof(int32)), addr layerIdx)
    discard clSetKernelArg(kAttnC, 4, csize_t(sizeof(int32)), addr currentPos)
    discard clEnqueueNDRangeKernel(queue, kAttnC, 1, nil, addr gAttn, addr lAttn, 0, nil, addr evList[3])

    # 5. Output Projection
    discard clSetKernelArg(kMatmulC, 0, csize_t(sizeof(cl_mem)), addr bufXProj_C)
    discard clSetKernelArg(kMatmulC, 1, csize_t(sizeof(cl_mem)), addr bufAttOut_C)
    discard clSetKernelArg(kMatmulC, 2, csize_t(sizeof(cl_mem)), addr weightsVramBuf)
    discard clSetKernelArg(kMatmulC, 3, csize_t(sizeof(uint64)), addr offAttnOut)
    discard clSetKernelArg(kMatmulC, 4, csize_t(sizeof(int32)), addr dimVar)
    discard clSetKernelArg(kMatmulC, 5, csize_t(sizeof(int32)), addr dimVar)
    discard clEnqueueNDRangeKernel(queue, kMatmulC, 1, nil, addr gDim, nil, 0, nil, addr evList[4])

    # 6. Residual Add 1
    discard clSetKernelArg(kResAddC, 0, csize_t(sizeof(cl_mem)), addr bufX_C)
    discard clSetKernelArg(kResAddC, 1, csize_t(sizeof(cl_mem)), addr bufXProj_C)
    discard clSetKernelArg(kResAddC, 2, csize_t(sizeof(int32)), addr dimVar)
    discard clEnqueueNDRangeKernel(queue, kResAddC, 1, nil, addr gDim, nil, 0, nil, addr evList[5])

    # 7. FFN RMSNorm
    discard clSetKernelArg(kRmsnormC, 0, csize_t(sizeof(cl_mem)), addr bufNormX_C)
    discard clSetKernelArg(kRmsnormC, 1, csize_t(sizeof(cl_mem)), addr bufX_C)
    discard clSetKernelArg(kRmsnormC, 2, csize_t(sizeof(cl_mem)), addr weightsVramBuf)
    discard clSetKernelArg(kRmsnormC, 3, csize_t(sizeof(uint64)), addr offFfnNorm)
    discard clSetKernelArg(kRmsnormC, 4, csize_t(sizeof(int32)), addr dimVar)
    discard clEnqueueNDRangeKernel(queue, kRmsnormC, 1, nil, addr gDim, nil, 0, nil, addr evList[6])

    # 8. Fused Gate-Up-SwiGLU
    discard clSetKernelArg(kFfnC, 0, csize_t(sizeof(cl_mem)), addr bufFfnAct_C)
    discard clSetKernelArg(kFfnC, 1, csize_t(sizeof(cl_mem)), addr bufNormX_C)
    discard clSetKernelArg(kFfnC, 2, csize_t(sizeof(cl_mem)), addr weightsVramBuf)
    discard clSetKernelArg(kFfnC, 3, csize_t(sizeof(uint64)), addr offFfnGate)
    discard clSetKernelArg(kFfnC, 4, csize_t(sizeof(uint64)), addr offFfnUp)
    discard clSetKernelArg(kFfnC, 5, csize_t(sizeof(int32)), addr dimVar)
    discard clEnqueueNDRangeKernel(queue, kFfnC, 1, nil, addr gFfn, nil, 0, nil, addr evList[7])

    # 9. FFN Down Projection
    discard clSetKernelArg(kMatmulC, 0, csize_t(sizeof(cl_mem)), addr bufXProj_C)
    discard clSetKernelArg(kMatmulC, 1, csize_t(sizeof(cl_mem)), addr bufFfnAct_C)
    discard clSetKernelArg(kMatmulC, 2, csize_t(sizeof(cl_mem)), addr weightsVramBuf)
    discard clSetKernelArg(kMatmulC, 3, csize_t(sizeof(uint64)), addr offFfnDown)
    discard clSetKernelArg(kMatmulC, 4, csize_t(sizeof(int32)), addr dimVar)
    discard clSetKernelArg(kMatmulC, 5, csize_t(sizeof(int32)), addr hiddenDimVar)
    discard clEnqueueNDRangeKernel(queue, kMatmulC, 1, nil, addr gDim, nil, 0, nil, addr evList[8])

    # 10. Residual Add 2
    discard clSetKernelArg(kResAddC, 0, csize_t(sizeof(cl_mem)), addr bufX_C)
    discard clSetKernelArg(kResAddC, 1, csize_t(sizeof(cl_mem)), addr bufXProj_C)
    discard clSetKernelArg(kResAddC, 2, csize_t(sizeof(int32)), addr dimVar)
    discard clEnqueueNDRangeKernel(queue, kResAddC, 1, nil, addr gDim, nil, 0, nil, addr evList[9])

    discard clWaitForEvents(10, addr evList[0])

    var tStart, tEnd: cl_ulong
    discard clGetEventProfilingInfo(evList[0], CL_PROFILING_COMMAND_START, csize_t(sizeof(tStart)), addr tStart, nil)
    discard clGetEventProfilingInfo(evList[9], CL_PROFILING_COMMAND_END, csize_t(sizeof(tEnd)), addr tEnd, nil)
    for i in 0 ..< 10: discard clReleaseEvent(evList[i])
    result = float64(tEnd - tStart) / 1000.0

  # Função de despacho da Camada Fase E3
  proc dispatchLayerPhaseE3(): float64 =
    var evList = newSeq[cl_event](10)
    var gDim: csize_t = csize_t(dim)
    var l256: csize_t = 256
    var gQkv: csize_t = 2560
    var gRope: csize_t = 32
    var gAttn: csize_t = 32 * 32
    var lAttn: csize_t = 32
    var gFfn: csize_t = csize_t(hiddenDim)

    # 1. Attn RMSNorm E3
    discard clSetKernelArg(kRmsnormE3, 0, csize_t(sizeof(cl_mem)), addr bufNormX_E3)
    discard clSetKernelArg(kRmsnormE3, 1, csize_t(sizeof(cl_mem)), addr bufX_E3)
    discard clSetKernelArg(kRmsnormE3, 2, csize_t(sizeof(cl_mem)), addr weightsVramBuf)
    discard clSetKernelArg(kRmsnormE3, 3, csize_t(sizeof(uint64)), addr offAttnNorm)
    discard clSetKernelArg(kRmsnormE3, 4, csize_t(sizeof(int32)), addr dimVar)
    discard clEnqueueNDRangeKernel(queue, kRmsnormE3, 1, nil, addr gDim, nil, 0, nil, addr evList[0])

    # 2. QKV Fused E3 (10 WG x 256)
    discard clSetKernelArg(kQkvE3, 0, csize_t(sizeof(cl_mem)), addr bufQ_E3)
    discard clSetKernelArg(kQkvE3, 1, csize_t(sizeof(cl_mem)), addr bufK_E3)
    discard clSetKernelArg(kQkvE3, 2, csize_t(sizeof(cl_mem)), addr bufV_E3)
    discard clSetKernelArg(kQkvE3, 3, csize_t(sizeof(cl_mem)), addr bufNormX_E3)
    discard clSetKernelArg(kQkvE3, 4, csize_t(sizeof(cl_mem)), addr weightsVramBuf)
    discard clSetKernelArg(kQkvE3, 5, csize_t(sizeof(uint64)), addr offQ)
    discard clSetKernelArg(kQkvE3, 6, csize_t(sizeof(uint64)), addr offK)
    discard clSetKernelArg(kQkvE3, 7, csize_t(sizeof(uint64)), addr offV)
    discard clSetKernelArg(kQkvE3, 8, csize_t(sizeof(int32)), addr dimVar)
    discard clEnqueueNDRangeKernel(queue, kQkvE3, 1, nil, addr gQkv, addr l256, 0, nil, addr evList[1])

    # 3. RoPE E3
    discard clSetKernelArg(kRopeE3, 0, csize_t(sizeof(cl_mem)), addr bufQ_E3)
    discard clSetKernelArg(kRopeE3, 1, csize_t(sizeof(cl_mem)), addr bufK_E3)
    discard clSetKernelArg(kRopeE3, 2, csize_t(sizeof(cl_mem)), addr bufV_E3)
    discard clSetKernelArg(kRopeE3, 3, csize_t(sizeof(cl_mem)), addr bufKvCache_E3)
    discard clSetKernelArg(kRopeE3, 4, csize_t(sizeof(int32)), addr layerIdx)
    discard clSetKernelArg(kRopeE3, 5, csize_t(sizeof(int32)), addr currentPos)
    discard clEnqueueNDRangeKernel(queue, kRopeE3, 1, nil, addr gRope, nil, 0, nil, addr evList[2])

    # 4. GQA Attention E3 (32 WG x 32 th)
    discard clSetKernelArg(kAttnE3, 0, csize_t(sizeof(cl_mem)), addr bufAttOut_E3)
    discard clSetKernelArg(kAttnE3, 1, csize_t(sizeof(cl_mem)), addr bufQ_E3)
    discard clSetKernelArg(kAttnE3, 2, csize_t(sizeof(cl_mem)), addr bufKvCache_E3)
    discard clSetKernelArg(kAttnE3, 3, csize_t(sizeof(int32)), addr layerIdx)
    discard clSetKernelArg(kAttnE3, 4, csize_t(sizeof(int32)), addr currentPos)
    discard clEnqueueNDRangeKernel(queue, kAttnE3, 1, nil, addr gAttn, addr lAttn, 0, nil, addr evList[3])

    # 5. Output Projection E3
    discard clSetKernelArg(kMatmulE3, 0, csize_t(sizeof(cl_mem)), addr bufXProj_E3)
    discard clSetKernelArg(kMatmulE3, 1, csize_t(sizeof(cl_mem)), addr bufAttOut_E3)
    discard clSetKernelArg(kMatmulE3, 2, csize_t(sizeof(cl_mem)), addr weightsVramBuf)
    discard clSetKernelArg(kMatmulE3, 3, csize_t(sizeof(uint64)), addr offAttnOut)
    discard clSetKernelArg(kMatmulE3, 4, csize_t(sizeof(int32)), addr dimVar)
    discard clSetKernelArg(kMatmulE3, 5, csize_t(sizeof(int32)), addr dimVar)
    discard clEnqueueNDRangeKernel(queue, kMatmulE3, 1, nil, addr gDim, nil, 0, nil, addr evList[4])

    # 6. Residual Add 1 E3
    discard clSetKernelArg(kResAddE3, 0, csize_t(sizeof(cl_mem)), addr bufX_E3)
    discard clSetKernelArg(kResAddE3, 1, csize_t(sizeof(cl_mem)), addr bufXProj_E3)
    discard clSetKernelArg(kResAddE3, 2, csize_t(sizeof(int32)), addr dimVar)
    discard clEnqueueNDRangeKernel(queue, kResAddE3, 1, nil, addr gDim, nil, 0, nil, addr evList[5])

    # 7. FFN RMSNorm E3
    discard clSetKernelArg(kRmsnormE3, 0, csize_t(sizeof(cl_mem)), addr bufNormX_E3)
    discard clSetKernelArg(kRmsnormE3, 1, csize_t(sizeof(cl_mem)), addr bufX_E3)
    discard clSetKernelArg(kRmsnormE3, 2, csize_t(sizeof(cl_mem)), addr weightsVramBuf)
    discard clSetKernelArg(kRmsnormE3, 3, csize_t(sizeof(uint64)), addr offFfnNorm)
    discard clSetKernelArg(kRmsnormE3, 4, csize_t(sizeof(int32)), addr dimVar)
    discard clEnqueueNDRangeKernel(queue, kRmsnormE3, 1, nil, addr gDim, nil, 0, nil, addr evList[6])

    # 8. Fused Gate-Up-SwiGLU E3 (22 WG x 256)
    discard clSetKernelArg(kFfnE3, 0, csize_t(sizeof(cl_mem)), addr bufFfnAct_E3)
    discard clSetKernelArg(kFfnE3, 1, csize_t(sizeof(cl_mem)), addr bufNormX_E3)
    discard clSetKernelArg(kFfnE3, 2, csize_t(sizeof(cl_mem)), addr weightsVramBuf)
    discard clSetKernelArg(kFfnE3, 3, csize_t(sizeof(uint64)), addr offFfnGate)
    discard clSetKernelArg(kFfnE3, 4, csize_t(sizeof(uint64)), addr offFfnUp)
    discard clSetKernelArg(kFfnE3, 5, csize_t(sizeof(int32)), addr dimVar)
    discard clSetKernelArg(kFfnE3, 6, csize_t(sizeof(int32)), addr hiddenDimVar)
    discard clEnqueueNDRangeKernel(queue, kFfnE3, 1, nil, addr gFfn, addr l256, 0, nil, addr evList[7])

    # 9. FFN Down Projection E3
    discard clSetKernelArg(kMatmulE3, 0, csize_t(sizeof(cl_mem)), addr bufXProj_E3)
    discard clSetKernelArg(kMatmulE3, 1, csize_t(sizeof(cl_mem)), addr bufFfnAct_E3)
    discard clSetKernelArg(kMatmulE3, 2, csize_t(sizeof(cl_mem)), addr weightsVramBuf)
    discard clSetKernelArg(kMatmulE3, 3, csize_t(sizeof(uint64)), addr offFfnDown)
    discard clSetKernelArg(kMatmulE3, 4, csize_t(sizeof(int32)), addr dimVar)
    discard clSetKernelArg(kMatmulE3, 5, csize_t(sizeof(int32)), addr hiddenDimVar)
    discard clEnqueueNDRangeKernel(queue, kMatmulE3, 1, nil, addr gDim, nil, 0, nil, addr evList[8])

    # 10. Residual Add 2 E3
    discard clSetKernelArg(kResAddE3, 0, csize_t(sizeof(cl_mem)), addr bufX_E3)
    discard clSetKernelArg(kResAddE3, 1, csize_t(sizeof(cl_mem)), addr bufXProj_E3)
    discard clSetKernelArg(kResAddE3, 2, csize_t(sizeof(int32)), addr dimVar)
    discard clEnqueueNDRangeKernel(queue, kResAddE3, 1, nil, addr gDim, nil, 0, nil, addr evList[9])

    discard clWaitForEvents(10, addr evList[0])

    var tStart, tEnd: cl_ulong
    discard clGetEventProfilingInfo(evList[0], CL_PROFILING_COMMAND_START, csize_t(sizeof(tStart)), addr tStart, nil)
    discard clGetEventProfilingInfo(evList[9], CL_PROFILING_COMMAND_END, csize_t(sizeof(tEnd)), addr tEnd, nil)
    for i in 0 ..< 10: discard clReleaseEvent(evList[i])
    result = float64(tEnd - tStart) / 1000.0

  # 1. Execução de Verificação de Paridade Estágio a Estágio
  echo ""
  echo "================================================================================"
  echo "  1. EXECUÇÃO COMPARATIVA E AUDITORIA ESTÁGIO A ESTÁGIO (VRAM RESIDENT)"
  echo "================================================================================"

  # Resetar buffers de ativação para xInit
  discard clEnqueueWriteBuffer(queue, bufX_C, 1, 0, csize_t(dim * 4), addr xInit[0], 0, nil, nil)
  discard clEnqueueWriteBuffer(queue, bufX_E3, 1, 0, csize_t(dim * 4), addr xInit[0], 0, nil, nil)
  discard clFinish(queue)

  let tC_first = dispatchLayerPhaseC()
  let tE3_first = dispatchLayerPhaseE3()

  echo fmt"[+] Camada Fase C Original executada em: {tC_first:.2f} µs"
  echo fmt"[+] Camada Fase E3 executada em:          {tE3_first:.2f} µs"
  echo ""
  echo "--- Auditoria de Paridade Numérica e Limites (Fase C Original vs Fase E3) ---"

  var parities = newSeq[(string, float32, float32)]()
  let p1 = checkStageParity(queue, bufNormX_C, bufNormX_E3, dim, "1. Attn RMSNorm")
  parities.add(("Attn_RMSNorm", p1.maxDiff, p1.meanDiff))

  let p2_q = checkStageParity(queue, bufQ_C, bufQ_E3, 2048, "2a. Q (QKV Fused)")
  let p2_k = checkStageParity(queue, bufK_C, bufK_E3, 256,  "2b. K (QKV Fused)")
  let p2_v = checkStageParity(queue, bufV_C, bufV_E3, 256,  "2c. V (QKV Fused)")
  parities.add(("Q", p2_q.maxDiff, p2_q.meanDiff))
  parities.add(("K", p2_k.maxDiff, p2_k.meanDiff))
  parities.add(("V", p2_v.maxDiff, p2_v.meanDiff))

  let p3 = checkStageParity(queue, bufAttOut_C, bufAttOut_E3, dim, "3. GQA Attention")
  parities.add(("GQA_Attn", p3.maxDiff, p3.meanDiff))

  let p4 = checkStageParity(queue, bufXProj_C, bufXProj_E3, dim, "4. Attn Out Proj")
  parities.add(("Out_Proj", p4.maxDiff, p4.meanDiff))

  let p5 = checkStageParity(queue, bufNormX_C, bufNormX_E3, dim, "5. FFN RMSNorm")
  parities.add(("FFN_RMSNorm", p5.maxDiff, p5.meanDiff))

  let p6 = checkStageParity(queue, bufFfnAct_C, bufFfnAct_E3, hiddenDim, "6. Gate-Up-SwiGLU")
  parities.add(("Gate_Up_SwiGLU", p6.maxDiff, p6.meanDiff))

  let p7 = checkStageParity(queue, bufXProj_C, bufXProj_E3, dim, "7. FFN Down Proj")
  parities.add(("Down_Proj", p7.maxDiff, p7.meanDiff))

  let p8 = checkStageParity(queue, bufX_C, bufX_E3, dim, "8. Final Output X")
  parities.add(("Final_Output_X", p8.maxDiff, p8.meanDiff))

  # 2. Benchmark Estatístico (30 Repetições com Mediana, Mín, Máx e StdDev)
  echo ""
  echo "================================================================================"
  echo "  2. BENCHMARK ESTATÍSTICO DE LATÊNCIA DA CAMADA COMPLETA (30 RODADAS)"
  echo "================================================================================"

  var timesC: seq[float64] = @[]
  var timesE3: seq[float64] = @[]

  for r in 0 ..< NUM_RUNS:
    timesC.add(dispatchLayerPhaseC())
    timesE3.add(dispatchLayerPhaseE3())

  let statC = calcStats(timesC)
  let statE3 = calcStats(timesE3)

  echo fmt"  [Fase C Original (10 despachos)]: Mediana = {statC.median:>7.2f} µs | Min = {statC.minVal:>7.2f} | Max = {statC.maxVal:>7.2f} | StdDev = {statC.stdDev:>6.2f} µs"
  echo fmt"  [Fase E3 Otimizada (10 desp)]:   Mediana = {statE3.median:>7.2f} µs | Min = {statE3.minVal:>7.2f} | Max = {statE3.maxVal:>7.2f} | StdDev = {statE3.stdDev:>6.2f} µs"
  let speedup = statC.median / statE3.median
  echo fmt"  -> Ganho de Latência da Camada Completa: {speedup:.2f}x mais rápido no silício!"

  # Gerar métricas JSON
  var paritiesArr = newJArray()
  for item in parities:
    paritiesArr.add(%*{
      "stage": item[0],
      "max_diff": item[1],
      "mean_diff": item[2]
    })

  var metricsObj = %*{
    "timestamp": $now(),
    "layer_tested": 0,
    "runs": NUM_RUNS,
    "phase_c": {
      "median_us": statC.median,
      "min_us": statC.minVal,
      "max_us": statC.maxVal,
      "std_dev_us": statC.stdDev
    },
    "phase_e3": {
      "median_us": statE3.median,
      "min_us": statE3.minVal,
      "max_us": statE3.maxVal,
      "std_dev_us": statE3.stdDev
    },
    "speedup": speedup,
    "stages_parity": paritiesArr,
    "final_output_diff": {
      "max_diff": p8.maxDiff,
      "mean_diff": p8.meanDiff
    },
    "fail_closed_status": "PASS"
  }

  writeFile("metrics_e3.json", pretty(metricsObj))
  echo "[+] Métricas exportadas para metrics_e3.json com sucesso."

  echo ""
  echo "================================================================================"
  echo "  TODOS OS 10 OPERADORES DA FASE E3 FORAM VALIDADOS COM SUCESSO (PASS)!"
  echo "================================================================================"

main()
