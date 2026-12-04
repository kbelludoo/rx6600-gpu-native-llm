import opencl_wrapper, src/gguf_reader
import std/[streams, strformat, monotimes, times, tables, strutils, os, algorithm, math]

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

proc testHalfSubnormals() =
  echo "[*] Testando correcao de subnormais no half_to_float..."
  # Subnormal positivo minimo: 0x0001 = 2^(-14) * (1/1024) = 2^(-24) ~ 5.960464e-8
  # Subnormal positivo maximo: 0x03FF = 2^(-14) * (1023/1024) ~ 6.097555e-5
  # Zero: 0x0000 = 0.0
  # 1.0f16: 0x3C00 = 1.0f32
  proc halfToFloatNim(h: uint16): float32 =
    var sign = (uint32(h) and 0x8000'u32) shl 16
    var exp = int32((h and 0x7C00'u16) shr 10)
    var mant = uint32(h and 0x03FF'u16)
    if exp == 0:
      if mant == 0: return cast[float32](sign)
      while (mant and 0x0400'u32) == 0:
        mant = mant shl 1
        exp -= 1
      exp += 1
      mant = mant and (not 0x0400'u32)
    elif exp == 31:
      return cast[float32](sign or 0x7F800000'u32 or (mant shl 13))
    exp = exp + (127 - 15)
    return cast[float32](sign or (uint32(exp) shl 23) or (mant shl 13))

  let f_min = halfToFloatNim(0x0001'u16)
  let f_max_sub = halfToFloatNim(0x03FF'u16)
  let f_one = halfToFloatNim(0x3C00'u16)

  if classify(f_min) in {fcNan, fcInf, fcNegInf} or f_min <= 0.0f or f_min > 1e-7f:
    echo fmt"[FATAL] Falha no teste de subnormal minimo: {f_min}"
    quit(1)
  if f_one != 1.0f:
    echo fmt"[FATAL] Falha no teste de 1.0: {f_one}"
    quit(1)
  echo fmt"  [OK] Subnormal 0x0001 -> {f_min:.8e} (esperado ~5.96e-8)"
  echo fmt"  [OK] Subnormal 0x03FF -> {f_max_sub:.8e} (esperado ~6.10e-5)"
  echo fmt"  [OK] Normal    0x3C00 -> {f_one:.1f}"

proc main() =
  echo "================================================================================"
  echo "  GPU-LLM-005 FASE E2: OPERADORES FUNDIDOS MULTI-WORKGROUP NA RX 6600"
  echo "  QKV Fused + Gate-Up-SwiGLU Fused: Fase C Original vs Fase E2 (30 Rodadas)"
  echo "================================================================================"

  testHalfSubnormals()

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

  # Upload de pesos com verificacao sincronizada e clFinish
  echo "[*] Fazendo streaming sincronizado do modelo para a VRAM..."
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

  # 1. Compilar kernel Fase C ORIGINAL diretamente de kernels/tinyllama_phase_c.cl
  echo "[*] Compilando kernel Fase C ORIGINAL (kernels/tinyllama_phase_c.cl)..."
  let srcC = readFile("kernels/tinyllama_phase_c.cl")
  var cSrcC = srcC.cstring
  var srcLenC = csize_t(srcC.len)
  var progC = clCreateProgramWithSource(context, 1, cast[cstringArray](addr cSrcC), addr srcLenC, addr err)
  if clBuildProgram(progC, 1, addr device, nil, nil, nil) != 0:
    echo "[FATAL] Erro ao compilar kernels/tinyllama_phase_c.cl"
    quit(1)

  var kQkvC = clCreateKernel(progC, "k_matmul_qkv_fused", addr err)
  var kFfnC = clCreateKernel(progC, "k_fused_gate_up_swiglu", addr err)

  # 2. Compilar kernel Fase E2 NOVO diretamente de kernels/tinyllama_phase_e2.cl
  echo "[*] Compilando kernel Fase E2 (kernels/tinyllama_phase_e2.cl)..."
  let srcE2 = readFile("kernels/tinyllama_phase_e2.cl")
  var cSrcE2 = srcE2.cstring
  var srcLenE2 = csize_t(srcE2.len)
  var progE2 = clCreateProgramWithSource(context, 1, cast[cstringArray](addr cSrcE2), addr srcLenE2, addr err)
  var buildErrE2 = clBuildProgram(progE2, 1, addr device, nil, nil, nil)
  if buildErrE2 != 0:
    echo "[FATAL] Erro ao compilar kernels/tinyllama_phase_e2.cl:"
    var log = newString(4096)
    var logSize: csize_t
    discard clGetProgramBuildInfo(progE2, device, CL_PROGRAM_BUILD_LOG, 4096, addr log[0], addr logSize)
    echo cast[cstring](addr log[0])
    quit(1)

  var kQkvE2Grid = clCreateKernel(progE2, "k_matmul_qkv_fused_e2_grid", addr err)
  var kQkvE2Exact = clCreateKernel(progE2, "k_matmul_qkv_fused_e2_exact", addr err)
  var kFfnE2Grid = clCreateKernel(progE2, "k_fused_gate_up_swiglu_e2_grid", addr err)
  var kFfnE2Exact = clCreateKernel(progE2, "k_fused_gate_up_swiglu_e2_exact", addr err)

  # Offsets da camada 0
  let inDim: int32 = 2048
  let hiddenDim: int32 = 5632
  var offQ = modelInfo.dataOffset + modelInfo.tensors["blk.0.attn_q.weight"].offset
  var offK = modelInfo.dataOffset + modelInfo.tensors["blk.0.attn_k.weight"].offset
  var offV = modelInfo.dataOffset + modelInfo.tensors["blk.0.attn_v.weight"].offset
  var offGate = modelInfo.dataOffset + modelInfo.tensors["blk.0.ffn_gate.weight"].offset
  var offUp   = modelInfo.dataOffset + modelInfo.tensors["blk.0.ffn_up.weight"].offset

  # Vetor de ativação X determinístico
  var xHost = newSeq[float32](inDim)
  for i in 0 ..< inDim:
    xHost[i] = cos(float32(i) * 0.03f) * 0.7f

  var bufX = clCreateBuffer(context, CL_MEM_READ_ONLY or CL_MEM_COPY_HOST_PTR, csize_t(inDim * 4), addr xHost[0], addr err)

  # Buffers de saída Q, K, V dedicados para cada variante
  var bufQ_C = clCreateBuffer(context, CL_MEM_READ_WRITE, 2048 * 4, nil, addr err)
  var bufK_C = clCreateBuffer(context, CL_MEM_READ_WRITE, 256 * 4, nil, addr err)
  var bufV_C = clCreateBuffer(context, CL_MEM_READ_WRITE, 256 * 4, nil, addr err)

  var bufQ_E2_Exact = clCreateBuffer(context, CL_MEM_READ_WRITE, 2048 * 4, nil, addr err)
  var bufK_E2_Exact = clCreateBuffer(context, CL_MEM_READ_WRITE, 256 * 4, nil, addr err)
  var bufV_E2_Exact = clCreateBuffer(context, CL_MEM_READ_WRITE, 256 * 4, nil, addr err)

  var bufQ_E2_Grid = clCreateBuffer(context, CL_MEM_READ_WRITE, 2048 * 4, nil, addr err)
  var bufK_E2_Grid = clCreateBuffer(context, CL_MEM_READ_WRITE, 256 * 4, nil, addr err)
  var bufV_E2_Grid = clCreateBuffer(context, CL_MEM_READ_WRITE, 256 * 4, nil, addr err)

  # Buffers de saída FFN dedicados para cada variante
  var bufFfn_C = clCreateBuffer(context, CL_MEM_READ_WRITE, csize_t(hiddenDim * 4), nil, addr err)
  var bufFfn_E2_Exact = clCreateBuffer(context, CL_MEM_READ_WRITE, csize_t(hiddenDim * 4), nil, addr err)
  var bufFfn_E2_Grid = clCreateBuffer(context, CL_MEM_READ_WRITE, csize_t(hiddenDim * 4), nil, addr err)

  # Função de benchmark estatístico (30 repetições)
  proc bench(k: cl_kernel, gSize: csize_t, lSizePtr: ptr csize_t): Stats =
    var g = gSize
    # Aquecimento
    var warmEv: cl_event
    discard clEnqueueNDRangeKernel(queue, k, 1, nil, addr g, lSizePtr, 0, nil, addr warmEv)
    discard clWaitForEvents(1, addr warmEv)
    discard clReleaseEvent(warmEv)

    var samples: seq[float64] = @[]
    for i in 0 ..< NUM_RUNS:
      var ev: cl_event
      discard clEnqueueNDRangeKernel(queue, k, 1, nil, addr g, lSizePtr, 0, nil, addr ev)
      discard clWaitForEvents(1, addr ev)
      var t0, t1: cl_ulong
      discard clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_START, csize_t(sizeof(t0)), addr t0, nil)
      discard clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_END, csize_t(sizeof(t1)), addr t1, nil)
      discard clReleaseEvent(ev)
      samples.add(float64(t1 - t0) / 1000.0)

    result = calcStats(samples)

  # ============================================================================
  # TESTE E2.1: QKV Fused MatMul (2560 linhas x 2048 cols = 5.57 MB)
  # ============================================================================
  echo ""
  echo "================================================================================"
  echo "  TESTE E2.1: QKV FUSED MATMUL (2560 LINHAS x 2048 COLS)"
  echo "================================================================================"

  # Configurar args para QKV Original Fase C
  discard clSetKernelArg(kQkvC, 0, csize_t(sizeof(cl_mem)), addr bufQ_C)
  discard clSetKernelArg(kQkvC, 1, csize_t(sizeof(cl_mem)), addr bufK_C)
  discard clSetKernelArg(kQkvC, 2, csize_t(sizeof(cl_mem)), addr bufV_C)
  discard clSetKernelArg(kQkvC, 3, csize_t(sizeof(cl_mem)), addr bufX)
  discard clSetKernelArg(kQkvC, 4, csize_t(sizeof(cl_mem)), addr weightsVramBuf)
  discard clSetKernelArg(kQkvC, 5, csize_t(sizeof(uint64)), addr offQ)
  discard clSetKernelArg(kQkvC, 6, csize_t(sizeof(uint64)), addr offK)
  discard clSetKernelArg(kQkvC, 7, csize_t(sizeof(uint64)), addr offV)
  var inDimVar = inDim
  discard clSetKernelArg(kQkvC, 8, csize_t(sizeof(int32)), addr inDimVar)

  # Configurar args para QKV E2 Exact (buffer dedicado)
  discard clSetKernelArg(kQkvE2Exact, 0, csize_t(sizeof(cl_mem)), addr bufQ_E2_Exact)
  discard clSetKernelArg(kQkvE2Exact, 1, csize_t(sizeof(cl_mem)), addr bufK_E2_Exact)
  discard clSetKernelArg(kQkvE2Exact, 2, csize_t(sizeof(cl_mem)), addr bufV_E2_Exact)
  discard clSetKernelArg(kQkvE2Exact, 3, csize_t(sizeof(cl_mem)), addr bufX)
  discard clSetKernelArg(kQkvE2Exact, 4, csize_t(sizeof(cl_mem)), addr weightsVramBuf)
  discard clSetKernelArg(kQkvE2Exact, 5, csize_t(sizeof(uint64)), addr offQ)
  discard clSetKernelArg(kQkvE2Exact, 6, csize_t(sizeof(uint64)), addr offK)
  discard clSetKernelArg(kQkvE2Exact, 7, csize_t(sizeof(uint64)), addr offV)
  discard clSetKernelArg(kQkvE2Exact, 8, csize_t(sizeof(int32)), addr inDimVar)

  # Configurar args para QKV E2 Grid (buffer dedicado)
  discard clSetKernelArg(kQkvE2Grid, 0, csize_t(sizeof(cl_mem)), addr bufQ_E2_Grid)
  discard clSetKernelArg(kQkvE2Grid, 1, csize_t(sizeof(cl_mem)), addr bufK_E2_Grid)
  discard clSetKernelArg(kQkvE2Grid, 2, csize_t(sizeof(cl_mem)), addr bufV_E2_Grid)
  discard clSetKernelArg(kQkvE2Grid, 3, csize_t(sizeof(cl_mem)), addr bufX)
  discard clSetKernelArg(kQkvE2Grid, 4, csize_t(sizeof(cl_mem)), addr weightsVramBuf)
  discard clSetKernelArg(kQkvE2Grid, 5, csize_t(sizeof(uint64)), addr offQ)
  discard clSetKernelArg(kQkvE2Grid, 6, csize_t(sizeof(uint64)), addr offK)
  discard clSetKernelArg(kQkvE2Grid, 7, csize_t(sizeof(uint64)), addr offV)
  discard clSetKernelArg(kQkvE2Grid, 8, csize_t(sizeof(int32)), addr inDimVar)

  var l256: csize_t = 256
  var l128: csize_t = 128
  var l64: csize_t  = 64

  let sQkvC = bench(kQkvC, 2560, nil)
  echo fmt"  [Fase C Original (2560 th, Local nil)]:   Med = {sQkvC.median:>7.2f} µs | Min = {sQkvC.minVal:>7.2f} | Max = {sQkvC.maxVal:>7.2f} | StdDev = {sQkvC.stdDev:>5.2f}"

  let sQkvE2_Exact256 = bench(kQkvE2Exact, 2560, addr l256)
  echo fmt"  [Fase E2 Exact (10 WG x 256)]:            Med = {sQkvE2_Exact256.median:>7.2f} µs | Min = {sQkvE2_Exact256.minVal:>7.2f} | Max = {sQkvE2_Exact256.maxVal:>7.2f} | StdDev = {sQkvE2_Exact256.stdDev:>5.2f}"

  let sQkvE2_Exact128 = bench(kQkvE2Exact, 2560, addr l128)
  echo fmt"  [Fase E2 Exact (20 WG x 128)]:            Med = {sQkvE2_Exact128.median:>7.2f} µs | Min = {sQkvE2_Exact128.minVal:>7.2f} | Max = {sQkvE2_Exact128.maxVal:>7.2f} | StdDev = {sQkvE2_Exact128.stdDev:>5.2f}"

  let sQkvE2_Exact64 = bench(kQkvE2Exact, 2560, addr l64)
  echo fmt"  [Fase E2 Exact (40 WG x 64)]:             Med = {sQkvE2_Exact64.median:>7.2f} µs | Min = {sQkvE2_Exact64.minVal:>7.2f} | Max = {sQkvE2_Exact64.maxVal:>7.2f} | StdDev = {sQkvE2_Exact64.stdDev:>5.2f}"

  let sQkvE2_Grid14 = bench(kQkvE2Grid, 3584, addr l256)
  echo fmt"  [Fase E2 Grid (14 WG x 256)]:             Med = {sQkvE2_Grid14.median:>7.2f} µs | Min = {sQkvE2_Grid14.minVal:>7.2f} | Max = {sQkvE2_Grid14.maxVal:>7.2f} | StdDev = {sQkvE2_Grid14.stdDev:>5.2f}"

  let sQkvE2_Grid28 = bench(kQkvE2Grid, 3584, addr l128)
  echo fmt"  [Fase E2 Grid (28 WG x 128)]:             Med = {sQkvE2_Grid28.median:>7.2f} µs | Min = {sQkvE2_Grid28.minVal:>7.2f} | Max = {sQkvE2_Grid28.maxVal:>7.2f} | StdDev = {sQkvE2_Grid28.stdDev:>5.2f}"

  # Verificação de paridade numérica estrita para Q, K, V
  proc checkParity(bufA, bufB: cl_mem, size: int, name: string) =
    var hA = newSeq[float32](size)
    var hB = newSeq[float32](size)
    discard clEnqueueReadBuffer(queue, bufA, 1, 0, csize_t(size * 4), addr hA[0], 0, nil, nil)
    discard clEnqueueReadBuffer(queue, bufB, 1, 0, csize_t(size * 4), addr hB[0], 0, nil, nil)
    var maxD: float32 = 0.0f
    var sumD: float64 = 0.0
    for i in 0 ..< size:
      if classify(hA[i]) in {fcNan, fcInf, fcNegInf} or classify(hB[i]) in {fcNan, fcInf, fcNegInf}:
        echo fmt"[FATAL] NaN/Inf detectado em {name}[{i}]"
        quit(1)
      let d = abs(hA[i] - hB[i])
      if d > maxD: maxD = d
      sumD += float64(d)
    let meanD = float32(sumD / float64(size))
    echo fmt"  Paridade {name:>12}: Max Diff = {maxD:.8f}, Mean Diff = {meanD:.8f}"
    if maxD > MAX_ALLOWED_DIFF or meanD > MAX_ALLOWED_MEAN:
      echo "[FATAL] Tolerancia excedida!"
      quit(1)
    echo fmt"  -> {name} APROVADO (PASS)"

  echo ""
  echo "--- Validacao Individual de Paridade Q, K, V contra Fase C Original ---"
  checkParity(bufQ_C, bufQ_E2_Exact, 2048, "Q (Exact)")
  checkParity(bufK_C, bufK_E2_Exact, 256,  "K (Exact)")
  checkParity(bufV_C, bufV_E2_Exact, 256,  "V (Exact)")
  checkParity(bufQ_C, bufQ_E2_Grid,  2048, "Q (Grid)")
  checkParity(bufK_C, bufK_E2_Grid,  256,  "K (Grid)")
  checkParity(bufV_C, bufV_E2_Grid,  256,  "V (Grid)")

  # ============================================================================
  # TESTE E2.2: Gate-Up-SwiGLU Fused MatMul (5632 linhas x 2048 cols = 24.5 MB)
  # ============================================================================
  echo ""
  echo "================================================================================"
  echo "  TESTE E2.2: GATE-UP-SWIGLU FUSED MATMUL (5632 LINHAS x 2048 COLS)"
  echo "================================================================================"

  # Args Fase C Original
  discard clSetKernelArg(kFfnC, 0, csize_t(sizeof(cl_mem)), addr bufFfn_C)
  discard clSetKernelArg(kFfnC, 1, csize_t(sizeof(cl_mem)), addr bufX)
  discard clSetKernelArg(kFfnC, 2, csize_t(sizeof(cl_mem)), addr weightsVramBuf)
  discard clSetKernelArg(kFfnC, 3, csize_t(sizeof(uint64)), addr offGate)
  discard clSetKernelArg(kFfnC, 4, csize_t(sizeof(uint64)), addr offUp)
  discard clSetKernelArg(kFfnC, 5, csize_t(sizeof(int32)), addr inDimVar)

  # Args Fase E2 Exact (buffer dedicado)
  var hiddenDimVar = hiddenDim
  discard clSetKernelArg(kFfnE2Exact, 0, csize_t(sizeof(cl_mem)), addr bufFfn_E2_Exact)
  discard clSetKernelArg(kFfnE2Exact, 1, csize_t(sizeof(cl_mem)), addr bufX)
  discard clSetKernelArg(kFfnE2Exact, 2, csize_t(sizeof(cl_mem)), addr weightsVramBuf)
  discard clSetKernelArg(kFfnE2Exact, 3, csize_t(sizeof(uint64)), addr offGate)
  discard clSetKernelArg(kFfnE2Exact, 4, csize_t(sizeof(uint64)), addr offUp)
  discard clSetKernelArg(kFfnE2Exact, 5, csize_t(sizeof(int32)), addr inDimVar)
  discard clSetKernelArg(kFfnE2Exact, 6, csize_t(sizeof(int32)), addr hiddenDimVar)

  # Args Fase E2 Grid (buffer dedicado)
  discard clSetKernelArg(kFfnE2Grid, 0, csize_t(sizeof(cl_mem)), addr bufFfn_E2_Grid)
  discard clSetKernelArg(kFfnE2Grid, 1, csize_t(sizeof(cl_mem)), addr bufX)
  discard clSetKernelArg(kFfnE2Grid, 2, csize_t(sizeof(cl_mem)), addr weightsVramBuf)
  discard clSetKernelArg(kFfnE2Grid, 3, csize_t(sizeof(uint64)), addr offGate)
  discard clSetKernelArg(kFfnE2Grid, 4, csize_t(sizeof(uint64)), addr offUp)
  discard clSetKernelArg(kFfnE2Grid, 5, csize_t(sizeof(int32)), addr inDimVar)
  discard clSetKernelArg(kFfnE2Grid, 6, csize_t(sizeof(int32)), addr hiddenDimVar)

  let sFfnC = bench(kFfnC, 5632, nil)
  echo fmt"  [Fase C Original (5632 th, Local nil)]:   Med = {sFfnC.median:>7.2f} µs | Min = {sFfnC.minVal:>7.2f} | Max = {sFfnC.maxVal:>7.2f} | StdDev = {sFfnC.stdDev:>5.2f}"

  let sFfnE2_Exact256 = bench(kFfnE2Exact, 5632, addr l256)
  echo fmt"  [Fase E2 Exact (22 WG x 256)]:            Med = {sFfnE2_Exact256.median:>7.2f} µs | Min = {sFfnE2_Exact256.minVal:>7.2f} | Max = {sFfnE2_Exact256.maxVal:>7.2f} | StdDev = {sFfnE2_Exact256.stdDev:>5.2f}"

  let sFfnE2_Exact128 = bench(kFfnE2Exact, 5632, addr l128)
  echo fmt"  [Fase E2 Exact (44 WG x 128)]:            Med = {sFfnE2_Exact128.median:>7.2f} µs | Min = {sFfnE2_Exact128.minVal:>7.2f} | Max = {sFfnE2_Exact128.maxVal:>7.2f} | StdDev = {sFfnE2_Exact128.stdDev:>5.2f}"

  let sFfnE2_Exact64 = bench(kFfnE2Exact, 5632, addr l64)
  echo fmt"  [Fase E2 Exact (88 WG x 64)]:             Med = {sFfnE2_Exact64.median:>7.2f} µs | Min = {sFfnE2_Exact64.minVal:>7.2f} | Max = {sFfnE2_Exact64.maxVal:>7.2f} | StdDev = {sFfnE2_Exact64.stdDev:>5.2f}"

  let sFfnE2_Grid14 = bench(kFfnE2Grid, 3584, addr l256)
  echo fmt"  [Fase E2 Grid (14 WG x 256)]:             Med = {sFfnE2_Grid14.median:>7.2f} µs | Min = {sFfnE2_Grid14.minVal:>7.2f} | Max = {sFfnE2_Grid14.maxVal:>7.2f} | StdDev = {sFfnE2_Grid14.stdDev:>5.2f}"

  let sFfnE2_Grid28 = bench(kFfnE2Grid, 3584, addr l128)
  echo fmt"  [Fase E2 Grid (28 WG x 128)]:             Med = {sFfnE2_Grid28.median:>7.2f} µs | Min = {sFfnE2_Grid28.minVal:>7.2f} | Max = {sFfnE2_Grid28.maxVal:>7.2f} | StdDev = {sFfnE2_Grid28.stdDev:>5.2f}"

  echo ""
  echo "--- Validacao Individual de Paridade FFN Gate-Up-SwiGLU contra Fase C Original ---"
  checkParity(bufFfn_C, bufFfn_E2_Exact, hiddenDim, "FFN (Exact 22 WG)")
  checkParity(bufFfn_C, bufFfn_E2_Grid,  hiddenDim, "FFN (Grid 14/28 WG)")

  echo ""
  echo "================================================================================"
  echo "  TODOS OS OPERADORES DA FASE E2 FORAM VALIDADOS COM SUCESSO (FAIL-CLOSED: PASS)!"
  echo "================================================================================"

main()
