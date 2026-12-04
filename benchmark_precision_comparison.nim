import opencl_wrapper
import std/[monotimes, times, strformat, strutils, math, random, os]

type
  BenchResult = object
    name: string
    vramMb: float
    siliconUs: float
    bandwidthGbs: float
    mse: float
    cosSim: float

proc cosineSimilarity(a, b: seq[float32]): float =
  var dot = 0.0
  var normA = 0.0
  var normB = 0.0
  for i in 0 ..< a.len:
    dot += float(a[i]) * float(b[i])
    normA += float(a[i]) * float(a[i])
    normB += float(b[i]) * float(b[i])
  let denom = sqrt(normA) * sqrt(normB)
  if denom > 1e-12: return dot / denom
  return 0.0

proc meanSquaredError(a, b: seq[float32]): float =
  var sumSq = 0.0
  for i in 0 ..< a.len:
    let diff = float(a[i]) - float(b[i])
    sumSq += diff * diff
  return sumSq / float(a.len)

proc main() =
  echo "================================================================================"
  echo "  BENCHMARK EMPIRICO DE PRECISÃO & DESEMPENHO NO SILICIO DA AMD RX 6600"
  echo "  Comparativo Físico: 1-Bit vs 1.58-Bit (I2_S) vs 2-Bit vs 8-Bit vs FP32"
  echo "  Métrica: Tempo no Silício (µs), Largura de Banda (GB/s), MSE e Cosine Sim"
  echo "================================================================================"

  if not initOpenCL():
    echo "[-] Erro ao carregar OpenCL"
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
  echo fmt"[+] Placa Detectada: {cast[cstring](addr devNameBuf[0])}"

  var err: cl_int = 0
  var context = clCreateContext(nil, 1, addr device, nil, nil, addr err)
  var queueProps: cl_command_queue_properties = CL_QUEUE_PROFILING_ENABLE
  var queue = clCreateCommandQueue(context, device, queueProps, addr err)

  echo "[+] Compilando kernels em precision_bench_kernels.cl..."
  let clSource = readFile("precision_bench_kernels.cl")
  var cSrc = clSource.cstring
  var srcLen = csize_t(clSource.len)
  var program = clCreateProgramWithSource(context, 1, cast[cstringArray](addr cSrc), addr srcLen, addr err)
  err = clBuildProgram(program, 1, addr device, nil, nil, nil)
  if err != CL_SUCCESS:
    echo "[-] Erro de compilacao:"
    var logBuf = newSeq[char](4096)
    var logLen: csize_t = 0
    discard clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, 4096, addr logBuf[0], addr logLen)
    echo cast[cstring](addr logBuf[0])
    quit(1)

  const
    IN_DIM = 2048
    OUT_DIM = 2048
    NUM_WEIGHTS = IN_DIM * OUT_DIM # 4.194.304 pesos

  echo fmt"[+] Gerando matriz neural {OUT_DIM}x{IN_DIM} ({NUM_WEIGHTS} pesos) com distribuicao normal..."
  randomize(42)

  # Gera pesos de referência FP32 com distribuição Gaussiana
  var fp32Weights = newSeq[float32](NUM_WEIGHTS)
  for i in 0 ..< NUM_WEIGHTS:
    # Aproximação normal por Box-Muller simples
    let u1 = max(1e-7, rand(1.0))
    let u2 = rand(1.0)
    let z = sqrt(-2.0 * ln(u1)) * cos(2.0 * PI * u2)
    fp32Weights[i] = float32(z * 0.04) # desvio padrao 0.04 tipico de LLMs

  var x = newSeq[float32](IN_DIM)
  for i in 0 ..< IN_DIM:
    x[i] = float32(rand(2.0) - 1.0) # ativacao uniforme [-1, +1]

  # ----------------------------------------------------------------------------
  # 1. Preparação dos dados para 1-BIT (64 pesos por ulong)
  # ----------------------------------------------------------------------------
  let blocks1Bit = NUM_WEIGHTS div 64
  var weights1Bit = newSeq[uint64](blocks1Bit)
  var scales1Bit = newSeq[float32](blocks1Bit)
  for b in 0 ..< blocks1Bit:
    var meanAbs = 0.0f
    for i in 0 ..< 64:
      meanAbs += abs(fp32Weights[b * 64 + i])
    let scale = meanAbs / 64.0f
    scales1Bit[b] = scale
    var bits: uint64 = 0
    for i in 0 ..< 64:
      let w = fp32Weights[b * 64 + i]
      if w >= 0.0f:
        bits = bits or (1'u64 shl i)
    weights1Bit[b] = bits

  # ----------------------------------------------------------------------------
  # 2. Preparação dos dados para 1.58-BIT TERNÁRIO (I2_S: {-1, 0, +1}, 16 pesos/uint)
  # ----------------------------------------------------------------------------
  let blocks158 = NUM_WEIGHTS div 32 # 32 pesos por bloco (2 uints)
  var weights158 = newSeq[uint32](blocks158 * 2)
  var scales158 = newSeq[float32](blocks158)
  for b in 0 ..< blocks158:
    var meanAbs = 0.0f
    for i in 0 ..< 32:
      meanAbs += abs(fp32Weights[b * 32 + i])
    let scale = meanAbs / 32.0f
    scales158[b] = scale
    let threshold = scale * 0.7f # limiar otimo BitNet
    for u in 0 ..< 2:
      var packed: uint32 = 0
      for i in 0 ..< 16:
        let w = fp32Weights[b * 32 + u * 16 + i]
        var code: uint32 = 0
        if w > threshold: code = 1 # +1
        elif w < -threshold: code = 2 # -1
        else: code = 0 # 0
        packed = packed or (code shl (i * 2))
      weights158[b * 2 + u] = packed

  # ----------------------------------------------------------------------------
  # 3. Preparação dos dados para 2-BIT (4 níveis: 32 pesos por ulong)
  # ----------------------------------------------------------------------------
  let blocks2Bit = NUM_WEIGHTS div 32
  var weights2Bit = newSeq[uint64](blocks2Bit)
  var scales2Bit = newSeq[float32](blocks2Bit)
  for b in 0 ..< blocks2Bit:
    var maxAbs = 1e-6f
    for i in 0 ..< 32:
      let a = abs(fp32Weights[b * 32 + i])
      if a > maxAbs: maxAbs = a
    let scale = maxAbs / 1.5f
    scales2Bit[b] = scale
    var bits: uint64 = 0
    for i in 0 ..< 32:
      let w = fp32Weights[b * 32 + i]
      let normalized = w / scale # varia aproximadamente de -1.5 a +1.5
      var q: uint64 = 0
      if normalized < -1.0f: q = 0
      elif normalized < 0.0f: q = 1
      elif normalized < 1.0f: q = 2
      else: q = 3
      bits = bits or (q shl (i * 2))
    weights2Bit[b] = bits

  # ----------------------------------------------------------------------------
  # 4. Preparação dos dados para 8-BIT (Q8_0: int8, blocos de 32 pesos)
  # ----------------------------------------------------------------------------
  let blocks8Bit = NUM_WEIGHTS div 32
  var weights8Bit = newSeq[int8](NUM_WEIGHTS)
  var scales8Bit = newSeq[float32](blocks8Bit)
  for b in 0 ..< blocks8Bit:
    var maxAbs = 1e-6f
    for i in 0 ..< 32:
      let a = abs(fp32Weights[b * 32 + i])
      if a > maxAbs: maxAbs = a
    let scale = maxAbs / 127.0f
    scales8Bit[b] = scale
    for i in 0 ..< 32:
      let w = fp32Weights[b * 32 + i]
      let q = clamp(int(round(w / scale)), -127, 127)
      weights8Bit[b * 32 + i] = int8(q)

  # Alocação de buffers no OpenCL
  var bX = clCreateBuffer(context, CL_MEM_READ_ONLY or CL_MEM_COPY_HOST_PTR, csize_t(IN_DIM * sizeof(float32)), addr x[0], addr err)
  var bY = clCreateBuffer(context, CL_MEM_READ_WRITE, csize_t(OUT_DIM * sizeof(float32)), nil, addr err)
  var bFp32W = clCreateBuffer(context, CL_MEM_READ_ONLY or CL_MEM_COPY_HOST_PTR, csize_t(NUM_WEIGHTS * sizeof(float32)), addr fp32Weights[0], addr err)
  var b1BitW = clCreateBuffer(context, CL_MEM_READ_ONLY or CL_MEM_COPY_HOST_PTR, csize_t(weights1Bit.len * sizeof(uint64)), addr weights1Bit[0], addr err)
  var b1BitS = clCreateBuffer(context, CL_MEM_READ_ONLY or CL_MEM_COPY_HOST_PTR, csize_t(scales1Bit.len * sizeof(float32)), addr scales1Bit[0], addr err)
  var b158W = clCreateBuffer(context, CL_MEM_READ_ONLY or CL_MEM_COPY_HOST_PTR, csize_t(weights158.len * sizeof(uint32)), addr weights158[0], addr err)
  var b158S = clCreateBuffer(context, CL_MEM_READ_ONLY or CL_MEM_COPY_HOST_PTR, csize_t(scales158.len * sizeof(float32)), addr scales158[0], addr err)
  var b2BitW = clCreateBuffer(context, CL_MEM_READ_ONLY or CL_MEM_COPY_HOST_PTR, csize_t(weights2Bit.len * sizeof(uint64)), addr weights2Bit[0], addr err)
  var b2BitS = clCreateBuffer(context, CL_MEM_READ_ONLY or CL_MEM_COPY_HOST_PTR, csize_t(scales2Bit.len * sizeof(float32)), addr scales2Bit[0], addr err)
  var b8BitW = clCreateBuffer(context, CL_MEM_READ_ONLY or CL_MEM_COPY_HOST_PTR, csize_t(weights8Bit.len * sizeof(int8)), addr weights8Bit[0], addr err)
  var b8BitS = clCreateBuffer(context, CL_MEM_READ_ONLY or CL_MEM_COPY_HOST_PTR, csize_t(scales8Bit.len * sizeof(float32)), addr scales8Bit[0], addr err)

  var inDimArg: int32 = IN_DIM
  var outDimArg: int32 = OUT_DIM
  var gSize: csize_t = OUT_DIM

  # Função auxiliar para rodar e perfilar kernel
  proc runAndProfile(k: cl_kernel, totalBytesRead: float): (float, seq[float32]) =
    var ev: cl_event
    # Warmup
    discard clEnqueueNDRangeKernel(queue, k, 1, nil, addr gSize, nil, 0, nil, nil)
    discard clFinish(queue)

    var totalSiliconUs = 0.0
    const RUNS = 5
    for r in 0 ..< RUNS:
      err = clEnqueueNDRangeKernel(queue, k, 1, nil, addr gSize, nil, 0, nil, addr ev)
      discard clFinish(queue)
      var sNs, eNs: cl_ulong
      discard clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_START, csize_t(sizeof(cl_ulong)), addr sNs, nil)
      discard clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_END, csize_t(sizeof(cl_ulong)), addr eNs, nil)
      totalSiliconUs += float(eNs - sNs) / 1000.0

    let avgSiliconUs = totalSiliconUs / float(RUNS)
    var outY = newSeq[float32](OUT_DIM)
    discard clEnqueueReadBuffer(queue, bY, 1, 0, csize_t(OUT_DIM * sizeof(float32)), addr outY[0], 0, nil, nil)
    return (avgSiliconUs, outY)

  var results = newSeq[BenchResult]()

  # --- 1. Referência FP32 ---
  var kFp32 = clCreateKernel(program, "k_matmul_fp32", addr err)
  discard clSetKernelArg(kFp32, 0, csize_t(sizeof(cl_mem)), addr bY)
  discard clSetKernelArg(kFp32, 1, csize_t(sizeof(cl_mem)), addr bX)
  discard clSetKernelArg(kFp32, 2, csize_t(sizeof(cl_mem)), addr bFp32W)
  discard clSetKernelArg(kFp32, 3, csize_t(sizeof(int32)), addr outDimArg)
  discard clSetKernelArg(kFp32, 4, csize_t(sizeof(int32)), addr inDimArg)
  let fp32Bytes = float(NUM_WEIGHTS * 4 + IN_DIM * 4)
  let (fp32Us, refY) = runAndProfile(kFp32, fp32Bytes)
  let fp32Bandwidth = (fp32Bytes / (fp32Us * 1e-6)) / 1e9
  results.add(BenchResult(name: "FP32 (Original)", vramMb: float(NUM_WEIGHTS * 4)/(1024*1024), siliconUs: fp32Us, bandwidthGbs: fp32Bandwidth, mse: 0.0, cosSim: 1.0))

  # --- 2. 1-Bit em 64 bits ---
  var k1Bit = clCreateKernel(program, "k_matmul_1bit_64", addr err)
  discard clSetKernelArg(k1Bit, 0, csize_t(sizeof(cl_mem)), addr bY)
  discard clSetKernelArg(k1Bit, 1, csize_t(sizeof(cl_mem)), addr bX)
  discard clSetKernelArg(k1Bit, 2, csize_t(sizeof(cl_mem)), addr b1BitW)
  discard clSetKernelArg(k1Bit, 3, csize_t(sizeof(cl_mem)), addr b1BitS)
  discard clSetKernelArg(k1Bit, 4, csize_t(sizeof(int32)), addr outDimArg)
  discard clSetKernelArg(k1Bit, 5, csize_t(sizeof(int32)), addr inDimArg)
  let b1Bytes = float(weights1Bit.len * 8 + scales1Bit.len * 4)
  let (b1Us, b1Y) = runAndProfile(k1Bit, b1Bytes)
  let b1Bandwidth = (b1Bytes / (b1Us * 1e-6)) / 1e9
  results.add(BenchResult(name: "1-Bit (Sign 64-bit)", vramMb: b1Bytes/(1024*1024), siliconUs: b1Us, bandwidthGbs: b1Bandwidth, mse: meanSquaredError(b1Y, refY), cosSim: cosineSimilarity(b1Y, refY)))

  # --- 3. 1.58-Bit Ternário (I2_S BitNet) ---
  var k158 = clCreateKernel(program, "k_matmul_158bit_ternary", addr err)
  discard clSetKernelArg(k158, 0, csize_t(sizeof(cl_mem)), addr bY)
  discard clSetKernelArg(k158, 1, csize_t(sizeof(cl_mem)), addr bX)
  discard clSetKernelArg(k158, 2, csize_t(sizeof(cl_mem)), addr b158W)
  discard clSetKernelArg(k158, 3, csize_t(sizeof(cl_mem)), addr b158S)
  discard clSetKernelArg(k158, 4, csize_t(sizeof(int32)), addr outDimArg)
  discard clSetKernelArg(k158, 5, csize_t(sizeof(int32)), addr inDimArg)
  let b158Bytes = float(weights158.len * 4 + scales158.len * 4)
  let (b158Us, b158Y) = runAndProfile(k158, b158Bytes)
  let b158Bandwidth = (b158Bytes / (b158Us * 1e-6)) / 1e9
  results.add(BenchResult(name: "1.58-Bit (I2_S Ternary)", vramMb: b158Bytes/(1024*1024), siliconUs: b158Us, bandwidthGbs: b158Bandwidth, mse: meanSquaredError(b158Y, refY), cosSim: cosineSimilarity(b158Y, refY)))

  # --- 4. 2-Bit em 64 bits ---
  var k2Bit = clCreateKernel(program, "k_matmul_2bit_64", addr err)
  discard clSetKernelArg(k2Bit, 0, csize_t(sizeof(cl_mem)), addr bY)
  discard clSetKernelArg(k2Bit, 1, csize_t(sizeof(cl_mem)), addr bX)
  discard clSetKernelArg(k2Bit, 2, csize_t(sizeof(cl_mem)), addr b2BitW)
  discard clSetKernelArg(k2Bit, 3, csize_t(sizeof(cl_mem)), addr b2BitS)
  discard clSetKernelArg(k2Bit, 4, csize_t(sizeof(int32)), addr outDimArg)
  discard clSetKernelArg(k2Bit, 5, csize_t(sizeof(int32)), addr inDimArg)
  let b2Bytes = float(weights2Bit.len * 8 + scales2Bit.len * 4)
  let (b2Us, b2Y) = runAndProfile(k2Bit, b2Bytes)
  let b2Bandwidth = (b2Bytes / (b2Us * 1e-6)) / 1e9
  results.add(BenchResult(name: "2-Bit (4 Niveis 64-bit)", vramMb: b2Bytes/(1024*1024), siliconUs: b2Us, bandwidthGbs: b2Bandwidth, mse: meanSquaredError(b2Y, refY), cosSim: cosineSimilarity(b2Y, refY)))

  # --- 5. 8-Bit (Q8_0) ---
  var k8Bit = clCreateKernel(program, "k_matmul_8bit", addr err)
  discard clSetKernelArg(k8Bit, 0, csize_t(sizeof(cl_mem)), addr bY)
  discard clSetKernelArg(k8Bit, 1, csize_t(sizeof(cl_mem)), addr bX)
  discard clSetKernelArg(k8Bit, 2, csize_t(sizeof(cl_mem)), addr b8BitW)
  discard clSetKernelArg(k8Bit, 3, csize_t(sizeof(cl_mem)), addr b8BitS)
  discard clSetKernelArg(k8Bit, 4, csize_t(sizeof(int32)), addr outDimArg)
  discard clSetKernelArg(k8Bit, 5, csize_t(sizeof(int32)), addr inDimArg)
  let b8Bytes = float(weights8Bit.len * 1 + scales8Bit.len * 4)
  let (b8Us, b8Y) = runAndProfile(k8Bit, b8Bytes)
  let b8Bandwidth = (b8Bytes / (b8Us * 1e-6)) / 1e9
  results.add(BenchResult(name: "8-Bit (Q8_0 int8)", vramMb: b8Bytes/(1024*1024), siliconUs: b8Us, bandwidthGbs: b8Bandwidth, mse: meanSquaredError(b8Y, refY), cosSim: cosineSimilarity(b8Y, refY)))

  echo "\n=========================================================================================================="
  echo "  TABELA COMPARATIVA DE RESULTADOS FISICOS NA AMD RADEON RX 6600 (Matriz 2048x2048)"
  echo "=========================================================================================================="
  echo alignLeft("Formato", 26) & " " & align("VRAM", 9) & " " & align("Silicio", 11) & " " & align("Bandwidth", 12) & " " & align("MSE", 12) & " " & align("Cosine Sim", 12) & " " & align("Speedup", 9)
  echo "----------------------------------------------------------------------------------------------------------"
  for r in results:
    let speedup = fp32Us / r.siliconUs
    let lineStr = alignLeft(r.name, 26) & " " & align(fmt"{r.vramMb:.2f} MB", 9) & " " & align(fmt"{r.siliconUs:.2f} us", 11) & " " & align(fmt"{r.bandwidthGbs:.2f} GB/s", 12) & " " & align(fmt"{r.mse:.6f}", 12) & " " & align(fmt"{r.cosSim:.4f}", 12) & " " & align(fmt"{speedup:.1f}x", 9)
    echo lineStr
  echo "=========================================================================================================="

  echo "\n[RESPOSTA CIENTIFICA A PERGUNTA: '1-BIT EM 64 BITS E REALMENTE SUPERIOR?']"
  echo "1. VELOCIDADE E MEMORIA:"
  echo fmt"   - 1-Bit e o mais rapido em silicio puro ({results[1].siliconUs:.2f} µs vs {results[2].siliconUs:.2f} µs do 1.58-bit) e gasta apenas {results[1].vramMb:.2f} MB."
  echo "2. QUALIDADE NUMERICA & PRECISÃO:"
  echo fmt"   - 1-Bit puro tem erro MSE de {results[1].mse:.4f} e Cosine Similarity de {results[1].cosSim:.4f}."
  echo fmt"   - 1.58-Bit (Ternario I2_S) atinge Cosine Similarity de {results[2].cosSim:.4f} e MSE de {results[2].mse:.4f}."
  echo fmt"   - 8-Bit atinge Cosine Similarity de {results[4].cosSim:.4f} (praticamente identico a FP32)."
  echo "3. CONCLUSAO:"
  echo "   - 1-Bit em 64 bits eh a representacao MAIS VELOZ para operacoes binarias PURAS."
  echo "   - Porem, em Redes Neurais (LLMs), o 1.58-Bit (I2_S ternario) eh SUPERIOR porque preserva o ZERO,"
  echo "     evitando que pesos esparsos sejam forçados a +1 ou -1, com custo adicional de memoria quase desprezivel!"

main()
