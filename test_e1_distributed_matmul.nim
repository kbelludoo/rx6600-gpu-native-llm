import opencl_wrapper, src/gguf_reader
import std/[streams, strformat, monotimes, times, tables, strutils, os, algorithm, math]

const
  MAX_ALLOWED_DIFF = 1e-4f
  MAX_ALLOWED_MEAN = 1e-5f

proc main() =
  echo "================================================================================"
  echo "  GPU-LLM-005 FASE E: EXPERIMENTO E1 — MATMUL MULTI-WORKGROUP NA RX 6600"
  echo "  Comparacao: Fase D (1 WG) vs Fase C (1 Th/Row) vs Fase E Multi-WG (8..28 WG)"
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

  echo "[*] Fazendo streaming DMA do modelo GGUF para a VRAM..."
  let fs = newFileStream(modelPath, fmRead)
  let chunkSize = 64 * 1024 * 1024
  var chunkBuf = newSeq[uint8](chunkSize)
  var uploadedBytes: uint64 = 0
  while uploadedBytes < totalModelBytes:
    let toRead = int(min(uint64(chunkSize), totalModelBytes - uploadedBytes))
    let bytesRead = fs.readData(addr chunkBuf[0], toRead)
    if bytesRead <= 0: break
    discard clEnqueueWriteBuffer(queue, weightsVramBuf, 1, csize_t(uploadedBytes), csize_t(bytesRead), addr chunkBuf[0], 0, nil, nil)
    uploadedBytes += uint64(bytesRead)
  fs.close()
  echo fmt"[+] Streaming concluído com sucesso: {uploadedBytes div (1024*1024)} MB na VRAM."

  # Compilar kernels da Fase E
  echo "[*] Compilando kernels/tinyllama_phase_e.cl..."
  let srcE = readFile("kernels/tinyllama_phase_e.cl")
  var cSrcE = srcE.cstring
  var srcLenE = csize_t(srcE.len)
  var progE = clCreateProgramWithSource(context, 1, cast[cstringArray](addr cSrcE), addr srcLenE, addr err)
  var buildErr = clBuildProgram(progE, 1, addr device, nil, nil, nil)
  if buildErr != 0:
    echo "ERRO ao compilar kernel Fase E:"
    var log = newString(4096)
    var logSize: csize_t
    discard clGetProgramBuildInfo(progE, device, CL_PROGRAM_BUILD_LOG, 4096, addr log[0], addr logSize)
    echo cast[cstring](addr log[0])
    quit(1)

  var kMatmulRefD = clCreateKernel(progE, "k_matmul_q8_phase_d_ref", addr err)
  var kMatmulRefC = clCreateKernel(progE, "k_matmul_q8_phase_c_ref", addr err)
  var kMatmulGridE = clCreateKernel(progE, "k_matmul_q8_phase_e_grid", addr err)
  var kMatmulWaveE = clCreateKernel(progE, "k_matmul_q8_phase_e_wave", addr err)

  # Vamos testar na projeção de saída da camada 0: blk.0.attn_output.weight (2048 x 2048)
  # e também na projeção FFN Gate: blk.0.ffn_gate.weight (5632 x 2048)
  var offAttnOut: uint64 = modelInfo.dataOffset + modelInfo.tensors["blk.0.attn_output.weight"].offset
  var offFfnGate: uint64 = modelInfo.dataOffset + modelInfo.tensors["blk.0.ffn_gate.weight"].offset

  echo fmt"[+] Tensor blk.0.attn_output.weight no offset VRAM: {offAttnOut}"
  echo fmt"[+] Tensor blk.0.ffn_gate.weight no offset VRAM:   {offFfnGate}"

  let inDim: int32 = 2048
  let outDimAttn: int32 = 2048
  let outDimFfn: int32 = 5632

  # Vetor de entrada X (ativação de teste determinística)
  var xHost = newSeq[float32](inDim)
  for i in 0 ..< inDim:
    xHost[i] = sin(float32(i) * 0.05f) * 0.5f

  var bufX = clCreateBuffer(context, CL_MEM_READ_ONLY or CL_MEM_COPY_HOST_PTR, csize_t(inDim * 4), addr xHost[0], addr err)
  var bufY_D = clCreateBuffer(context, CL_MEM_READ_WRITE, csize_t(outDimFfn * 4), nil, addr err)
  var bufY_C = clCreateBuffer(context, CL_MEM_READ_WRITE, csize_t(outDimFfn * 4), nil, addr err)
  var bufY_E_Grid = clCreateBuffer(context, CL_MEM_READ_WRITE, csize_t(outDimFfn * 4), nil, addr err)
  var bufY_E_Wave = clCreateBuffer(context, CL_MEM_READ_WRITE, csize_t(outDimFfn * 4), nil, addr err)

  # Função auxiliar para benchmark com mediana de 30 runs
  proc benchKernel(kernel: cl_kernel, gSize: csize_t, lSizePtr: ptr csize_t, name: string): float64 =
    # Aquecimento
    var warmEv: cl_event
    var g = gSize
    discard clEnqueueNDRangeKernel(queue, kernel, 1, nil, addr g, lSizePtr, 0, nil, addr warmEv)
    discard clWaitForEvents(1, addr warmEv)
    discard clReleaseEvent(warmEv)

    var times: seq[float64] = @[]
    for r in 0 ..< 30:
      var ev: cl_event
      discard clEnqueueNDRangeKernel(queue, kernel, 1, nil, addr g, lSizePtr, 0, nil, addr ev)
      discard clWaitForEvents(1, addr ev)
      var tStart, tEnd: cl_ulong
      discard clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_START, csize_t(sizeof(tStart)), addr tStart, nil)
      discard clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_END, csize_t(sizeof(tEnd)), addr tEnd, nil)
      discard clReleaseEvent(ev)
      times.add(float64(tEnd - tStart) / 1000.0)

    times.sort()
    result = times[times.len div 2]

  # Função auxiliar para comparar paridade e assertar fail-closed
  proc verifyParity(bufA, bufB: cl_mem, size: int32, labelA, labelB: string) =
    var hostA = newSeq[float32](size)
    var hostB = newSeq[float32](size)
    discard clEnqueueReadBuffer(queue, bufA, 1, 0, csize_t(size * 4), addr hostA[0], 0, nil, nil)
    discard clEnqueueReadBuffer(queue, bufB, 1, 0, csize_t(size * 4), addr hostB[0], 0, nil, nil)

    var maxDiff: float32 = 0.0f
    var sumDiff: float64 = 0.0
    for i in 0 ..< size:
      let va = hostA[i]
      let vb = hostB[i]
      if classify(va) in {fcNan, fcInf, fcNegInf} or classify(vb) in {fcNan, fcInf, fcNegInf}:
        echo fmt"[FATAL] NaN ou Inf detectado no índice {i} ({labelA}={va}, {labelB}={vb})!"
        quit(1)
      let d = abs(va - vb)
      if d > maxDiff: maxDiff = d
      sumDiff += float64(d)

    let meanDiff = float32(sumDiff / float64(size))
    echo fmt"  Paridade [{labelA} vs {labelB}]: Max Diff = {maxDiff:.8f}, Mean Diff = {meanDiff:.8f}"
    if maxDiff > MAX_ALLOWED_DIFF:
      echo fmt"[FATAL] Max Diff {maxDiff:.8f} excede limite permitido {MAX_ALLOWED_DIFF}!"
      quit(1)
    if meanDiff > MAX_ALLOWED_MEAN:
      echo fmt"[FATAL] Mean Diff {meanDiff:.8f} excede limite permitido {MAX_ALLOWED_MEAN}!"
      quit(1)
    echo "  -> CONTRATO SATISFEITO (PASS)"

  # ============================================================================
  # TESTE 1: blk.0.attn_output.weight (2048 x 2048)
  # ============================================================================
  echo ""
  echo "================================================================================"
  echo "  TESTE 1: MatMul blk.0.attn_output.weight (2048 x 2048) — Matriz de 4.45 MB"
  echo "================================================================================"

  # Configurar args para cada kernel
  proc setArgs(k: cl_kernel, yBuf: cl_mem, off: uint64, outD: int32) =
    var offVar = off
    var outDVar = outD
    var inDVar = inDim
    discard clSetKernelArg(k, 0, csize_t(sizeof(cl_mem)), addr yBuf)
    discard clSetKernelArg(k, 1, csize_t(sizeof(cl_mem)), addr bufX)
    discard clSetKernelArg(k, 2, csize_t(sizeof(cl_mem)), addr weightsVramBuf)
    discard clSetKernelArg(k, 3, csize_t(sizeof(uint64)), addr offVar)
    discard clSetKernelArg(k, 4, csize_t(sizeof(int32)), addr outDVar)
    discard clSetKernelArg(k, 5, csize_t(sizeof(int32)), addr inDVar)

  setArgs(kMatmulRefD, bufY_D, offAttnOut, outDimAttn)
  setArgs(kMatmulRefC, bufY_C, offAttnOut, outDimAttn)
  setArgs(kMatmulGridE, bufY_E_Grid, offAttnOut, outDimAttn)
  setArgs(kMatmulWaveE, bufY_E_Wave, offAttnOut, outDimAttn)

  # Medições
  var l256: csize_t = 256
  var l128: csize_t = 128
  var l64: csize_t  = 64

  # Ref D: 1 WG de 256
  let tRefD = benchKernel(kMatmulRefD, 256, addr l256, "Fase D (1 WG)")
  echo fmt"  [Fase D - 1 WG (256 th)]:          Tempo = {tRefD:>8.2f} µs | Speedup = 1.00x"

  # Ref C: Global=2048, Local=nil
  let tRefC = benchKernel(kMatmulRefC, 2048, nil, "Fase C (OpenCL default)")
  echo fmt"  [Fase C - Default (2048 th)]:       Tempo = {tRefC:>8.2f} µs | Speedup = {tRefD / tRefC:>5.2f}x"

  # Fase E Grid com 8 WG (8 * 256 = 2048 th)
  let tE8 = benchKernel(kMatmulGridE, 2048, addr l256, "Fase E (8 WG x 256)")
  echo fmt"  [Fase E - Grid (8 WG x 256)]:       Tempo = {tE8:>8.2f} µs | Speedup = {tRefD / tE8:>5.2f}x"

  # Fase E Grid com 14 WG (14 * 256 = 3584 th)
  let tE14 = benchKernel(kMatmulGridE, 3584, addr l256, "Fase E (14 WG x 256)")
  echo fmt"  [Fase E - Grid (14 WG x 256)]:      Tempo = {tE14:>8.2f} µs | Speedup = {tRefD / tE14:>5.2f}x"

  # Fase E Grid com 28 WG (28 * 128 = 3584 th)
  let tE28_128 = benchKernel(kMatmulGridE, 3584, addr l128, "Fase E (28 WG x 128)")
  echo fmt"  [Fase E - Grid (28 WG x 128)]:      Tempo = {tE28_128:>8.2f} µs | Speedup = {tRefD / tE28_128:>5.2f}x"

  # Fase E Grid com 32 WG (32 * 64 = 2048 th)
  let tE32_64 = benchKernel(kMatmulGridE, 2048, addr l64, "Fase E (32 WG x 64)")
  echo fmt"  [Fase E - Grid (32 WG x 64)]:       Tempo = {tE32_64:>8.2f} µs | Speedup = {tRefD / tE32_64:>5.2f}x"

  # Fase E Wave Cooperativo (14 WG x 256 = 3584 th -> 112 waves)
  let tEWave14 = benchKernel(kMatmulWaveE, 3584, addr l256, "Fase E Wave (14 WG)")
  echo fmt"  [Fase E - Wave32 LDS (14 WG x 256)]: Tempo = {tEWave14:>8.2f} µs | Speedup = {tRefD / tEWave14:>5.2f}x"

  # Fase E Wave Cooperativo (28 WG x 256 = 7168 th -> 224 waves)
  let tEWave28 = benchKernel(kMatmulWaveE, 7168, addr l256, "Fase E Wave (28 WG)")
  echo fmt"  [Fase E - Wave32 LDS (28 WG x 256)]: Tempo = {tEWave28:>8.2f} µs | Speedup = {tRefD / tEWave28:>5.2f}x"

  echo ""
  echo "--- Verificação de Paridade Numérica Estrita (2048 x 2048) ---"
  verifyParity(bufY_D, bufY_C, outDimAttn, "Fase D", "Fase C")
  verifyParity(bufY_D, bufY_E_Grid, outDimAttn, "Fase D", "Fase E Grid")
  verifyParity(bufY_D, bufY_E_Wave, outDimAttn, "Fase D", "Fase E Wave LDS")

  # ============================================================================
  # TESTE 2: blk.0.ffn_gate.weight (5632 x 2048) — Matriz de 12.25 MB
  # ============================================================================
  echo ""
  echo "================================================================================"
  echo "  TESTE 2: MatMul blk.0.ffn_gate.weight (5632 x 2048) — Matriz de 12.25 MB"
  echo "================================================================================"
  setArgs(kMatmulRefD, bufY_D, offFfnGate, outDimFfn)
  setArgs(kMatmulRefC, bufY_C, offFfnGate, outDimFfn)
  setArgs(kMatmulGridE, bufY_E_Grid, offFfnGate, outDimFfn)
  setArgs(kMatmulWaveE, bufY_E_Wave, offFfnGate, outDimFfn)

  let tFfnD = benchKernel(kMatmulRefD, 256, addr l256, "Fase D FFN (1 WG)")
  echo fmt"  [Fase D - 1 WG (256 th)]:          Tempo = {tFfnD:>8.2f} µs | Speedup = 1.00x"

  let tFfnC = benchKernel(kMatmulRefC, 5632, nil, "Fase C FFN")
  echo fmt"  [Fase C - Default (5632 th)]:       Tempo = {tFfnC:>8.2f} µs | Speedup = {tFfnD / tFfnC:>5.2f}x"

  let tFfnE14 = benchKernel(kMatmulGridE, 3584, addr l256, "Fase E FFN 14 WG")
  echo fmt"  [Fase E - Grid (14 WG x 256)]:      Tempo = {tFfnE14:>8.2f} µs | Speedup = {tFfnD / tFfnE14:>5.2f}x"

  let tFfnEWave28 = benchKernel(kMatmulWaveE, 7168, addr l256, "Fase E FFN Wave 28 WG")
  echo fmt"  [Fase E - Wave32 LDS (28 WG x 256)]: Tempo = {tFfnEWave28:>8.2f} µs | Speedup = {tFfnD / tFfnEWave28:>5.2f}x"

  echo ""
  echo "--- Verificação de Paridade Numérica Estrita (5632 x 2048) ---"
  verifyParity(bufY_D, bufY_C, outDimFfn, "Fase D", "Fase C")
  verifyParity(bufY_D, bufY_E_Grid, outDimFfn, "Fase D", "Fase E Grid")
  verifyParity(bufY_D, bufY_E_Wave, outDimFfn, "Fase D", "Fase E Wave LDS")

  echo ""
  echo "================================================================================"
  echo "  TODOS OS TESTES E1 FORAM CONCLUÍDOS COM SUCESSO (FAIL-CLOSED: PASS)!"
  echo "================================================================================"

main()
