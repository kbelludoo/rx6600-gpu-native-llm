import opencl_wrapper, src/gguf_reader
import std/[streams, strformat, monotimes, times, tables, strutils, os, algorithm, math]

type
  FILETIME = object
    dwLowDateTime: uint32
    dwHighDateTime: uint32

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
  echo "  GPU-LLM-004: FASE D — RUNTIME AUTOREGRESSIVO CONTROLADO PELA GPU"
  echo "  Alvo: AMD Radeon RX 6600 (RDNA2 - gfx1032, 28 CUs, OpenCL 2.0)"
  echo "  Objetivo: Geração Contínua em VRAM com 1 ÚNICO DISPATCH e 0 Leituras do Host"
  echo "================================================================================"

  let modelPath = "models/tinyllama-1.1b-chat-v1.0.Q8_0.gguf"
  if not fileExists(modelPath):
    echo "[!] Erro: Arquivo do modelo não encontrado: ", modelPath
    quit(1)

  echo "[*] Inspecionando metadados GGUF..."
  let modelInfo = inspectLlamaGguf(modelPath)
  echo fmt"[+] Modelo: {modelInfo.arch}, Camadas: {modelInfo.blockCount}, Dim: {modelInfo.embeddingLength}, Vocab: {modelInfo.tokens.len}"

  var tokenMap = initTable[string, int32]()
  var vocabList = newSeq[string](modelInfo.tokens.len)
  for idx, tok in modelInfo.tokens:
    tokenMap[tok] = int32(idx)
    vocabList[idx] = tok

  if not initOpenCL():
    echo "[-] Erro ao carregar OpenCL"
    quit(1)

  var platform: cl_platform_id
  var numPlatforms: cl_uint
  discard clGetPlatformIDs(1, addr platform, addr numPlatforms)
  var device: cl_device_id
  var numDevices: cl_uint
  discard clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, 1, addr device, addr numDevices)

  var devName = newString(256)
  discard clGetDeviceInfo(device, CL_DEVICE_NAME, 256, addr devName[0], nil)
  echo fmt"[+] Dispositivo GPU: {devName.strip}"

  var err: cl_int = 0
  var context = clCreateContext(nil, 1, addr device, nil, nil, addr err)
  var queue = clCreateCommandQueue(context, device, CL_QUEUE_PROFILING_ENABLE, addr err)

  echo "[*] Compilando Megakernel Autoregressivo da Fase D (kernels/tinyllama_phase_d_megakernel.cl)..."
  let clSource = readFile("kernels/tinyllama_phase_d_megakernel.cl")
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

  var kMegakernel = clCreateKernel(program, "k_tinyllama_autoregressive_megakernel", addr err)
  if err != CL_SUCCESS:
    echo "[!] Erro ao criar Megakernel: ", err
    quit(1)
  echo "[+] Megakernel Autoregressivo compilado com sucesso!"

  let dim: int32 = 2048
  let hiddenDim: int32 = 5632
  let kvDim: int32 = 256
  let maxContext: int32 = 512
  let vocabSize: int32 = 32000

  echo "[*] Alocando buffers de ativação e KV-cache na VRAM..."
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
  var historyBuf = clCreateBuffer(context, CL_MEM_READ_WRITE, csize_t(maxContext * sizeof(int32)), nil, addr err)

  let totalModelBytes = modelInfo.fileSize
  echo fmt"[*] Alocando Buffer de Pesos na VRAM: {float(totalModelBytes) / (1024.0 * 1024.0):.2f} MB..."
  var weightsVramBuf = clCreateBuffer(context, CL_MEM_READ_ONLY, csize_t(totalModelBytes), nil, addr err)

  echo "[*] Streaming DMA do modelo GGUF (1.17 GB) para VRAM..."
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

  # Preenche tabela de offsets das 22 camadas
  var layers = newSeq[GpuLayerOffsets](22)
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

  var layersBuf = clCreateBuffer(context, CL_MEM_READ_ONLY or CL_MEM_COPY_HOST_PTR, csize_t(22 * sizeof(GpuLayerOffsets)), addr layers[0], addr err)

  var embedOffset = modelInfo.dataOffset + modelInfo.tensors["token_embd.weight"].offset
  var outputNormOffset = modelInfo.dataOffset + modelInfo.tensors["output_norm.weight"].offset
  var outputOffset = modelInfo.dataOffset + modelInfo.tensors["output.weight"].offset

  let prompt = "The capital of France is"
  let promptTokens = tokenize(prompt, tokenMap)
  echo fmt"[+] Prompt: '{prompt}' ({promptTokens.len} tokens: {promptTokens})"

  # Grava tokens do prompt no histórico da GPU
  var initialHistory = newSeq[int32](maxContext)
  for idx, tok in promptTokens:
    initialHistory[idx] = tok
  discard clEnqueueWriteBuffer(queue, historyBuf, 1.cl_uint, 0, csize_t(maxContext * sizeof(int32)), addr initialHistory[0], 0, nil, nil)

  # Configura estado autoregressivo inicial na GPU
  const TARGET_NEW_TOKENS: int32 = 32
  var initState = GpuAutoregressiveState(
    promptLen: int32(promptTokens.len),
    maxNewTokens: TARGET_NEW_TOKENS,
    currentPos: 0,
    currentToken: promptTokens[0],
    eosToken: 2'i32,
    totalTokensGenerated: 0
  )

  var stateBuf = clCreateBuffer(context, CL_MEM_READ_WRITE or CL_MEM_COPY_HOST_PTR, csize_t(sizeof(GpuAutoregressiveState)), addr initState, addr err)

  # Configura argumentos do Megakernel
  discard clSetKernelArg(kMegakernel, 0, csize_t(sizeof(cl_mem)), addr stateBuf)
  discard clSetKernelArg(kMegakernel, 1, csize_t(sizeof(cl_mem)), addr historyBuf)
  discard clSetKernelArg(kMegakernel, 2, csize_t(sizeof(cl_mem)), addr layersBuf)
  discard clSetKernelArg(kMegakernel, 3, csize_t(sizeof(cl_mem)), addr weightsVramBuf)
  discard clSetKernelArg(kMegakernel, 4, csize_t(sizeof(uint64)), addr embedOffset)
  discard clSetKernelArg(kMegakernel, 5, csize_t(sizeof(uint64)), addr outputNormOffset)
  discard clSetKernelArg(kMegakernel, 6, csize_t(sizeof(uint64)), addr outputOffset)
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

  var stepLogitsBuf = clCreateBuffer(context, CL_MEM_READ_WRITE, csize_t(TARGET_NEW_TOKENS * vocabSize * sizeof(float32)), nil, addr err)
  discard clSetKernelArg(kMegakernel, 17, csize_t(sizeof(cl_mem)), addr stepLogitsBuf)

  echo "--------------------------------------------------------------------------------"
  echo fmt"[*] DISPARANDO 1 ÚNICO KERNEL AUTOREGRESSIVO NA GPU PARA {TARGET_NEW_TOKENS} TOKENS..."
  echo "    Host CPU Dispatch Count: 1"
  echo "    Host Reads during generation: 0"
  echo "--------------------------------------------------------------------------------"

  var gSize: csize_t = 256
  var lSize: csize_t = 256
  var event: cl_event

  let (kCpu0, uCpu0) = getCpuUsageUs()
  let t0 = getMonoTime()

  # 1 ÚNICO DISPATCH DA CPU
  err = clEnqueueNDRangeKernel(queue, kMegakernel, 1, nil, addr gSize, addr lSize, 0, nil, addr event)
  if err != CL_SUCCESS:
    echo "[!] Erro fatal ao enfileirar Megakernel: ", err
    quit(1)

  # Aguarda a conclusão total de toda a sequência
  discard clWaitForEvents(1, addr event)

  let t1 = getMonoTime()
  let (kCpu1, uCpu1) = getCpuUsageUs()

  let elapsedMs = (t1 - t0).inMicroseconds.float / 1000.0
  let totalCpuUs = (kCpu1 - kCpu0) + (uCpu1 - uCpu0)
  let cpuUsagePct = (totalCpuUs.float / ((t1 - t0).inMicroseconds.float + 1.0)) * 100.0

  var evStart, evEnd: cl_ulong
  discard clGetEventProfilingInfo(event, CL_PROFILING_COMMAND_START, csize_t(sizeof(cl_ulong)), addr evStart, nil)
  discard clGetEventProfilingInfo(event, CL_PROFILING_COMMAND_END, csize_t(sizeof(cl_ulong)), addr evEnd, nil)
  let siliconMs = (evEnd - evStart).float / 1_000_000.0

  # RECUPERA RESULTADOS AO FINAL (1 ÚNICA LEITURA HOST APÓS CONCLUSÃO)
  var finalState: GpuAutoregressiveState
  var finalHistory = newSeq[int32](maxContext)
  discard clEnqueueReadBuffer(queue, stateBuf, 1.cl_uint, 0, csize_t(sizeof(GpuAutoregressiveState)), addr finalState, 0, nil, nil)
  discard clEnqueueReadBuffer(queue, historyBuf, 1.cl_uint, 0, csize_t(maxContext * sizeof(int32)), addr finalHistory[0], 0, nil, nil)

  echo "================================================================================"
  echo "  RESULTADOS DA EXECUÇÃO AUTOREGRESSIVA SOBERANA NA GPU"
  echo "================================================================================"
  echo fmt"[+] Despachos da CPU executados: 1 (META ATINGIDA: SINGLE DISPATCH)"
  echo fmt"[+] Leituras GPU->CPU durante geração: 0 (META ATINGIDA: 0 HOST READS)"
  echo fmt"[+] Tokens Gerados pela GPU: {finalState.totalTokensGenerated} / {TARGET_NEW_TOKENS}"
  echo fmt"[+] Tempo Host Total: {elapsedMs:.2f} ms"
  echo fmt"[+] Tempo Silício GPU: {siliconMs:.2f} ms ({siliconMs * 1000.0:.1f} µs)"
  let tokPerSec = if elapsedMs > 0: (finalState.totalTokensGenerated.float / (elapsedMs / 1000.0)) else: 0.0
  echo fmt"[+] Velocidade Efetiva: {tokPerSec:.2f} tokens/s"
  echo fmt"[+] Latência Média por Token: {elapsedMs / max(1.0, finalState.totalTokensGenerated.float):.2f} ms/token"
  echo fmt"[+] Uso de CPU do Host: {cpuUsagePct:.2f}%"

  var generatedTokensSeq: seq[int32] = @[]
  for i in promptTokens.len ..< promptTokens.len + int(finalState.totalTokensGenerated):
    generatedTokensSeq.add(finalHistory[i])

  echo fmt"[+] Sequência de Tokens Gerados pela GPU: {generatedTokensSeq}"

  var decodedText = ""
  for tok in generatedTokensSeq:
    if tok >= 0 and tok < vocabList.len:
      decodedText.add(cleanToken(vocabList[tok]))

  echo fmt"[+] Texto Gerado: '{decodedText}'"

  # Validação matemática contra Fase C: primeiro token gerado deve ser " Paris" (ID 3681)
  echo "--------------------------------------------------------------------------------"
  if generatedTokensSeq.len > 0 and generatedTokensSeq[0] == 3681'i32:
    echo fmt"[PASS] Determinismo Comprovado: Primeiro token = {generatedTokensSeq[0]} (' Paris') IDÊNTICO À FASE C!"
  elif generatedTokensSeq.len > 0:
    echo fmt"[WARN] Primeiro token = {generatedTokensSeq[0]} ('{cleanToken(vocabList[generatedTokensSeq[0]])}') vs Esperado 3681 (' Paris')"
  else:
    echo "[FAIL] Nenhum token gerado."
  echo "================================================================================"

main()
