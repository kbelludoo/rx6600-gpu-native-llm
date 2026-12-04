# Harness de Validacao F1.2A: Embedding Real disparado via Device-Side Enqueue vs E6
import opencl_f_wrapper, ../../src/gguf_reader
import std/[streams, strformat, times, tables, strutils, os, math, json]

proc checkClLocal(err: cl_int, op: string) =
  if err != CL_SUCCESS:
    echo "FALHA OpenCL em ", op, ": erro ", err
    quit(1)

proc main() =
  echo "=== GPU-LLM-011: Subgate F1.2A — Embedding Real (Device Enqueue vs E6) ==="
  if not initOpenCL2():
    echo "FALHA: Nao foi possivel carregar OpenCL 2.0"
    quit(1)

  let modelPath = "models/tinyllama-1.1b-chat-v1.0.Q8_0.gguf"
  if not fileExists(modelPath):
    echo "FALHA: Modelo GGUF nao encontrado: ", modelPath
    quit(1)

  echo "Lendo metadados GGUF..."
  let modelInfo = inspectLlamaGguf(modelPath)
  let offEmbd = modelInfo.dataOffset + modelInfo.tensors["token_embd.weight"].offset
  let embedTensorSize = modelInfo.tensors["token_embd.weight"].sizeBytes
  echo "Offset token_embd.weight: ", offEmbd, " (tamanho: ", embedTensorSize, " bytes)"

  var numPlatforms: cl_uint = 0
  checkClLocal(clGetPlatformIDs(0, nil, addr numPlatforms), "clGetPlatformIDs count")
  var platforms = newSeq[cl_platform_id](numPlatforms)
  checkClLocal(clGetPlatformIDs(numPlatforms, addr platforms[0], nil), "clGetPlatformIDs")

  var dev: cl_device_id = nil
  for plat in platforms:
    var numDevs: cl_uint = 0
    let err = clGetDeviceIDs(plat, CL_DEVICE_TYPE_GPU, 0, nil, addr numDevs)
    if err == CL_SUCCESS and numDevs > 0:
      var devs = newSeq[cl_device_id](numDevs)
      checkClLocal(clGetDeviceIDs(plat, CL_DEVICE_TYPE_GPU, numDevs, addr devs[0], nil), "clGetDeviceIDs")
      dev = devs[0]
      break

  if dev == nil:
    echo "FALHA: GPU nao encontrada"
    quit(1)

  var err: cl_int = 0
  let ctx = clCreateContext(nil, 1, addr dev, nil, nil, addr err)
  checkClLocal(err, "clCreateContext")

  let hostQueue = clCreateCommandQueue(ctx, dev, 0, addr err)
  checkClLocal(err, "clCreateCommandQueue host")

  # Fila On-Device
  var queueProps: array[5, cl_queue_properties]
  queueProps[0] = CL_QUEUE_PROPERTIES
  queueProps[1] = (CL_QUEUE_ON_DEVICE or CL_QUEUE_ON_DEVICE_DEFAULT or CL_QUEUE_OUT_OF_ORDER_EXEC_MODE_ENABLE).cl_queue_properties
  queueProps[2] = CL_QUEUE_SIZE
  queueProps[3] = 262144
  queueProps[4] = 0
  let devQueue = clCreateCommandQueueWithProperties(ctx, dev, addr queueProps[0], addr err)
  checkClLocal(err, "clCreateCommandQueueWithProperties devQueue")

  # Upload apenas do pedaco de pesos necessario para token_embd (economiza memoria e tempo)
  # O kernel espera weights_vram indexado por block_offset = embed_offset + ...
  # Alocamos buffer com tamanho offEmbd + embedTensorSize
  let totalWeightsBufSize = csize_t(offEmbd + embedTensorSize)
  echo "Alocando buffer VRAM para token_embd: ", totalWeightsBufSize, " bytes..."
  let weightsVramBuf = clCreateBuffer(ctx, CL_MEM_READ_WRITE, totalWeightsBufSize, nil, addr err)
  checkClLocal(err, "clCreateBuffer weightsVramBuf")

  echo "Carregando pesos de token_embd.weight do arquivo GGUF para a VRAM..."
  var fs = openFileStream(modelPath, fmRead)
  fs.setPosition(int(offEmbd))
  var embdData = newSeq[uint8](embedTensorSize)
  let readBytes = fs.readData(addr embdData[0], int(embedTensorSize))
  fs.close()
  if readBytes != int(embedTensorSize):
    echo "FALHA: Leitura truncada do embedding"
    quit(1)

  checkClLocal(clEnqueueWriteBuffer(hostQueue, weightsVramBuf, 1, csize_t(offEmbd), csize_t(embedTensorSize), addr embdData[0], 0, nil, nil), "upload embdData")
  checkClLocal(clFinish(hostQueue), "clFinish upload")

  # Compila Programa E6 de referencia
  echo "Compilando kernel E6 (referencia)..."
  let e6Source = readFile("kernels/tinyllama_phase_e6.cl")
  var e6SrcCString = cstring(e6Source)
  var e6SrcLen = e6Source.len.csize_t
  let progE6 = clCreateProgramWithSource(ctx, 1, cast[cstringArray](addr e6SrcCString), addr e6SrcLen, addr err)
  checkClLocal(err, "clCreateProgramWithSource progE6")
  checkClLocal(clBuildProgram(progE6, 1, addr dev, nil, nil, nil), "clBuildProgram progE6")
  let kEmbedE6 = clCreateKernel(progE6, "k_embed_token_vram_e6", addr err)
  checkClLocal(err, "clCreateKernel k_embed_token_vram_e6")

  # Compila Programa F1.2A (Device Enqueue)
  echo "Compilando kernel F1.2A (Device Enqueue)..."
  let f1Source = readFile("GPU-LLM-011/kernels/f1_2a_embed.cl")
  var f1SrcCString = cstring(f1Source)
  var f1SrcLen = f1Source.len.csize_t
  let progF1 = clCreateProgramWithSource(ctx, 1, cast[cstringArray](addr f1SrcCString), addr f1SrcLen, addr err)
  checkClLocal(err, "clCreateProgramWithSource progF1")
  checkClLocal(clBuildProgram(progF1, 1, addr dev, "-cl-std=CL2.0", nil, nil), "clBuildProgram progF1")
  let kParentEmbed = clCreateKernel(progF1, "parent_embed_start", addr err)
  checkClLocal(err, "clCreateKernel parent_embed_start")

  const DIM = 2048
  var bufOutE6 = clCreateBuffer(ctx, CL_MEM_READ_WRITE, (DIM * sizeof(float32)).csize_t, nil, addr err)
  checkClLocal(err, "clCreateBuffer bufOutE6")
  var bufOutF1 = clCreateBuffer(ctx, CL_MEM_READ_WRITE, (DIM * sizeof(float32)).csize_t, nil, addr err)
  checkClLocal(err, "clCreateBuffer bufOutF1")
  var bufTokenId = clCreateBuffer(ctx, CL_MEM_READ_WRITE, sizeof(int32).csize_t, nil, addr err)
  checkClLocal(err, "clCreateBuffer bufTokenId")
  var bufStatus = clCreateBuffer(ctx, CL_MEM_READ_WRITE, sizeof(int32).csize_t, nil, addr err)
  checkClLocal(err, "clCreateBuffer bufStatus")

  # Tokens de teste
  let testTokens = [1.int32, 42.int32, 1000.int32, 31999.int32]
  var subgateJson = %*{
    "gate": "F1.2A",
    "target": "Embedding Real Device-Enqueue vs E6",
    "timestamp": $now(),
    "scenarios": []
  }

  for tok in testTokens:
    echo "--- Testando Embedding para Token ID: ", tok, " ---"
    var tokVal = tok
    checkClLocal(clEnqueueWriteBuffer(hostQueue, bufTokenId, 1, 0, sizeof(int32).csize_t, addr tokVal, 0, nil, nil), "write tok")

    # 1. Execucao Referencia E6 (despachada diretamente da CPU)
    var ulongOffEmbd = cast[uint64](offEmbd)
    checkClLocal(clSetKernelArg(kEmbedE6, 0, sizeof(cl_mem).csize_t, addr bufOutE6), "setArg E6 0")
    checkClLocal(clSetKernelArg(kEmbedE6, 1, sizeof(cl_mem).csize_t, addr weightsVramBuf), "setArg E6 1")
    checkClLocal(clSetKernelArg(kEmbedE6, 2, sizeof(uint64).csize_t, addr ulongOffEmbd), "setArg E6 2")
    checkClLocal(clSetKernelArg(kEmbedE6, 3, sizeof(cl_mem).csize_t, addr bufTokenId), "setArg E6 3")
    var gwsE6: csize_t = DIM
    var lwsE6: csize_t = 64
    checkClLocal(clEnqueueNDRangeKernel(hostQueue, kEmbedE6, 1, nil, addr gwsE6, addr lwsE6, 0, nil, nil), "enqueue E6")
    checkClLocal(clFinish(hostQueue), "finish E6")

    # 2. Execucao F1.2A Device Enqueue (1 despacho da CPU disparando o filho na GPU)
    var zeroStatus: int32 = -999
    checkClLocal(clEnqueueWriteBuffer(hostQueue, bufStatus, 1, 0, sizeof(int32).csize_t, addr zeroStatus, 0, nil, nil), "write status")
    checkClLocal(clSetKernelArg(kParentEmbed, 0, sizeof(cl_mem).csize_t, addr bufOutF1), "setArg F1 0")
    checkClLocal(clSetKernelArg(kParentEmbed, 1, sizeof(cl_mem).csize_t, addr weightsVramBuf), "setArg F1 1")
    checkClLocal(clSetKernelArg(kParentEmbed, 2, sizeof(uint64).csize_t, addr ulongOffEmbd), "setArg F1 2")
    checkClLocal(clSetKernelArg(kParentEmbed, 3, sizeof(cl_mem).csize_t, addr bufTokenId), "setArg F1 3")
    checkClLocal(clSetKernelArg(kParentEmbed, 4, sizeof(cl_mem).csize_t, addr bufStatus), "setArg F1 4")

    var gwsF1: csize_t = 1
    var lwsF1: csize_t = 1
    let t0 = cpuTime()
    checkClLocal(clEnqueueNDRangeKernel(hostQueue, kParentEmbed, 1, nil, addr gwsF1, addr lwsF1, 0, nil, nil), "enqueue parent F1")
    checkClLocal(clFinish(hostQueue), "finish F1")
    let t1 = cpuTime()

    # Leitura dos resultados
    var statusVal: int32 = -999
    checkClLocal(clEnqueueReadBuffer(hostQueue, bufStatus, 1, 0, sizeof(int32).csize_t, addr statusVal, 0, nil, nil), "read status")

    var outE6: array[DIM, float32]
    var outF1: array[DIM, float32]
    checkClLocal(clEnqueueReadBuffer(hostQueue, bufOutE6, 1, 0, (DIM * sizeof(float32)).csize_t, addr outE6[0], 0, nil, nil), "read E6")
    checkClLocal(clEnqueueReadBuffer(hostQueue, bufOutF1, 1, 0, (DIM * sizeof(float32)).csize_t, addr outF1[0], 0, nil, nil), "read F1")

    # Comparacao estrita
    var maxDiff: float32 = 0.0
    var sumDiff: float64 = 0.0
    var nanCount = 0

    for i in 0 ..< DIM:
      if outF1[i].classify in {fcNan, fcInf, fcNegInf}:
        nanCount.inc
      let diff = abs(outF1[i] - outE6[i])
      if diff > maxDiff: maxDiff = diff
      sumDiff += diff

    let mae = sumDiff / DIM.float64
    echo "  Status Enqueue: ", statusVal
    echo "  Max Diff (L_inf): ", maxDiff
    echo "  MAE: ", mae
    echo "  NaNs/Infs: ", nanCount
    echo "  Latencia: ", (t1 - t0) * 1000.0, " ms"

    let passScen = statusVal == CLK_SUCCESS and maxDiff == 0.0 and nanCount == 0
    echo "  Resultado Token ", tok, ": ", (if passScen: "PASS (Identidade Exata)" else: "FAIL")

    subgateJson["scenarios"].add(%*{
      "token_id": tok,
      "enqueue_status": statusVal,
      "max_diff_linf": maxDiff,
      "mae": mae,
      "nan_count": nanCount,
      "latency_ms": (t1 - t0) * 1000.0,
      "pass": passScen
    })

  var allPass = true
  for s in subgateJson["scenarios"]:
    if not s["pass"].getBool(): allPass = false

  subgateJson["verdict"] = %(if allPass: "PASS TOTAL" else: "FAIL")

  writeFile("GPU-LLM-011/metrics/f1_2a_embed_metrics.json", pretty(subgateJson))
  echo "Metricas gravadas em GPU-LLM-011/metrics/f1_2a_embed_metrics.json"

  # Cleanup
  checkClLocal(clReleaseKernel(kEmbedE6), "release kEmbedE6")
  checkClLocal(clReleaseKernel(kParentEmbed), "release kParentEmbed")
  checkClLocal(clReleaseMemObject(bufOutE6), "release bufOutE6")
  checkClLocal(clReleaseMemObject(bufOutF1), "release bufOutF1")
  checkClLocal(clReleaseMemObject(bufTokenId), "release bufTokenId")
  checkClLocal(clReleaseMemObject(bufStatus), "release bufStatus")
  checkClLocal(clReleaseMemObject(weightsVramBuf), "release weightsVramBuf")
  checkClLocal(clReleaseProgram(progE6), "release progE6")
  checkClLocal(clReleaseProgram(progF1), "release progF1")
  checkClLocal(clReleaseCommandQueue(devQueue), "release devQueue")
  checkClLocal(clReleaseCommandQueue(hostQueue), "release hostQueue")
  checkClLocal(clReleaseContext(ctx), "release ctx")

  echo "=== F1.2A Concluido com Veredito: ", (if allPass: "PASS TOTAL" else: "FAIL"), " ==="

when isMainModule:
  main()
