# Harness de Validacao F1.2B: RMSNorm Real via Device Enqueue vs E6
import opencl_f_wrapper, ../../src/gguf_reader
import std/[streams, times, tables, strutils, os, math, json]

proc checkClLocal(err: cl_int, op: string) =
  if err != CL_SUCCESS:
    echo "FALHA OpenCL em ", op, ": erro ", err
    quit(1)

proc main() =
  echo "=== GPU-LLM-011: Subgate F1.2B — RMSNorm Real (Device Enqueue vs E6) ==="
  if not initOpenCL2():
    echo "FALHA: Nao foi possivel carregar OpenCL 2.0"
    quit(1)

  let modelPath = "models/tinyllama-1.1b-chat-v1.0.Q8_0.gguf"
  let modelInfo = inspectLlamaGguf(modelPath)
  let normTensorName = "blk.0.attn_norm.weight"
  let offNorm = modelInfo.dataOffset + modelInfo.tensors[normTensorName].offset
  let normSize = modelInfo.tensors[normTensorName].sizeBytes
  echo "Offset ", normTensorName, ": ", offNorm, " (", normSize, " bytes)"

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

  var err: cl_int = 0
  let ctx = clCreateContext(nil, 1, addr dev, nil, nil, addr err)
  checkClLocal(err, "clCreateContext")
  let hostQueue = clCreateCommandQueue(ctx, dev, 0, addr err)
  checkClLocal(err, "clCreateCommandQueue host")

  var queueProps: array[5, cl_queue_properties]
  queueProps[0] = CL_QUEUE_PROPERTIES
  queueProps[1] = (CL_QUEUE_ON_DEVICE or CL_QUEUE_ON_DEVICE_DEFAULT or CL_QUEUE_OUT_OF_ORDER_EXEC_MODE_ENABLE).cl_queue_properties
  queueProps[2] = CL_QUEUE_SIZE
  queueProps[3] = 262144
  queueProps[4] = 0
  let devQueue = clCreateCommandQueueWithProperties(ctx, dev, addr queueProps[0], addr err)
  checkClLocal(err, "clCreateCommandQueueWithProperties devQueue")

  # Upload dos pesos de norm
  let totalWeightsBufSize = csize_t(offNorm + normSize)
  let weightsVramBuf = clCreateBuffer(ctx, CL_MEM_READ_WRITE, totalWeightsBufSize, nil, addr err)
  checkClLocal(err, "clCreateBuffer weightsVramBuf")

  var fs = openFileStream(modelPath, fmRead)
  fs.setPosition(int(offNorm))
  var normData = newSeq[uint8](normSize)
  discard fs.readData(addr normData[0], int(normSize))
  fs.close()
  checkClLocal(clEnqueueWriteBuffer(hostQueue, weightsVramBuf, 1, csize_t(offNorm), csize_t(normSize), addr normData[0], 0, nil, nil), "upload norm")

  # Compila Programas E6 e F1.2B
  let e6Source = readFile("kernels/tinyllama_phase_e6.cl")
  var e6SrcCString = cstring(e6Source)
  var e6SrcLen = e6Source.len.csize_t
  let progE6 = clCreateProgramWithSource(ctx, 1, cast[cstringArray](addr e6SrcCString), addr e6SrcLen, addr err)
  checkClLocal(err, "progE6")
  checkClLocal(clBuildProgram(progE6, 1, addr dev, nil, nil, nil), "build E6")
  let kNormE6 = clCreateKernel(progE6, "k_rmsnorm_e6", addr err)
  checkClLocal(err, "kNormE6")

  let f1Source = readFile("GPU-LLM-011/kernels/f1_2b_rmsnorm.cl")
  var f1SrcCString = cstring(f1Source)
  var f1SrcLen = f1Source.len.csize_t
  let progF1 = clCreateProgramWithSource(ctx, 1, cast[cstringArray](addr f1SrcCString), addr f1SrcLen, addr err)
  checkClLocal(err, "progF1")
  checkClLocal(clBuildProgram(progF1, 1, addr dev, "-cl-std=CL2.0", nil, nil), "build F1")
  let kParentNorm = clCreateKernel(progF1, "parent_rmsnorm_start", addr err)
  checkClLocal(err, "kParentNorm")

  const DIM = 2048
  var bufIn = clCreateBuffer(ctx, CL_MEM_READ_WRITE, (DIM * sizeof(float32)).csize_t, nil, addr err)
  var bufOutE6 = clCreateBuffer(ctx, CL_MEM_READ_WRITE, (DIM * sizeof(float32)).csize_t, nil, addr err)
  var bufOutF1 = clCreateBuffer(ctx, CL_MEM_READ_WRITE, (DIM * sizeof(float32)).csize_t, nil, addr err)
  var bufStatus = clCreateBuffer(ctx, CL_MEM_READ_WRITE, sizeof(int32).csize_t, nil, addr err)

  # Preenche entrada de teste com valores realistas (nao zero)
  var inputVec: array[DIM, float32]
  for i in 0 ..< DIM:
    inputVec[i] = sin(i.float32 * 0.05f) + 0.1f * cos(i.float32 * 0.1f)
  checkClLocal(clEnqueueWriteBuffer(hostQueue, bufIn, 1, 0, (DIM * sizeof(float32)).csize_t, addr inputVec[0], 0, nil, nil), "write in")

  # 1. Execucao Referencia E6
  var ulongOffNorm = cast[uint64](offNorm)
  var dimInt: int32 = DIM.int32
  checkClLocal(clSetKernelArg(kNormE6, 0, sizeof(cl_mem).csize_t, addr bufOutE6), "arg E6 0")
  checkClLocal(clSetKernelArg(kNormE6, 1, sizeof(cl_mem).csize_t, addr bufIn), "arg E6 1")
  checkClLocal(clSetKernelArg(kNormE6, 2, sizeof(cl_mem).csize_t, addr weightsVramBuf), "arg E6 2")
  checkClLocal(clSetKernelArg(kNormE6, 3, sizeof(uint64).csize_t, addr ulongOffNorm), "arg E6 3")
  checkClLocal(clSetKernelArg(kNormE6, 4, sizeof(int32).csize_t, addr dimInt), "arg E6 4")
  var gwsE6: csize_t = DIM
  var lwsE6: csize_t = 64
  checkClLocal(clEnqueueNDRangeKernel(hostQueue, kNormE6, 1, nil, addr gwsE6, addr lwsE6, 0, nil, nil), "enqueue E6")
  checkClLocal(clFinish(hostQueue), "finish E6")

  # 2. Execucao F1.2B Device Enqueue
  var initStatus: int32 = -999
  checkClLocal(clEnqueueWriteBuffer(hostQueue, bufStatus, 1, 0, sizeof(int32).csize_t, addr initStatus, 0, nil, nil), "write stat")
  checkClLocal(clSetKernelArg(kParentNorm, 0, sizeof(cl_mem).csize_t, addr bufOutF1), "arg F1 0")
  checkClLocal(clSetKernelArg(kParentNorm, 1, sizeof(cl_mem).csize_t, addr bufIn), "arg F1 1")
  checkClLocal(clSetKernelArg(kParentNorm, 2, sizeof(cl_mem).csize_t, addr weightsVramBuf), "arg F1 2")
  checkClLocal(clSetKernelArg(kParentNorm, 3, sizeof(uint64).csize_t, addr ulongOffNorm), "arg F1 3")
  checkClLocal(clSetKernelArg(kParentNorm, 4, sizeof(int32).csize_t, addr dimInt), "arg F1 4")
  checkClLocal(clSetKernelArg(kParentNorm, 5, sizeof(cl_mem).csize_t, addr bufStatus), "arg F1 5")

  var gwsF1: csize_t = 1
  var lwsF1: csize_t = 1
  let t0 = cpuTime()
  checkClLocal(clEnqueueNDRangeKernel(hostQueue, kParentNorm, 1, nil, addr gwsF1, addr lwsF1, 0, nil, nil), "enqueue F1")
  checkClLocal(clFinish(hostQueue), "finish F1")
  let t1 = cpuTime()

  var finalStatus: int32 = -999
  checkClLocal(clEnqueueReadBuffer(hostQueue, bufStatus, 1, 0, sizeof(int32).csize_t, addr finalStatus, 0, nil, nil), "read stat")

  var outE6: array[DIM, float32]
  var outF1: array[DIM, float32]
  checkClLocal(clEnqueueReadBuffer(hostQueue, bufOutE6, 1, 0, (DIM * sizeof(float32)).csize_t, addr outE6[0], 0, nil, nil), "read E6")
  checkClLocal(clEnqueueReadBuffer(hostQueue, bufOutF1, 1, 0, (DIM * sizeof(float32)).csize_t, addr outF1[0], 0, nil, nil), "read F1")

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
  echo "  Status Enqueue: ", finalStatus
  echo "  Max Diff (L_inf): ", maxDiff
  echo "  MAE: ", mae
  echo "  NaNs/Infs: ", nanCount
  echo "  Latencia: ", (t1 - t0) * 1000.0, " ms"

  let passScen = finalStatus == CLK_SUCCESS and maxDiff == 0.0 and nanCount == 0
  echo "  Resultado Subgate F1.2B: ", (if passScen: "PASS (Identidade Exata)" else: "FAIL")

  let subgateJson = %*{
    "gate": "F1.2B",
    "target": "RMSNorm Real Device-Enqueue vs E6",
    "timestamp": $now(),
    "enqueue_status": finalStatus,
    "max_diff_linf": maxDiff,
    "mae": mae,
    "nan_count": nanCount,
    "latency_ms": (t1 - t0) * 1000.0,
    "pass": passScen,
    "verdict": (if passScen: "PASS TOTAL" else: "FAIL")
  }

  writeFile("GPU-LLM-011/metrics/f1_2b_rmsnorm_metrics.json", pretty(subgateJson))
  echo "Metricas salvas em GPU-LLM-011/metrics/f1_2b_rmsnorm_metrics.json"

  # Cleanup
  checkClLocal(clReleaseKernel(kNormE6), "rel kNormE6")
  checkClLocal(clReleaseKernel(kParentNorm), "rel kParentNorm")
  checkClLocal(clReleaseMemObject(bufIn), "rel bufIn")
  checkClLocal(clReleaseMemObject(bufOutE6), "rel bufOutE6")
  checkClLocal(clReleaseMemObject(bufOutF1), "rel bufOutF1")
  checkClLocal(clReleaseMemObject(bufStatus), "rel bufStatus")
  checkClLocal(clReleaseMemObject(weightsVramBuf), "rel weightsVramBuf")
  checkClLocal(clReleaseProgram(progE6), "rel progE6")
  checkClLocal(clReleaseProgram(progF1), "rel progF1")
  checkClLocal(clReleaseCommandQueue(devQueue), "rel devQueue")
  checkClLocal(clReleaseCommandQueue(hostQueue), "rel hostQueue")
  checkClLocal(clReleaseContext(ctx), "rel ctx")

when isMainModule:
  main()
