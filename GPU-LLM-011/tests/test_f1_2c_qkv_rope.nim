# Harness de Validacao F1.2C: QKV Fused + RoPE via Device Enqueue vs E6
import opencl_f_wrapper, ../../src/gguf_reader
import std/[streams, times, tables, strutils, os, math, json]

proc checkClLocal(err: cl_int, op: string) =
  if err != CL_SUCCESS:
    echo "FALHA OpenCL em ", op, ": erro ", err
    quit(1)

proc main() =
  echo "=== GPU-LLM-011: Subgate F1.2C — QKV Fused + RoPE (Device Enqueue vs E6) ==="
  if not initOpenCL2():
    echo "FALHA: Nao foi possivel carregar OpenCL 2.0"
    quit(1)

  let modelPath = "models/tinyllama-1.1b-chat-v1.0.Q8_0.gguf"
  let modelInfo = inspectLlamaGguf(modelPath)

  let offQ = modelInfo.dataOffset + modelInfo.tensors["blk.0.attn_q.weight"].offset
  let offK = modelInfo.dataOffset + modelInfo.tensors["blk.0.attn_k.weight"].offset
  let offV = modelInfo.dataOffset + modelInfo.tensors["blk.0.attn_v.weight"].offset
  echo "Offsets: offQ=", offQ, ", offK=", offK, ", offV=", offV
  let sizeQ = modelInfo.tensors["blk.0.attn_q.weight"].sizeBytes
  let sizeK = modelInfo.tensors["blk.0.attn_k.weight"].sizeBytes
  let sizeV = modelInfo.tensors["blk.0.attn_v.weight"].sizeBytes

  var numPlatforms: cl_uint = 0
  checkClLocal(clGetPlatformIDs(0, nil, addr numPlatforms), "clGetPlatformIDs")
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

  # Aloca buffer de pesos para cobrir Q, K, V da camada 0
  let maxWeightEnd = max(offQ + sizeQ, max(offK + sizeK, offV + sizeV))
  let weightsVramBuf = clCreateBuffer(ctx, CL_MEM_READ_WRITE, csize_t(maxWeightEnd), nil, addr err)
  checkClLocal(err, "clCreateBuffer weightsVramBuf")

  var fs = openFileStream(modelPath, fmRead)
  # Upload Q
  fs.setPosition(int(offQ))
  var qData = newSeq[uint8](sizeQ)
  discard fs.readData(addr qData[0], int(sizeQ))
  checkClLocal(clEnqueueWriteBuffer(hostQueue, weightsVramBuf, 1, csize_t(offQ), csize_t(sizeQ), addr qData[0], 0, nil, nil), "upload Q")
  # Upload K
  fs.setPosition(int(offK))
  var kData = newSeq[uint8](sizeK)
  discard fs.readData(addr kData[0], int(sizeK))
  checkClLocal(clEnqueueWriteBuffer(hostQueue, weightsVramBuf, 1, csize_t(offK), csize_t(sizeK), addr kData[0], 0, nil, nil), "upload K")
  # Upload V
  fs.setPosition(int(offV))
  var vData = newSeq[uint8](sizeV)
  discard fs.readData(addr vData[0], int(sizeV))
  checkClLocal(clEnqueueWriteBuffer(hostQueue, weightsVramBuf, 1, csize_t(offV), csize_t(sizeV), addr vData[0], 0, nil, nil), "upload V")
  fs.close()
  checkClLocal(clFinish(hostQueue), "clFinish uploads")

  # Compila Programas E6 e F1.2C
  let e6Source = readFile("kernels/tinyllama_phase_e6.cl")
  var e6SrcCString = cstring(e6Source)
  var e6SrcLen = e6Source.len.csize_t
  let progE6 = clCreateProgramWithSource(ctx, 1, cast[cstringArray](addr e6SrcCString), addr e6SrcLen, addr err)
  checkClLocal(err, "progE6")
  checkClLocal(clBuildProgram(progE6, 1, addr dev, nil, nil, nil), "build E6")
  let kQkvE6 = clCreateKernel(progE6, "k_matmul_qkv_fused_e6", addr err)
  let kRopeE6 = clCreateKernel(progE6, "k_rope_e6", addr err)

  let f1Source = readFile("GPU-LLM-011/kernels/f1_2c_qkv_rope.cl")
  var f1SrcCString = cstring(f1Source)
  var f1SrcLen = f1Source.len.csize_t
  let progF1 = clCreateProgramWithSource(ctx, 1, cast[cstringArray](addr f1SrcCString), addr f1SrcLen, addr err)
  checkClLocal(err, "progF1")
  checkClLocal(clBuildProgram(progF1, 1, addr dev, "-cl-std=CL2.0", nil, nil), "build F1")
  let kParentQkvRope = clCreateKernel(progF1, "parent_qkv_rope_start", addr err)

  const DIM = 2048
  const HEAD_DIM = 64
  const NUM_HEADS = 32
  const NUM_KV_HEADS = 4
  const MAX_CONTEXT = 512

  var bufX = clCreateBuffer(ctx, CL_MEM_READ_WRITE, (DIM * sizeof(float32)).csize_t, nil, addr err)
  var bufQ_E6 = clCreateBuffer(ctx, CL_MEM_READ_WRITE, (DIM * sizeof(float32)).csize_t, nil, addr err)
  var bufK_E6 = clCreateBuffer(ctx, CL_MEM_READ_WRITE, (256 * sizeof(float32)).csize_t, nil, addr err)
  var bufV_E6 = clCreateBuffer(ctx, CL_MEM_READ_WRITE, (256 * sizeof(float32)).csize_t, nil, addr err)
  var bufKvCache_E6 = clCreateBuffer(ctx, CL_MEM_READ_WRITE, (22 * 2 * MAX_CONTEXT * NUM_KV_HEADS * HEAD_DIM * sizeof(float32)).csize_t, nil, addr err)

  var bufQ_F1 = clCreateBuffer(ctx, CL_MEM_READ_WRITE, (DIM * sizeof(float32)).csize_t, nil, addr err)
  var bufK_F1 = clCreateBuffer(ctx, CL_MEM_READ_WRITE, (256 * sizeof(float32)).csize_t, nil, addr err)
  var bufV_F1 = clCreateBuffer(ctx, CL_MEM_READ_WRITE, (256 * sizeof(float32)).csize_t, nil, addr err)
  var bufKvCache_F1 = clCreateBuffer(ctx, CL_MEM_READ_WRITE, (22 * 2 * MAX_CONTEXT * NUM_KV_HEADS * HEAD_DIM * sizeof(float32)).csize_t, nil, addr err)
  var bufStatus = clCreateBuffer(ctx, CL_MEM_READ_WRITE, (2 * sizeof(int32)).csize_t, nil, addr err)

  # Entrada X com valores normalizados
  var inputX: array[DIM, float32]
  for i in 0 ..< DIM: inputX[i] = sin(i.float32 * 0.02f) * 0.5f
  checkClLocal(clEnqueueWriteBuffer(hostQueue, bufX, 1, 0, (DIM * sizeof(float32)).csize_t, addr inputX[0], 0, nil, nil), "write X")

  var inDimInt: int32 = DIM.int32
  var layerIdx: int32 = 0
  var currentPos: int32 = 7 # Posição 7 de contexto

  # 1. Execucao Referencia E6 (CPU despacha QKV e depois RoPE)
  var uOffQ = cast[uint64](offQ)
  var uOffK = cast[uint64](offK)
  var uOffV = cast[uint64](offV)
  checkClLocal(clSetKernelArg(kQkvE6, 0, sizeof(cl_mem).csize_t, addr bufQ_E6), "arg 0")
  checkClLocal(clSetKernelArg(kQkvE6, 1, sizeof(cl_mem).csize_t, addr bufK_E6), "arg 1")
  checkClLocal(clSetKernelArg(kQkvE6, 2, sizeof(cl_mem).csize_t, addr bufV_E6), "arg 2")
  checkClLocal(clSetKernelArg(kQkvE6, 3, sizeof(cl_mem).csize_t, addr bufX), "arg 3")
  checkClLocal(clSetKernelArg(kQkvE6, 4, sizeof(cl_mem).csize_t, addr weightsVramBuf), "arg 4")
  checkClLocal(clSetKernelArg(kQkvE6, 5, sizeof(uint64).csize_t, addr uOffQ), "arg 5")
  checkClLocal(clSetKernelArg(kQkvE6, 6, sizeof(uint64).csize_t, addr uOffK), "arg 6")
  checkClLocal(clSetKernelArg(kQkvE6, 7, sizeof(uint64).csize_t, addr uOffV), "arg 7")
  checkClLocal(clSetKernelArg(kQkvE6, 8, sizeof(int32).csize_t, addr inDimInt), "arg 8")

  var gwsQkv: csize_t = 2560
  var lwsQkv: csize_t = 256
  checkClLocal(clEnqueueNDRangeKernel(hostQueue, kQkvE6, 1, nil, addr gwsQkv, addr lwsQkv, 0, nil, nil), "enq QKV E6")

  checkClLocal(clSetKernelArg(kRopeE6, 0, sizeof(cl_mem).csize_t, addr bufQ_E6), "arg 0")
  checkClLocal(clSetKernelArg(kRopeE6, 1, sizeof(cl_mem).csize_t, addr bufK_E6), "arg 1")
  checkClLocal(clSetKernelArg(kRopeE6, 2, sizeof(cl_mem).csize_t, addr bufV_E6), "arg 2")
  checkClLocal(clSetKernelArg(kRopeE6, 3, sizeof(cl_mem).csize_t, addr bufKvCache_E6), "arg 3")
  checkClLocal(clSetKernelArg(kRopeE6, 4, sizeof(int32).csize_t, addr layerIdx), "arg 4")
  checkClLocal(clSetKernelArg(kRopeE6, 5, sizeof(int32).csize_t, addr currentPos), "arg 5")
  var gwsRope: csize_t = NUM_HEADS
  var lwsRope: csize_t = NUM_HEADS
  checkClLocal(clEnqueueNDRangeKernel(hostQueue, kRopeE6, 1, nil, addr gwsRope, addr lwsRope, 0, nil, nil), "enq RoPE E6")
  checkClLocal(clFinish(hostQueue), "finish E6")

  # 2. Execucao F1.2C (CPU despacha 1 unico kernel pai que orquestra QKV -> RoPE na GPU via evento)
  var initStatus: array[2, int32] = [-999.int32, -999.int32]
  checkClLocal(clEnqueueWriteBuffer(hostQueue, bufStatus, 1, 0, (2 * sizeof(int32)).csize_t, addr initStatus[0], 0, nil, nil), "stat")

  checkClLocal(clSetKernelArg(kParentQkvRope, 0, sizeof(cl_mem).csize_t, addr bufQ_F1), "arg 0")
  checkClLocal(clSetKernelArg(kParentQkvRope, 1, sizeof(cl_mem).csize_t, addr bufK_F1), "arg 1")
  checkClLocal(clSetKernelArg(kParentQkvRope, 2, sizeof(cl_mem).csize_t, addr bufV_F1), "arg 2")
  checkClLocal(clSetKernelArg(kParentQkvRope, 3, sizeof(cl_mem).csize_t, addr bufX), "arg 3")
  checkClLocal(clSetKernelArg(kParentQkvRope, 4, sizeof(cl_mem).csize_t, addr weightsVramBuf), "arg 4")
  checkClLocal(clSetKernelArg(kParentQkvRope, 5, sizeof(uint64).csize_t, addr uOffQ), "arg 5")
  checkClLocal(clSetKernelArg(kParentQkvRope, 6, sizeof(uint64).csize_t, addr uOffK), "arg 6")
  checkClLocal(clSetKernelArg(kParentQkvRope, 7, sizeof(uint64).csize_t, addr uOffV), "arg 7")
  checkClLocal(clSetKernelArg(kParentQkvRope, 8, sizeof(int32).csize_t, addr inDimInt), "arg 8")
  checkClLocal(clSetKernelArg(kParentQkvRope, 9, sizeof(cl_mem).csize_t, addr bufKvCache_F1), "arg 9")
  checkClLocal(clSetKernelArg(kParentQkvRope, 10, sizeof(int32).csize_t, addr layerIdx), "arg 10")
  checkClLocal(clSetKernelArg(kParentQkvRope, 11, sizeof(int32).csize_t, addr currentPos), "arg 11")
  checkClLocal(clSetKernelArg(kParentQkvRope, 12, sizeof(cl_mem).csize_t, addr bufStatus), "arg 12")

  var gwsParent: csize_t = 1
  var lwsParent: csize_t = 1
  let t0 = cpuTime()
  checkClLocal(clEnqueueNDRangeKernel(hostQueue, kParentQkvRope, 1, nil, addr gwsParent, addr lwsParent, 0, nil, nil), "enq parent F1")
  checkClLocal(clFinish(hostQueue), "finish F1")
  let t1 = cpuTime()

  var finalStatus: array[2, int32]
  checkClLocal(clEnqueueReadBuffer(hostQueue, bufStatus, 1, 0, (2 * sizeof(int32)).csize_t, addr finalStatus[0], 0, nil, nil), "read stat")

  # Leitura dos resultados
  var q_E6: array[DIM, float32]
  var q_F1: array[DIM, float32]
  var k_E6: array[256, float32]
  var k_F1: array[256, float32]
  var v_E6: array[256, float32]
  var v_F1: array[256, float32]
  checkClLocal(clEnqueueReadBuffer(hostQueue, bufQ_E6, 1, 0, (DIM * sizeof(float32)).csize_t, addr q_E6[0], 0, nil, nil), "read Q E6")
  checkClLocal(clEnqueueReadBuffer(hostQueue, bufQ_F1, 1, 0, (DIM * sizeof(float32)).csize_t, addr q_F1[0], 0, nil, nil), "read Q F1")
  checkClLocal(clEnqueueReadBuffer(hostQueue, bufK_E6, 1, 0, (256 * sizeof(float32)).csize_t, addr k_E6[0], 0, nil, nil), "read K E6")
  checkClLocal(clEnqueueReadBuffer(hostQueue, bufK_F1, 1, 0, (256 * sizeof(float32)).csize_t, addr k_F1[0], 0, nil, nil), "read K F1")
  checkClLocal(clEnqueueReadBuffer(hostQueue, bufV_E6, 1, 0, (256 * sizeof(float32)).csize_t, addr v_E6[0], 0, nil, nil), "read V E6")
  checkClLocal(clEnqueueReadBuffer(hostQueue, bufV_F1, 1, 0, (256 * sizeof(float32)).csize_t, addr v_F1[0], 0, nil, nil), "read V F1")

  echo "Q E6 [0..3]: ", q_E6[0], ", ", q_E6[1], ", ", q_E6[2], ", ", q_E6[3]
  echo "Q F1 [0..3]: ", q_F1[0], ", ", q_F1[1], ", ", q_F1[2], ", ", q_F1[3]
  echo "V E6 [0..3]: ", v_E6[0], ", ", v_E6[1], ", ", v_E6[2], ", ", v_E6[3]
  echo "V F1 [0..3]: ", v_F1[0], ", ", v_F1[1], ", ", v_F1[2], ", ", v_F1[3]

  var maxDiffQ: float32 = 0.0
  var sumDiffQ: float64 = 0.0
  var nanCount = 0

  for i in 0 ..< DIM:
    if q_F1[i].classify in {fcNan, fcInf, fcNegInf}: nanCount.inc
    let d = abs(q_F1[i] - q_E6[i])
    if d > maxDiffQ: maxDiffQ = d
    sumDiffQ += d
  let maeQ = sumDiffQ / DIM.float64

  echo "  Status QKV Enqueue: ", finalStatus[0], " | RoPE Enqueue: ", finalStatus[1]
  echo "  Max Diff Q (L_inf): ", maxDiffQ
  echo "  MAE Q: ", maeQ
  echo "  NaNs/Infs: ", nanCount
  echo "  Latencia: ", (t1 - t0) * 1000.0, " ms"

  let passScen = finalStatus[0] == CLK_SUCCESS and finalStatus[1] == CLK_SUCCESS and maxDiffQ == 0.0 and nanCount == 0
  echo "  Resultado Subgate F1.2C: ", (if passScen: "PASS (Identidade Exata)" else: "FAIL")

  let subgateJson = %*{
    "gate": "F1.2C",
    "target": "QKV Fused + RoPE Device-Enqueue vs E6",
    "timestamp": $now(),
    "qkv_status": finalStatus[0],
    "rope_status": finalStatus[1],
    "max_diff_linf": maxDiffQ,
    "mae": maeQ,
    "nan_count": nanCount,
    "latency_ms": (t1 - t0) * 1000.0,
    "pass": passScen,
    "verdict": (if passScen: "PASS TOTAL" else: "FAIL")
  }

  writeFile("GPU-LLM-011/metrics/f1_2c_qkv_rope_metrics.json", pretty(subgateJson))
  echo "Metricas salvas em GPU-LLM-011/metrics/f1_2c_qkv_rope_metrics.json"

  # Cleanup
  checkClLocal(clReleaseKernel(kQkvE6), "rel")
  checkClLocal(clReleaseKernel(kRopeE6), "rel")
  checkClLocal(clReleaseKernel(kParentQkvRope), "rel")
  checkClLocal(clReleaseMemObject(bufX), "rel")
  checkClLocal(clReleaseMemObject(bufQ_E6), "rel")
  checkClLocal(clReleaseMemObject(bufK_E6), "rel")
  checkClLocal(clReleaseMemObject(bufV_E6), "rel")
  checkClLocal(clReleaseMemObject(bufKvCache_E6), "rel")
  checkClLocal(clReleaseMemObject(bufQ_F1), "rel")
  checkClLocal(clReleaseMemObject(bufK_F1), "rel")
  checkClLocal(clReleaseMemObject(bufV_F1), "rel")
  checkClLocal(clReleaseMemObject(bufKvCache_F1), "rel")
  checkClLocal(clReleaseMemObject(bufStatus), "rel")
  checkClLocal(clReleaseMemObject(weightsVramBuf), "rel")
  checkClLocal(clReleaseProgram(progE6), "rel")
  checkClLocal(clReleaseProgram(progF1), "rel")
  checkClLocal(clReleaseCommandQueue(devQueue), "rel")
  checkClLocal(clReleaseCommandQueue(hostQueue), "rel")
  checkClLocal(clReleaseContext(ctx), "rel")

when isMainModule:
  main()
