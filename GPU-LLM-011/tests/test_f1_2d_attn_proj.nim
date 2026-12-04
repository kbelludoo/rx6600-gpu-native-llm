# Harness de Validacao F1.2D: Attention GQA + Projecao Output via Device Enqueue vs E6
import opencl_f_wrapper, ../../src/gguf_reader
import std/[streams, times, tables, strutils, os, math, json]

proc checkClLocal(err: cl_int, op: string) =
  if err != CL_SUCCESS:
    echo "FALHA OpenCL em ", op, ": erro ", err
    quit(1)

proc main() =
  echo "=== GPU-LLM-011: Subgate F1.2D — Attention + Projecao Output (Device Enqueue vs E6) ==="
  if not initOpenCL2():
    echo "FALHA: Nao foi possivel carregar OpenCL 2.0"
    quit(1)

  let modelPath = "models/tinyllama-1.1b-chat-v1.0.Q8_0.gguf"
  let modelInfo = inspectLlamaGguf(modelPath)

  let offAttnOut = modelInfo.dataOffset + modelInfo.tensors["blk.0.attn_output.weight"].offset
  let sizeAttnOut = modelInfo.tensors["blk.0.attn_output.weight"].sizeBytes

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

  let weightsVramBuf = clCreateBuffer(ctx, CL_MEM_READ_WRITE, csize_t(offAttnOut + sizeAttnOut), nil, addr err)
  checkClLocal(err, "clCreateBuffer weightsVramBuf")

  var fs = openFileStream(modelPath, fmRead)
  fs.setPosition(int(offAttnOut))
  var attnOutData = newSeq[uint8](sizeAttnOut)
  discard fs.readData(addr attnOutData[0], int(sizeAttnOut))
  fs.close()
  checkClLocal(clEnqueueWriteBuffer(hostQueue, weightsVramBuf, 1, csize_t(offAttnOut), csize_t(sizeAttnOut), addr attnOutData[0], 0, nil, nil), "upload attn_output")
  checkClLocal(clFinish(hostQueue), "clFinish upload")

  let e6Source = readFile("kernels/tinyllama_phase_e6.cl")
  var e6SrcCString = cstring(e6Source)
  var e6SrcLen = e6Source.len.csize_t
  let progE6 = clCreateProgramWithSource(ctx, 1, cast[cstringArray](addr e6SrcCString), addr e6SrcLen, addr err)
  checkClLocal(clBuildProgram(progE6, 1, addr dev, nil, nil, nil), "build E6")
  let kAttnE6 = clCreateKernel(progE6, "k_gqa_attention_parallel_e6", addr err)
  let kMatmulE6 = clCreateKernel(progE6, "k_matmul_q8_e6", addr err)

  let f1Source = readFile("GPU-LLM-011/kernels/f1_2d_attn_proj.cl")
  var f1SrcCString = cstring(f1Source)
  var f1SrcLen = f1Source.len.csize_t
  let progF1 = clCreateProgramWithSource(ctx, 1, cast[cstringArray](addr f1SrcCString), addr f1SrcLen, addr err)
  checkClLocal(clBuildProgram(progF1, 1, addr dev, "-cl-std=CL2.0", nil, nil), "build F1")
  let kParentAttnProj = clCreateKernel(progF1, "parent_attn_proj_start", addr err)

  const DIM = 2048
  const HEAD_DIM = 64
  const NUM_HEADS = 32
  const NUM_KV_HEADS = 4
  const MAX_CONTEXT = 512

  var bufQ = clCreateBuffer(ctx, CL_MEM_READ_WRITE, (DIM * sizeof(float32)).csize_t, nil, addr err)
  var bufKvCache = clCreateBuffer(ctx, CL_MEM_READ_WRITE, (22 * 2 * MAX_CONTEXT * NUM_KV_HEADS * HEAD_DIM * sizeof(float32)).csize_t, nil, addr err)

  var bufAttOut_E6 = clCreateBuffer(ctx, CL_MEM_READ_WRITE, (DIM * sizeof(float32)).csize_t, nil, addr err)
  var bufXProj_E6 = clCreateBuffer(ctx, CL_MEM_READ_WRITE, (DIM * sizeof(float32)).csize_t, nil, addr err)

  var bufAttOut_F1 = clCreateBuffer(ctx, CL_MEM_READ_WRITE, (DIM * sizeof(float32)).csize_t, nil, addr err)
  var bufXProj_F1 = clCreateBuffer(ctx, CL_MEM_READ_WRITE, (DIM * sizeof(float32)).csize_t, nil, addr err)
  var bufStatus = clCreateBuffer(ctx, CL_MEM_READ_WRITE, (2 * sizeof(int32)).csize_t, nil, addr err)

  # Dados de teste para Q e KV Cache
  var qInput: array[DIM, float32]
  for i in 0 ..< DIM: qInput[i] = cos(i.float32 * 0.03f) * 0.2f
  checkClLocal(clEnqueueWriteBuffer(hostQueue, bufQ, 1, 0, (DIM * sizeof(float32)).csize_t, addr qInput[0], 0, nil, nil), "write Q")

  let kvCacheTotalFloats = 22 * 2 * MAX_CONTEXT * NUM_KV_HEADS * HEAD_DIM
  var kvInit = newSeq[float32](kvCacheTotalFloats)
  for i in 0 ..< min(kvCacheTotalFloats, 50000): kvInit[i] = sin(i.float32 * 0.01f) * 0.1f
  checkClLocal(clEnqueueWriteBuffer(hostQueue, bufKvCache, 1, 0, (kvCacheTotalFloats * sizeof(float32)).csize_t, addr kvInit[0], 0, nil, nil), "write KV")

  var layerIdx: int32 = 0
  var currentPos: int32 = 5
  var dimInt: int32 = DIM.int32
  var uOffAttnOut = cast[uint64](offAttnOut)

  # 1. Execucao Referencia E6 (Attention seguida de MatMul Q8)
  checkClLocal(clSetKernelArg(kAttnE6, 0, sizeof(cl_mem).csize_t, addr bufAttOut_E6), "kAttnE6 0")
  checkClLocal(clSetKernelArg(kAttnE6, 1, sizeof(cl_mem).csize_t, addr bufQ), "kAttnE6 1")
  checkClLocal(clSetKernelArg(kAttnE6, 2, sizeof(cl_mem).csize_t, addr bufKvCache), "kAttnE6 2")
  checkClLocal(clSetKernelArg(kAttnE6, 3, sizeof(int32).csize_t, addr layerIdx), "kAttnE6 3")
  checkClLocal(clSetKernelArg(kAttnE6, 4, sizeof(int32).csize_t, addr currentPos), "kAttnE6 4")
  var gwsAttn: csize_t = 32 * 32
  var lwsAttn: csize_t = 32
  checkClLocal(clEnqueueNDRangeKernel(hostQueue, kAttnE6, 1, nil, addr gwsAttn, addr lwsAttn, 0, nil, nil), "enq Attn E6")

  checkClLocal(clSetKernelArg(kMatmulE6, 0, sizeof(cl_mem).csize_t, addr bufXProj_E6), "kMatmulE6 0")
  checkClLocal(clSetKernelArg(kMatmulE6, 1, sizeof(cl_mem).csize_t, addr bufAttOut_E6), "kMatmulE6 1")
  checkClLocal(clSetKernelArg(kMatmulE6, 2, sizeof(cl_mem).csize_t, addr weightsVramBuf), "kMatmulE6 2")
  checkClLocal(clSetKernelArg(kMatmulE6, 3, sizeof(uint64).csize_t, addr uOffAttnOut), "kMatmulE6 3")
  checkClLocal(clSetKernelArg(kMatmulE6, 4, sizeof(int32).csize_t, addr dimInt), "kMatmulE6 4")
  checkClLocal(clSetKernelArg(kMatmulE6, 5, sizeof(int32).csize_t, addr dimInt), "kMatmulE6 5")
  var gwsDim: csize_t = DIM
  var lws64: csize_t = 64
  checkClLocal(clEnqueueNDRangeKernel(hostQueue, kMatmulE6, 1, nil, addr gwsDim, addr lws64, 0, nil, nil), "enq Matmul E6")
  checkClLocal(clFinish(hostQueue), "finish E6")

  # 2. Execucao F1.2D Device Enqueue (1 despacho disparando Attention -> Proj)
  var initStatus: array[2, int32] = [-999.int32, -999.int32]
  checkClLocal(clEnqueueWriteBuffer(hostQueue, bufStatus, 1, 0, (2 * sizeof(int32)).csize_t, addr initStatus[0], 0, nil, nil), "stat")

  checkClLocal(clSetKernelArg(kParentAttnProj, 0, sizeof(cl_mem).csize_t, addr bufAttOut_F1), "arg 0")
  checkClLocal(clSetKernelArg(kParentAttnProj, 1, sizeof(cl_mem).csize_t, addr bufQ), "arg 1")
  checkClLocal(clSetKernelArg(kParentAttnProj, 2, sizeof(cl_mem).csize_t, addr bufKvCache), "arg 2")
  checkClLocal(clSetKernelArg(kParentAttnProj, 3, sizeof(int32).csize_t, addr layerIdx), "arg 3")
  checkClLocal(clSetKernelArg(kParentAttnProj, 4, sizeof(int32).csize_t, addr currentPos), "arg 4")
  checkClLocal(clSetKernelArg(kParentAttnProj, 5, sizeof(cl_mem).csize_t, addr bufXProj_F1), "arg 5")
  checkClLocal(clSetKernelArg(kParentAttnProj, 6, sizeof(cl_mem).csize_t, addr weightsVramBuf), "arg 6")
  checkClLocal(clSetKernelArg(kParentAttnProj, 7, sizeof(uint64).csize_t, addr uOffAttnOut), "arg 7")
  checkClLocal(clSetKernelArg(kParentAttnProj, 8, sizeof(int32).csize_t, addr dimInt), "arg 8")
  checkClLocal(clSetKernelArg(kParentAttnProj, 9, sizeof(cl_mem).csize_t, addr bufStatus), "arg 9")

  var gwsParent: csize_t = 1
  var lwsParent: csize_t = 1
  let t0 = cpuTime()
  checkClLocal(clEnqueueNDRangeKernel(hostQueue, kParentAttnProj, 1, nil, addr gwsParent, addr lwsParent, 0, nil, nil), "enq parent F1")
  checkClLocal(clFinish(hostQueue), "finish F1")
  let t1 = cpuTime()

  var finalStatus: array[2, int32]
  checkClLocal(clEnqueueReadBuffer(hostQueue, bufStatus, 1, 0, (2 * sizeof(int32)).csize_t, addr finalStatus[0], 0, nil, nil), "read stat")

  var xProj_E6: array[DIM, float32]
  var xProj_F1: array[DIM, float32]
  checkClLocal(clEnqueueReadBuffer(hostQueue, bufXProj_E6, 1, 0, (DIM * sizeof(float32)).csize_t, addr xProj_E6[0], 0, nil, nil), "read proj E6")
  checkClLocal(clEnqueueReadBuffer(hostQueue, bufXProj_F1, 1, 0, (DIM * sizeof(float32)).csize_t, addr xProj_F1[0], 0, nil, nil), "read proj F1")

  var maxDiff: float32 = 0.0
  var sumDiff: float64 = 0.0
  var nanCount = 0

  for i in 0 ..< DIM:
    if xProj_F1[i].classify in {fcNan, fcInf, fcNegInf}: nanCount.inc
    let d = abs(xProj_F1[i] - xProj_E6[i])
    if d > maxDiff: maxDiff = d
    sumDiff += d
  let mae = sumDiff / DIM.float64

  echo "  Status Attn Enqueue: ", finalStatus[0], " | Proj Enqueue: ", finalStatus[1]
  echo "  Max Diff Output Proj (L_inf): ", maxDiff
  echo "  MAE Output Proj: ", mae
  echo "  NaNs/Infs: ", nanCount
  echo "  Latencia: ", (t1 - t0) * 1000.0, " ms"

  let passScen = finalStatus[0] == CLK_SUCCESS and finalStatus[1] == CLK_SUCCESS and maxDiff == 0.0 and nanCount == 0
  echo "  Resultado Subgate F1.2D: ", (if passScen: "PASS (Identidade Exata)" else: "FAIL")

  let subgateJson = %*{
    "gate": "F1.2D",
    "target": "Attention GQA + Output Projection Device-Enqueue vs E6",
    "timestamp": $now(),
    "attn_status": finalStatus[0],
    "proj_status": finalStatus[1],
    "max_diff_linf": maxDiff,
    "mae": mae,
    "nan_count": nanCount,
    "latency_ms": (t1 - t0) * 1000.0,
    "pass": passScen,
    "verdict": (if passScen: "PASS TOTAL" else: "FAIL")
  }

  writeFile("GPU-LLM-011/metrics/f1_2d_attn_proj_metrics.json", pretty(subgateJson))
  echo "Metricas salvas em GPU-LLM-011/metrics/f1_2d_attn_proj_metrics.json"

  # Cleanup
  checkClLocal(clReleaseKernel(kAttnE6), "rel")
  checkClLocal(clReleaseKernel(kMatmulE6), "rel")
  checkClLocal(clReleaseKernel(kParentAttnProj), "rel")
  checkClLocal(clReleaseMemObject(bufQ), "rel")
  checkClLocal(clReleaseMemObject(bufKvCache), "rel")
  checkClLocal(clReleaseMemObject(bufAttOut_E6), "rel")
  checkClLocal(clReleaseMemObject(bufXProj_E6), "rel")
  checkClLocal(clReleaseMemObject(bufAttOut_F1), "rel")
  checkClLocal(clReleaseMemObject(bufXProj_F1), "rel")
  checkClLocal(clReleaseMemObject(bufStatus), "rel")
  checkClLocal(clReleaseMemObject(weightsVramBuf), "rel")
  checkClLocal(clReleaseProgram(progE6), "rel")
  checkClLocal(clReleaseProgram(progF1), "rel")
  checkClLocal(clReleaseCommandQueue(devQueue), "rel")
  checkClLocal(clReleaseCommandQueue(hostQueue), "rel")
  checkClLocal(clReleaseContext(ctx), "rel")

when isMainModule:
  main()
