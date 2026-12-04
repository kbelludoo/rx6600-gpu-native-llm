# Harness de Validacao F1.2E: SwiGLU + FFN Down + Residual via Device Enqueue vs E6
import opencl_f_wrapper, ../../src/gguf_reader
import std/[streams, times, tables, strutils, os, math, json]

proc checkClLocal(err: cl_int, op: string) =
  if err != CL_SUCCESS:
    echo "FALHA OpenCL em ", op, ": erro ", err
    quit(1)

proc main() =
  echo "=== GPU-LLM-011: Subgate F1.2E — SwiGLU + FFN Down + Residual (Device Enqueue vs E6) ==="
  if not initOpenCL2():
    echo "FALHA: Nao foi possivel carregar OpenCL 2.0"
    quit(1)

  let modelPath = "models/tinyllama-1.1b-chat-v1.0.Q8_0.gguf"
  let modelInfo = inspectLlamaGguf(modelPath)

  let offGate = modelInfo.dataOffset + modelInfo.tensors["blk.0.ffn_gate.weight"].offset
  let offUp   = modelInfo.dataOffset + modelInfo.tensors["blk.0.ffn_up.weight"].offset
  let offDown = modelInfo.dataOffset + modelInfo.tensors["blk.0.ffn_down.weight"].offset

  let sizeGate = modelInfo.tensors["blk.0.ffn_gate.weight"].sizeBytes
  let sizeUp   = modelInfo.tensors["blk.0.ffn_up.weight"].sizeBytes
  let sizeDown = modelInfo.tensors["blk.0.ffn_down.weight"].sizeBytes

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

  let maxWeightEnd = max(offGate + sizeGate, max(offUp + sizeUp, offDown + sizeDown))
  let weightsVramBuf = clCreateBuffer(ctx, CL_MEM_READ_WRITE, csize_t(maxWeightEnd), nil, addr err)
  checkClLocal(err, "clCreateBuffer weightsVramBuf")

  var fs = openFileStream(modelPath, fmRead)
  # Upload Gate
  fs.setPosition(int(offGate))
  var gateData = newSeq[uint8](sizeGate)
  discard fs.readData(addr gateData[0], int(sizeGate))
  checkClLocal(clEnqueueWriteBuffer(hostQueue, weightsVramBuf, 1, csize_t(offGate), csize_t(sizeGate), addr gateData[0], 0, nil, nil), "upload Gate")
  # Upload Up
  fs.setPosition(int(offUp))
  var upData = newSeq[uint8](sizeUp)
  discard fs.readData(addr upData[0], int(sizeUp))
  checkClLocal(clEnqueueWriteBuffer(hostQueue, weightsVramBuf, 1, csize_t(offUp), csize_t(sizeUp), addr upData[0], 0, nil, nil), "upload Up")
  # Upload Down
  fs.setPosition(int(offDown))
  var downData = newSeq[uint8](sizeDown)
  discard fs.readData(addr downData[0], int(sizeDown))
  checkClLocal(clEnqueueWriteBuffer(hostQueue, weightsVramBuf, 1, csize_t(offDown), csize_t(sizeDown), addr downData[0], 0, nil, nil), "upload Down")
  fs.close()
  checkClLocal(clFinish(hostQueue), "clFinish uploads")

  let e6Source = readFile("kernels/tinyllama_phase_e6.cl")
  var e6SrcCString = cstring(e6Source)
  var e6SrcLen = e6Source.len.csize_t
  let progE6 = clCreateProgramWithSource(ctx, 1, cast[cstringArray](addr e6SrcCString), addr e6SrcLen, addr err)
  checkClLocal(clBuildProgram(progE6, 1, addr dev, nil, nil, nil), "build E6")
  let kFfnE6 = clCreateKernel(progE6, "k_fused_gate_up_swiglu_e6", addr err)
  let kMatmulE6 = clCreateKernel(progE6, "k_matmul_q8_e6", addr err)
  let kResAddE6 = clCreateKernel(progE6, "k_residual_add_e6", addr err)

  let f1Source = readFile("GPU-LLM-011/kernels/f1_2e_swiglu_res.cl")
  var f1SrcCString = cstring(f1Source)
  var f1SrcLen = f1Source.len.csize_t
  let progF1 = clCreateProgramWithSource(ctx, 1, cast[cstringArray](addr f1SrcCString), addr f1SrcLen, addr err)
  checkClLocal(clBuildProgram(progF1, 1, addr dev, "-cl-std=CL2.0", nil, nil), "build F1")
  let kParentSwiglu = clCreateKernel(progF1, "parent_swiglu_residual_start", addr err)

  const DIM = 2048
  const HIDDEN_DIM = 5632

  var bufX_E6 = clCreateBuffer(ctx, CL_MEM_READ_WRITE, (DIM * sizeof(float32)).csize_t, nil, addr err)
  var bufX_F1 = clCreateBuffer(ctx, CL_MEM_READ_WRITE, (DIM * sizeof(float32)).csize_t, nil, addr err)
  var bufNormX = clCreateBuffer(ctx, CL_MEM_READ_WRITE, (DIM * sizeof(float32)).csize_t, nil, addr err)
  var bufFfnAct_E6 = clCreateBuffer(ctx, CL_MEM_READ_WRITE, (HIDDEN_DIM * sizeof(float32)).csize_t, nil, addr err)
  var bufFfnAct_F1 = clCreateBuffer(ctx, CL_MEM_READ_WRITE, (HIDDEN_DIM * sizeof(float32)).csize_t, nil, addr err)
  var bufXProj_E6 = clCreateBuffer(ctx, CL_MEM_READ_WRITE, (DIM * sizeof(float32)).csize_t, nil, addr err)
  var bufXProj_F1 = clCreateBuffer(ctx, CL_MEM_READ_WRITE, (DIM * sizeof(float32)).csize_t, nil, addr err)
  var bufStatus = clCreateBuffer(ctx, CL_MEM_READ_WRITE, (3 * sizeof(int32)).csize_t, nil, addr err)

  # Dados de teste para X original e NormX
  var xInit: array[DIM, float32]
  var normXInit: array[DIM, float32]
  for i in 0 ..< DIM:
    xInit[i] = sin(i.float32 * 0.04f) * 0.8f
    normXInit[i] = cos(i.float32 * 0.02f) * 0.5f

  checkClLocal(clEnqueueWriteBuffer(hostQueue, bufX_E6, 1, 0, (DIM * sizeof(float32)).csize_t, addr xInit[0], 0, nil, nil), "w X E6")
  checkClLocal(clEnqueueWriteBuffer(hostQueue, bufX_F1, 1, 0, (DIM * sizeof(float32)).csize_t, addr xInit[0], 0, nil, nil), "w X F1")
  checkClLocal(clEnqueueWriteBuffer(hostQueue, bufNormX, 1, 0, (DIM * sizeof(float32)).csize_t, addr normXInit[0], 0, nil, nil), "w NormX")

  var dimInt: int32 = DIM.int32
  var hiddenDimInt: int32 = HIDDEN_DIM.int32
  var uOffGate = cast[uint64](offGate)
  var uOffUp   = cast[uint64](offUp)
  var uOffDown = cast[uint64](offDown)

  # 1. Execucao Referencia E6 (SwiGLU -> Matmul Down -> Residual Add)
  checkClLocal(clSetKernelArg(kFfnE6, 0, sizeof(cl_mem).csize_t, addr bufFfnAct_E6), "kFfn 0")
  checkClLocal(clSetKernelArg(kFfnE6, 1, sizeof(cl_mem).csize_t, addr bufNormX), "kFfn 1")
  checkClLocal(clSetKernelArg(kFfnE6, 2, sizeof(cl_mem).csize_t, addr weightsVramBuf), "kFfn 2")
  checkClLocal(clSetKernelArg(kFfnE6, 3, sizeof(uint64).csize_t, addr uOffGate), "kFfn 3")
  checkClLocal(clSetKernelArg(kFfnE6, 4, sizeof(uint64).csize_t, addr uOffUp), "kFfn 4")
  checkClLocal(clSetKernelArg(kFfnE6, 5, sizeof(int32).csize_t, addr dimInt), "kFfn 5")
  checkClLocal(clSetKernelArg(kFfnE6, 6, sizeof(int32).csize_t, addr hiddenDimInt), "kFfn 6")
  var gwsFfn: csize_t = HIDDEN_DIM
  checkClLocal(clEnqueueNDRangeKernel(hostQueue, kFfnE6, 1, nil, addr gwsFfn, nil, 0, nil, nil), "enq ffn E6")

  checkClLocal(clSetKernelArg(kMatmulE6, 0, sizeof(cl_mem).csize_t, addr bufXProj_E6), "kMatmul 0")
  checkClLocal(clSetKernelArg(kMatmulE6, 1, sizeof(cl_mem).csize_t, addr bufFfnAct_E6), "kMatmul 1")
  checkClLocal(clSetKernelArg(kMatmulE6, 2, sizeof(cl_mem).csize_t, addr weightsVramBuf), "kMatmul 2")
  checkClLocal(clSetKernelArg(kMatmulE6, 3, sizeof(uint64).csize_t, addr uOffDown), "kMatmul 3")
  checkClLocal(clSetKernelArg(kMatmulE6, 4, sizeof(int32).csize_t, addr dimInt), "kMatmul 4")
  checkClLocal(clSetKernelArg(kMatmulE6, 5, sizeof(int32).csize_t, addr hiddenDimInt), "kMatmul 5")
  var gwsDim: csize_t = DIM
  checkClLocal(clEnqueueNDRangeKernel(hostQueue, kMatmulE6, 1, nil, addr gwsDim, nil, 0, nil, nil), "enq matmul down E6")

  checkClLocal(clSetKernelArg(kResAddE6, 0, sizeof(cl_mem).csize_t, addr bufX_E6), "kResAdd 0")
  checkClLocal(clSetKernelArg(kResAddE6, 1, sizeof(cl_mem).csize_t, addr bufXProj_E6), "kResAdd 1")
  checkClLocal(clSetKernelArg(kResAddE6, 2, sizeof(int32).csize_t, addr dimInt), "kResAdd 2")
  checkClLocal(clEnqueueNDRangeKernel(hostQueue, kResAddE6, 1, nil, addr gwsDim, nil, 0, nil, nil), "enq res add E6")
  checkClLocal(clFinish(hostQueue), "finish E6")

  # 2. Execucao F1.2E (1 despacho disparando SwiGLU -> Down -> Residual na GPU)
  var initStatus: array[3, int32] = [-999.int32, -999.int32, -999.int32]
  checkClLocal(clEnqueueWriteBuffer(hostQueue, bufStatus, 1, 0, (3 * sizeof(int32)).csize_t, addr initStatus[0], 0, nil, nil), "stat")

  checkClLocal(clSetKernelArg(kParentSwiglu, 0, sizeof(cl_mem).csize_t, addr bufX_F1), "arg 0")
  checkClLocal(clSetKernelArg(kParentSwiglu, 1, sizeof(cl_mem).csize_t, addr bufNormX), "arg 1")
  checkClLocal(clSetKernelArg(kParentSwiglu, 2, sizeof(cl_mem).csize_t, addr bufFfnAct_F1), "arg 2")
  checkClLocal(clSetKernelArg(kParentSwiglu, 3, sizeof(cl_mem).csize_t, addr bufXProj_F1), "arg 3")
  checkClLocal(clSetKernelArg(kParentSwiglu, 4, sizeof(cl_mem).csize_t, addr weightsVramBuf), "arg 4")
  checkClLocal(clSetKernelArg(kParentSwiglu, 5, sizeof(uint64).csize_t, addr uOffGate), "arg 5")
  checkClLocal(clSetKernelArg(kParentSwiglu, 6, sizeof(uint64).csize_t, addr uOffUp), "arg 6")
  checkClLocal(clSetKernelArg(kParentSwiglu, 7, sizeof(uint64).csize_t, addr uOffDown), "arg 7")
  checkClLocal(clSetKernelArg(kParentSwiglu, 8, sizeof(int32).csize_t, addr dimInt), "arg 8")
  checkClLocal(clSetKernelArg(kParentSwiglu, 9, sizeof(int32).csize_t, addr hiddenDimInt), "arg 9")
  checkClLocal(clSetKernelArg(kParentSwiglu, 10, sizeof(cl_mem).csize_t, addr bufStatus), "arg 10")

  var gwsParent: csize_t = 1
  var lwsParent: csize_t = 1
  let t0 = cpuTime()
  checkClLocal(clEnqueueNDRangeKernel(hostQueue, kParentSwiglu, 1, nil, addr gwsParent, addr lwsParent, 0, nil, nil), "enq parent F1")
  checkClLocal(clFinish(hostQueue), "finish F1")
  let t1 = cpuTime()

  var finalStatus: array[3, int32]
  checkClLocal(clEnqueueReadBuffer(hostQueue, bufStatus, 1, 0, (3 * sizeof(int32)).csize_t, addr finalStatus[0], 0, nil, nil), "read stat")

  var xFinal_E6: array[DIM, float32]
  var xFinal_F1: array[DIM, float32]
  checkClLocal(clEnqueueReadBuffer(hostQueue, bufX_E6, 1, 0, (DIM * sizeof(float32)).csize_t, addr xFinal_E6[0], 0, nil, nil), "read xFinal E6")
  checkClLocal(clEnqueueReadBuffer(hostQueue, bufX_F1, 1, 0, (DIM * sizeof(float32)).csize_t, addr xFinal_F1[0], 0, nil, nil), "read xFinal F1")

  var maxDiff: float32 = 0.0
  var sumDiff: float64 = 0.0
  var nanCount = 0

  for i in 0 ..< DIM:
    if xFinal_F1[i].classify in {fcNan, fcInf, fcNegInf}: nanCount.inc
    let d = abs(xFinal_F1[i] - xFinal_E6[i])
    if d > maxDiff: maxDiff = d
    sumDiff += d
  let mae = sumDiff / DIM.float64

  echo "  Status SwiGLU: ", finalStatus[0], " | Down: ", finalStatus[1], " | Residual: ", finalStatus[2]
  echo "  Max Diff Residual Output (L_inf): ", maxDiff
  echo "  MAE Residual Output: ", mae
  echo "  NaNs/Infs: ", nanCount
  echo "  Latencia: ", (t1 - t0) * 1000.0, " ms"

  let passScen = finalStatus[0] == CLK_SUCCESS and finalStatus[1] == CLK_SUCCESS and finalStatus[2] == CLK_SUCCESS and maxDiff == 0.0 and nanCount == 0
  echo "  Resultado Subgate F1.2E: ", (if passScen: "PASS (Identidade Exata)" else: "FAIL")

  let subgateJson = %*{
    "gate": "F1.2E",
    "target": "SwiGLU + FFN Down + Residual Device-Enqueue vs E6",
    "timestamp": $now(),
    "swiglu_status": finalStatus[0],
    "down_status": finalStatus[1],
    "residual_status": finalStatus[2],
    "max_diff_linf": maxDiff,
    "mae": mae,
    "nan_count": nanCount,
    "latency_ms": (t1 - t0) * 1000.0,
    "pass": passScen,
    "verdict": (if passScen: "PASS TOTAL" else: "FAIL")
  }

  writeFile("GPU-LLM-011/metrics/f1_2e_swiglu_res_metrics.json", pretty(subgateJson))
  echo "Metricas salvas em GPU-LLM-011/metrics/f1_2e_swiglu_res_metrics.json"

  # Cleanup
  checkClLocal(clReleaseKernel(kFfnE6), "rel")
  checkClLocal(clReleaseKernel(kMatmulE6), "rel")
  checkClLocal(clReleaseKernel(kResAddE6), "rel")
  checkClLocal(clReleaseKernel(kParentSwiglu), "rel")
  checkClLocal(clReleaseMemObject(bufX_E6), "rel")
  checkClLocal(clReleaseMemObject(bufX_F1), "rel")
  checkClLocal(clReleaseMemObject(bufNormX), "rel")
  checkClLocal(clReleaseMemObject(bufFfnAct_E6), "rel")
  checkClLocal(clReleaseMemObject(bufFfnAct_F1), "rel")
  checkClLocal(clReleaseMemObject(bufXProj_E6), "rel")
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
