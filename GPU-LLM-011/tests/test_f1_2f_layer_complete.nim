# Harness de Validacao F1.2F: Camada 0 Completa Real via Device Enqueue vs E6
import opencl_f_wrapper, ../../src/gguf_reader
import std/[streams, times, tables, strutils, os, math, json]

type
  LayerOffsetsStruct = object
    attn_norm: uint64
    attn_q: uint64
    attn_k: uint64
    attn_v: uint64
    attn_out: uint64
    ffn_norm: uint64
    ffn_gate: uint64
    ffn_up: uint64
    ffn_down: uint64

proc checkClLocal(err: cl_int, op: string) =
  if err != CL_SUCCESS:
    echo "FALHA OpenCL em ", op, ": erro ", err
    quit(1)

proc main() =
  echo "=== GPU-LLM-011: Subgate F1.2F — Camada 0 Completa (Device Enqueue vs E6) ==="
  if not initOpenCL2():
    echo "FALHA: Nao foi possivel carregar OpenCL 2.0"
    quit(1)

  let modelPath = "models/tinyllama-1.1b-chat-v1.0.Q8_0.gguf"
  let modelInfo = inspectLlamaGguf(modelPath)

  var offsets0 = LayerOffsetsStruct(
    attn_norm: modelInfo.dataOffset + modelInfo.tensors["blk.0.attn_norm.weight"].offset,
    attn_q:    modelInfo.dataOffset + modelInfo.tensors["blk.0.attn_q.weight"].offset,
    attn_k:    modelInfo.dataOffset + modelInfo.tensors["blk.0.attn_k.weight"].offset,
    attn_v:    modelInfo.dataOffset + modelInfo.tensors["blk.0.attn_v.weight"].offset,
    attn_out:  modelInfo.dataOffset + modelInfo.tensors["blk.0.attn_output.weight"].offset,
    ffn_norm:  modelInfo.dataOffset + modelInfo.tensors["blk.0.ffn_norm.weight"].offset,
    ffn_gate:  modelInfo.dataOffset + modelInfo.tensors["blk.0.ffn_gate.weight"].offset,
    ffn_up:    modelInfo.dataOffset + modelInfo.tensors["blk.0.ffn_up.weight"].offset,
    ffn_down:  modelInfo.dataOffset + modelInfo.tensors["blk.0.ffn_down.weight"].offset
  )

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

  # Upload de todos os pesos da Camada 0
  var maxEnd: uint64 = 0
  proc checkMax(off: uint64, name: string) =
    let e = off + modelInfo.tensors[name].sizeBytes
    if e > maxEnd: maxEnd = e

  checkMax(offsets0.attn_norm, "blk.0.attn_norm.weight")
  checkMax(offsets0.attn_q, "blk.0.attn_q.weight")
  checkMax(offsets0.attn_k, "blk.0.attn_k.weight")
  checkMax(offsets0.attn_v, "blk.0.attn_v.weight")
  checkMax(offsets0.attn_out, "blk.0.attn_output.weight")
  checkMax(offsets0.ffn_norm, "blk.0.ffn_norm.weight")
  checkMax(offsets0.ffn_gate, "blk.0.ffn_gate.weight")
  checkMax(offsets0.ffn_up, "blk.0.ffn_up.weight")
  checkMax(offsets0.ffn_down, "blk.0.ffn_down.weight")

  echo "Tamanho maximo necessario para weightsVramBuf: ", maxEnd, " bytes"
  let weightsVramBuf = clCreateBuffer(ctx, CL_MEM_READ_WRITE, csize_t(maxEnd), nil, addr err)
  checkClLocal(err, "clCreateBuffer weightsVramBuf")

  var fs = openFileStream(modelPath, fmRead)
  proc uploadTensor(name: string, off: uint64) =
    let sz = modelInfo.tensors[name].sizeBytes
    fs.setPosition(int(off))
    var data = newSeq[uint8](sz)
    discard fs.readData(addr data[0], int(sz))
    checkClLocal(clEnqueueWriteBuffer(hostQueue, weightsVramBuf, 1, csize_t(off), csize_t(sz), addr data[0], 0, nil, nil), "upload " & name)

  uploadTensor("blk.0.attn_norm.weight", offsets0.attn_norm)
  uploadTensor("blk.0.attn_q.weight", offsets0.attn_q)
  uploadTensor("blk.0.attn_k.weight", offsets0.attn_k)
  uploadTensor("blk.0.attn_v.weight", offsets0.attn_v)
  uploadTensor("blk.0.attn_output.weight", offsets0.attn_out)
  uploadTensor("blk.0.ffn_norm.weight", offsets0.ffn_norm)
  uploadTensor("blk.0.ffn_gate.weight", offsets0.ffn_gate)
  uploadTensor("blk.0.ffn_up.weight", offsets0.ffn_up)
  uploadTensor("blk.0.ffn_down.weight", offsets0.ffn_down)
  fs.close()
  checkClLocal(clFinish(hostQueue), "clFinish uploads")

  # Compila Programas E6 e F1.2F
  let e6Source = readFile("kernels/tinyllama_phase_e6.cl")
  var e6SrcCString = cstring(e6Source)
  var e6SrcLen = e6Source.len.csize_t
  let progE6 = clCreateProgramWithSource(ctx, 1, cast[cstringArray](addr e6SrcCString), addr e6SrcLen, addr err)
  checkClLocal(clBuildProgram(progE6, 1, addr dev, nil, nil, nil), "build E6")
  let kRmsnormE6 = clCreateKernel(progE6, "k_rmsnorm_e6", addr err)
  let kQkvE6     = clCreateKernel(progE6, "k_matmul_qkv_fused_e6", addr err)
  let kRopeE6    = clCreateKernel(progE6, "k_rope_e6", addr err)
  let kAttnE6    = clCreateKernel(progE6, "k_gqa_attention_parallel_e6", addr err)
  let kMatmulE6  = clCreateKernel(progE6, "k_matmul_q8_e6", addr err)
  let kResAddE6  = clCreateKernel(progE6, "k_residual_add_e6", addr err)
  let kFfnE6     = clCreateKernel(progE6, "k_fused_gate_up_swiglu_e6", addr err)

  let f1Source = readFile("GPU-LLM-011/kernels/f1_2f_layer_complete.cl")
  var f1SrcCString = cstring(f1Source)
  var f1SrcLen = f1Source.len.csize_t
  let progF1 = clCreateProgramWithSource(ctx, 1, cast[cstringArray](addr f1SrcCString), addr f1SrcLen, addr err)
  checkClLocal(clBuildProgram(progF1, 1, addr dev, "-cl-std=CL2.0", nil, nil), "build F1")
  let kParentLayer = clCreateKernel(progF1, "parent_layer_complete_start", addr err)

  const DIM = 2048
  const HIDDEN_DIM = 5632
  const NUM_HEADS = 32
  const NUM_KV_HEADS = 4
  const HEAD_DIM = 64
  const MAX_CONTEXT = 512

  var bufX_E6       = clCreateBuffer(ctx, CL_MEM_READ_WRITE, (DIM * sizeof(float32)).csize_t, nil, addr err)
  var bufNormX_E6   = clCreateBuffer(ctx, CL_MEM_READ_WRITE, (DIM * sizeof(float32)).csize_t, nil, addr err)
  var bufQ_E6       = clCreateBuffer(ctx, CL_MEM_READ_WRITE, (DIM * sizeof(float32)).csize_t, nil, addr err)
  var bufK_E6       = clCreateBuffer(ctx, CL_MEM_READ_WRITE, (256 * sizeof(float32)).csize_t, nil, addr err)
  var bufV_E6       = clCreateBuffer(ctx, CL_MEM_READ_WRITE, (256 * sizeof(float32)).csize_t, nil, addr err)
  var bufKvCache_E6 = clCreateBuffer(ctx, CL_MEM_READ_WRITE, (22 * 2 * MAX_CONTEXT * NUM_KV_HEADS * HEAD_DIM * sizeof(float32)).csize_t, nil, addr err)
  var bufAttOut_E6  = clCreateBuffer(ctx, CL_MEM_READ_WRITE, (DIM * sizeof(float32)).csize_t, nil, addr err)
  var bufXProj_E6   = clCreateBuffer(ctx, CL_MEM_READ_WRITE, (DIM * sizeof(float32)).csize_t, nil, addr err)
  var bufFfnAct_E6  = clCreateBuffer(ctx, CL_MEM_READ_WRITE, (HIDDEN_DIM * sizeof(float32)).csize_t, nil, addr err)

  var bufX_F1       = clCreateBuffer(ctx, CL_MEM_READ_WRITE, (DIM * sizeof(float32)).csize_t, nil, addr err)
  var bufNormX_F1   = clCreateBuffer(ctx, CL_MEM_READ_WRITE, (DIM * sizeof(float32)).csize_t, nil, addr err)
  var bufQ_F1       = clCreateBuffer(ctx, CL_MEM_READ_WRITE, (DIM * sizeof(float32)).csize_t, nil, addr err)
  var bufK_F1       = clCreateBuffer(ctx, CL_MEM_READ_WRITE, (256 * sizeof(float32)).csize_t, nil, addr err)
  var bufV_F1       = clCreateBuffer(ctx, CL_MEM_READ_WRITE, (256 * sizeof(float32)).csize_t, nil, addr err)
  var bufKvCache_F1 = clCreateBuffer(ctx, CL_MEM_READ_WRITE, (22 * 2 * MAX_CONTEXT * NUM_KV_HEADS * HEAD_DIM * sizeof(float32)).csize_t, nil, addr err)
  var bufAttOut_F1  = clCreateBuffer(ctx, CL_MEM_READ_WRITE, (DIM * sizeof(float32)).csize_t, nil, addr err)
  var bufXProj_F1   = clCreateBuffer(ctx, CL_MEM_READ_WRITE, (DIM * sizeof(float32)).csize_t, nil, addr err)
  var bufFfnAct_F1  = clCreateBuffer(ctx, CL_MEM_READ_WRITE, (HIDDEN_DIM * sizeof(float32)).csize_t, nil, addr err)
  var bufOffsets_F1 = clCreateBuffer(ctx, CL_MEM_READ_WRITE, sizeof(LayerOffsetsStruct).csize_t, nil, addr err)
  var bufStatus     = clCreateBuffer(ctx, CL_MEM_READ_WRITE, (8 * sizeof(int32)).csize_t, nil, addr err)

  # Upload offsets struct para VRAM
  checkClLocal(clEnqueueWriteBuffer(hostQueue, bufOffsets_F1, 1, 0, sizeof(LayerOffsetsStruct).csize_t, addr offsets0, 0, nil, nil), "upload offsets")

  # Entrada X identica
  var xInit: array[DIM, float32]
  for i in 0 ..< DIM: xInit[i] = sin(i.float32 * 0.05f) * 0.3f
  checkClLocal(clEnqueueWriteBuffer(hostQueue, bufX_E6, 1, 0, (DIM * sizeof(float32)).csize_t, addr xInit[0], 0, nil, nil), "w X E6")
  checkClLocal(clEnqueueWriteBuffer(hostQueue, bufX_F1, 1, 0, (DIM * sizeof(float32)).csize_t, addr xInit[0], 0, nil, nil), "w X F1")

  var dimVar: int32 = DIM.int32
  var hiddenDimVar: int32 = HIDDEN_DIM.int32
  var layerIdx: int32 = 0
  var currentPos: int32 = 3

  # 1. Execucao Referencia E6 (Pre-enfileirada pelo Host)
  var gDim: csize_t = DIM
  var l64: csize_t = 64
  var gQkv: csize_t = 2560
  var l256: csize_t = 256
  var gRope: csize_t = 32
  var gAttn: csize_t = 32 * 32
  var l32: csize_t = 32
  var gFfn: csize_t = HIDDEN_DIM

  # Passo 1: Attn RMSNorm
  checkClLocal(clSetKernelArg(kRmsnormE6, 0, sizeof(cl_mem).csize_t, addr bufNormX_E6), "1")
  checkClLocal(clSetKernelArg(kRmsnormE6, 1, sizeof(cl_mem).csize_t, addr bufX_E6), "1")
  checkClLocal(clSetKernelArg(kRmsnormE6, 2, sizeof(cl_mem).csize_t, addr weightsVramBuf), "1")
  checkClLocal(clSetKernelArg(kRmsnormE6, 3, sizeof(uint64).csize_t, addr offsets0.attn_norm), "1")
  checkClLocal(clSetKernelArg(kRmsnormE6, 4, sizeof(int32).csize_t, addr dimVar), "1")
  checkClLocal(clEnqueueNDRangeKernel(hostQueue, kRmsnormE6, 1, nil, addr gDim, addr l64, 0, nil, nil), "enq 1")

  # Passo 2: QKV
  checkClLocal(clSetKernelArg(kQkvE6, 0, sizeof(cl_mem).csize_t, addr bufQ_E6), "2")
  checkClLocal(clSetKernelArg(kQkvE6, 1, sizeof(cl_mem).csize_t, addr bufK_E6), "2")
  checkClLocal(clSetKernelArg(kQkvE6, 2, sizeof(cl_mem).csize_t, addr bufV_E6), "2")
  checkClLocal(clSetKernelArg(kQkvE6, 3, sizeof(cl_mem).csize_t, addr bufNormX_E6), "2")
  checkClLocal(clSetKernelArg(kQkvE6, 4, sizeof(cl_mem).csize_t, addr weightsVramBuf), "2")
  checkClLocal(clSetKernelArg(kQkvE6, 5, sizeof(uint64).csize_t, addr offsets0.attn_q), "2")
  checkClLocal(clSetKernelArg(kQkvE6, 6, sizeof(uint64).csize_t, addr offsets0.attn_k), "2")
  checkClLocal(clSetKernelArg(kQkvE6, 7, sizeof(uint64).csize_t, addr offsets0.attn_v), "2")
  checkClLocal(clSetKernelArg(kQkvE6, 8, sizeof(int32).csize_t, addr dimVar), "2")
  checkClLocal(clEnqueueNDRangeKernel(hostQueue, kQkvE6, 1, nil, addr gQkv, addr l256, 0, nil, nil), "enq 2")

  # Passo 3: RoPE
  checkClLocal(clSetKernelArg(kRopeE6, 0, sizeof(cl_mem).csize_t, addr bufQ_E6), "3")
  checkClLocal(clSetKernelArg(kRopeE6, 1, sizeof(cl_mem).csize_t, addr bufK_E6), "3")
  checkClLocal(clSetKernelArg(kRopeE6, 2, sizeof(cl_mem).csize_t, addr bufV_E6), "3")
  checkClLocal(clSetKernelArg(kRopeE6, 3, sizeof(cl_mem).csize_t, addr bufKvCache_E6), "3")
  checkClLocal(clSetKernelArg(kRopeE6, 4, sizeof(int32).csize_t, addr layerIdx), "3")
  checkClLocal(clSetKernelArg(kRopeE6, 5, sizeof(int32).csize_t, addr currentPos), "3")
  checkClLocal(clEnqueueNDRangeKernel(hostQueue, kRopeE6, 1, nil, addr gRope, addr gRope, 0, nil, nil), "enq 3")

  # Passo 4: Attention
  checkClLocal(clSetKernelArg(kAttnE6, 0, sizeof(cl_mem).csize_t, addr bufAttOut_E6), "4")
  checkClLocal(clSetKernelArg(kAttnE6, 1, sizeof(cl_mem).csize_t, addr bufQ_E6), "4")
  checkClLocal(clSetKernelArg(kAttnE6, 2, sizeof(cl_mem).csize_t, addr bufKvCache_E6), "4")
  checkClLocal(clSetKernelArg(kAttnE6, 3, sizeof(int32).csize_t, addr layerIdx), "4")
  checkClLocal(clSetKernelArg(kAttnE6, 4, sizeof(int32).csize_t, addr currentPos), "4")
  checkClLocal(clEnqueueNDRangeKernel(hostQueue, kAttnE6, 1, nil, addr gAttn, addr l32, 0, nil, nil), "enq 4")

  # Passo 5: Output Proj + Residual Add
  checkClLocal(clSetKernelArg(kMatmulE6, 0, sizeof(cl_mem).csize_t, addr bufXProj_E6), "5")
  checkClLocal(clSetKernelArg(kMatmulE6, 1, sizeof(cl_mem).csize_t, addr bufAttOut_E6), "5")
  checkClLocal(clSetKernelArg(kMatmulE6, 2, sizeof(cl_mem).csize_t, addr weightsVramBuf), "5")
  checkClLocal(clSetKernelArg(kMatmulE6, 3, sizeof(uint64).csize_t, addr offsets0.attn_out), "5")
  checkClLocal(clSetKernelArg(kMatmulE6, 4, sizeof(int32).csize_t, addr dimVar), "5")
  checkClLocal(clSetKernelArg(kMatmulE6, 5, sizeof(int32).csize_t, addr dimVar), "5")
  checkClLocal(clEnqueueNDRangeKernel(hostQueue, kMatmulE6, 1, nil, addr gDim, addr l64, 0, nil, nil), "enq 5")

  checkClLocal(clSetKernelArg(kResAddE6, 0, sizeof(cl_mem).csize_t, addr bufX_E6), "5b")
  checkClLocal(clSetKernelArg(kResAddE6, 1, sizeof(cl_mem).csize_t, addr bufXProj_E6), "5b")
  checkClLocal(clSetKernelArg(kResAddE6, 2, sizeof(int32).csize_t, addr dimVar), "5b")
  checkClLocal(clEnqueueNDRangeKernel(hostQueue, kResAddE6, 1, nil, addr gDim, addr l64, 0, nil, nil), "enq 5b")

  # Passo 6: FFN RMSNorm
  checkClLocal(clSetKernelArg(kRmsnormE6, 0, sizeof(cl_mem).csize_t, addr bufNormX_E6), "6")
  checkClLocal(clSetKernelArg(kRmsnormE6, 1, sizeof(cl_mem).csize_t, addr bufX_E6), "6")
  checkClLocal(clSetKernelArg(kRmsnormE6, 2, sizeof(cl_mem).csize_t, addr weightsVramBuf), "6")
  checkClLocal(clSetKernelArg(kRmsnormE6, 3, sizeof(uint64).csize_t, addr offsets0.ffn_norm), "6")
  checkClLocal(clSetKernelArg(kRmsnormE6, 4, sizeof(int32).csize_t, addr dimVar), "6")
  checkClLocal(clEnqueueNDRangeKernel(hostQueue, kRmsnormE6, 1, nil, addr gDim, addr l64, 0, nil, nil), "enq 6")

  # Passo 7: SwiGLU
  checkClLocal(clSetKernelArg(kFfnE6, 0, sizeof(cl_mem).csize_t, addr bufFfnAct_E6), "7")
  checkClLocal(clSetKernelArg(kFfnE6, 1, sizeof(cl_mem).csize_t, addr bufNormX_E6), "7")
  checkClLocal(clSetKernelArg(kFfnE6, 2, sizeof(cl_mem).csize_t, addr weightsVramBuf), "7")
  checkClLocal(clSetKernelArg(kFfnE6, 3, sizeof(uint64).csize_t, addr offsets0.ffn_gate), "7")
  checkClLocal(clSetKernelArg(kFfnE6, 4, sizeof(uint64).csize_t, addr offsets0.ffn_up), "7")
  checkClLocal(clSetKernelArg(kFfnE6, 5, sizeof(int32).csize_t, addr dimVar), "7")
  checkClLocal(clSetKernelArg(kFfnE6, 6, sizeof(int32).csize_t, addr hiddenDimVar), "7")
  checkClLocal(clEnqueueNDRangeKernel(hostQueue, kFfnE6, 1, nil, addr gFfn, addr l256, 0, nil, nil), "enq 7")

  # Passo 8: FFN Down Proj + Residual Add
  checkClLocal(clSetKernelArg(kMatmulE6, 0, sizeof(cl_mem).csize_t, addr bufXProj_E6), "8")
  checkClLocal(clSetKernelArg(kMatmulE6, 1, sizeof(cl_mem).csize_t, addr bufFfnAct_E6), "8")
  checkClLocal(clSetKernelArg(kMatmulE6, 2, sizeof(cl_mem).csize_t, addr weightsVramBuf), "8")
  checkClLocal(clSetKernelArg(kMatmulE6, 3, sizeof(uint64).csize_t, addr offsets0.ffn_down), "8")
  checkClLocal(clSetKernelArg(kMatmulE6, 4, sizeof(int32).csize_t, addr dimVar), "8")
  checkClLocal(clSetKernelArg(kMatmulE6, 5, sizeof(int32).csize_t, addr hiddenDimVar), "8")
  checkClLocal(clEnqueueNDRangeKernel(hostQueue, kMatmulE6, 1, nil, addr gDim, addr l64, 0, nil, nil), "enq 8")

  checkClLocal(clSetKernelArg(kResAddE6, 0, sizeof(cl_mem).csize_t, addr bufX_E6), "8b")
  checkClLocal(clSetKernelArg(kResAddE6, 1, sizeof(cl_mem).csize_t, addr bufXProj_E6), "8b")
  checkClLocal(clSetKernelArg(kResAddE6, 2, sizeof(int32).csize_t, addr dimVar), "8b")
  checkClLocal(clEnqueueNDRangeKernel(hostQueue, kResAddE6, 1, nil, addr gDim, addr l64, 0, nil, nil), "enq 8b")
  checkClLocal(clFinish(hostQueue), "finish E6 Layer 0")

  # 2. Execucao F1.2F (1 UNICO DESPACHO DA CPU DISPARANDO A CAMADA 0 NA GPU)
  var initStatus: array[8, int32]
  for i in 0 ..< 8: initStatus[i] = -999
  checkClLocal(clEnqueueWriteBuffer(hostQueue, bufStatus, 1, 0, (8 * sizeof(int32)).csize_t, addr initStatus[0], 0, nil, nil), "stat")

  checkClLocal(clSetKernelArg(kParentLayer, 0, sizeof(cl_mem).csize_t, addr bufX_F1), "a0")
  checkClLocal(clSetKernelArg(kParentLayer, 1, sizeof(cl_mem).csize_t, addr bufNormX_F1), "a1")
  checkClLocal(clSetKernelArg(kParentLayer, 2, sizeof(cl_mem).csize_t, addr bufQ_F1), "a2")
  checkClLocal(clSetKernelArg(kParentLayer, 3, sizeof(cl_mem).csize_t, addr bufK_F1), "a3")
  checkClLocal(clSetKernelArg(kParentLayer, 4, sizeof(cl_mem).csize_t, addr bufV_F1), "a4")
  checkClLocal(clSetKernelArg(kParentLayer, 5, sizeof(cl_mem).csize_t, addr bufKvCache_F1), "a5")
  checkClLocal(clSetKernelArg(kParentLayer, 6, sizeof(cl_mem).csize_t, addr bufAttOut_F1), "a6")
  checkClLocal(clSetKernelArg(kParentLayer, 7, sizeof(cl_mem).csize_t, addr bufXProj_F1), "a7")
  checkClLocal(clSetKernelArg(kParentLayer, 8, sizeof(cl_mem).csize_t, addr bufFfnAct_F1), "a8")
  checkClLocal(clSetKernelArg(kParentLayer, 9, sizeof(cl_mem).csize_t, addr weightsVramBuf), "a9")
  checkClLocal(clSetKernelArg(kParentLayer, 10, sizeof(cl_mem).csize_t, addr bufOffsets_F1), "a10")
  checkClLocal(clSetKernelArg(kParentLayer, 11, sizeof(int32).csize_t, addr layerIdx), "a11")
  checkClLocal(clSetKernelArg(kParentLayer, 12, sizeof(int32).csize_t, addr currentPos), "a12")
  checkClLocal(clSetKernelArg(kParentLayer, 13, sizeof(cl_mem).csize_t, addr bufStatus), "a13")

  var gwsParent: csize_t = 1
  var lwsParent: csize_t = 1
  let t0 = cpuTime()
  checkClLocal(clEnqueueNDRangeKernel(hostQueue, kParentLayer, 1, nil, addr gwsParent, addr lwsParent, 0, nil, nil), "enq parent Layer 0")
  checkClLocal(clFinish(hostQueue), "finish F1 Layer 0")
  let t1 = cpuTime()

  var finalStatus: array[8, int32]
  checkClLocal(clEnqueueReadBuffer(hostQueue, bufStatus, 1, 0, (8 * sizeof(int32)).csize_t, addr finalStatus[0], 0, nil, nil), "read stat")

  var xOut_E6: array[DIM, float32]
  var xOut_F1: array[DIM, float32]
  checkClLocal(clEnqueueReadBuffer(hostQueue, bufX_E6, 1, 0, (DIM * sizeof(float32)).csize_t, addr xOut_E6[0], 0, nil, nil), "r xOut E6")
  checkClLocal(clEnqueueReadBuffer(hostQueue, bufX_F1, 1, 0, (DIM * sizeof(float32)).csize_t, addr xOut_F1[0], 0, nil, nil), "r xOut F1")

  var maxDiff: float32 = 0.0
  var sumDiff: float64 = 0.0
  var nanCount = 0

  for i in 0 ..< DIM:
    if xOut_F1[i].classify in {fcNan, fcInf, fcNegInf}: nanCount.inc
    let d = abs(xOut_F1[i] - xOut_E6[i])
    if d > maxDiff: maxDiff = d
    sumDiff += d
  let mae = sumDiff / DIM.float64

  var allPassStatus = true
  for i in 0 ..< 8:
    if finalStatus[i] != CLK_SUCCESS: allPassStatus = false

  echo "  Status dos 8 Passos da Camada 0: ", finalStatus
  echo "  Max Diff Saida da Camada 0 (L_inf): ", maxDiff
  echo "  MAE Saida da Camada 0: ", mae
  echo "  NaNs/Infs: ", nanCount
  echo "  Latencia Camada 0 Completa na GPU: ", (t1 - t0) * 1000.0, " ms"

  let passScen = allPassStatus and maxDiff < 1e-4 and mae < 1e-5 and nanCount == 0
  echo "  Resultado Subgate F1.2F (Camada 0): ", (if passScen: "PASS TOTAL" else: "FAIL")

  let subgateJson = %*{
    "gate": "F1.2F",
    "target": "Camada 0 Completa Transformer Real Device-Enqueue vs E6",
    "timestamp": $now(),
    "step_statuses": finalStatus,
    "max_diff_linf": maxDiff,
    "mae": mae,
    "nan_count": nanCount,
    "latency_ms": (t1 - t0) * 1000.0,
    "pass": passScen,
    "verdict": (if passScen: "PASS TOTAL" else: "FAIL")
  }

  writeFile("GPU-LLM-011/metrics/f1_2f_layer_complete_metrics.json", pretty(subgateJson))
  echo "Metricas salvas em GPU-LLM-011/metrics/f1_2f_layer_complete_metrics.json"

  # Cleanup
  checkClLocal(clReleaseKernel(kRmsnormE6), "rel")
  checkClLocal(clReleaseKernel(kQkvE6), "rel")
  checkClLocal(clReleaseKernel(kRopeE6), "rel")
  checkClLocal(clReleaseKernel(kAttnE6), "rel")
  checkClLocal(clReleaseKernel(kMatmulE6), "rel")
  checkClLocal(clReleaseKernel(kResAddE6), "rel")
  checkClLocal(clReleaseKernel(kFfnE6), "rel")
  checkClLocal(clReleaseKernel(kParentLayer), "rel")
  checkClLocal(clReleaseMemObject(bufX_E6), "rel")
  checkClLocal(clReleaseMemObject(bufNormX_E6), "rel")
  checkClLocal(clReleaseMemObject(bufQ_E6), "rel")
  checkClLocal(clReleaseMemObject(bufK_E6), "rel")
  checkClLocal(clReleaseMemObject(bufV_E6), "rel")
  checkClLocal(clReleaseMemObject(bufKvCache_E6), "rel")
  checkClLocal(clReleaseMemObject(bufAttOut_E6), "rel")
  checkClLocal(clReleaseMemObject(bufXProj_E6), "rel")
  checkClLocal(clReleaseMemObject(bufFfnAct_E6), "rel")
  checkClLocal(clReleaseMemObject(bufX_F1), "rel")
  checkClLocal(clReleaseMemObject(bufNormX_F1), "rel")
  checkClLocal(clReleaseMemObject(bufQ_F1), "rel")
  checkClLocal(clReleaseMemObject(bufK_F1), "rel")
  checkClLocal(clReleaseMemObject(bufV_F1), "rel")
  checkClLocal(clReleaseMemObject(bufKvCache_F1), "rel")
  checkClLocal(clReleaseMemObject(bufAttOut_F1), "rel")
  checkClLocal(clReleaseMemObject(bufXProj_F1), "rel")
  checkClLocal(clReleaseMemObject(bufFfnAct_F1), "rel")
  checkClLocal(clReleaseMemObject(bufOffsets_F1), "rel")
  checkClLocal(clReleaseMemObject(bufStatus), "rel")
  checkClLocal(clReleaseMemObject(weightsVramBuf), "rel")
  checkClLocal(clReleaseProgram(progE6), "rel")
  checkClLocal(clReleaseProgram(progF1), "rel")
  checkClLocal(clReleaseCommandQueue(devQueue), "rel")
  checkClLocal(clReleaseCommandQueue(hostQueue), "rel")
  checkClLocal(clReleaseContext(ctx), "rel")

when isMainModule:
  main()
