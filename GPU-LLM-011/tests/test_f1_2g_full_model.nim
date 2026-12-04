# Harness de Validacao F1.2G: Integracao das 22 Camadas e Comparacao de Logits contra E6
import opencl_f_wrapper, ../../src/gguf_reader
import std/[streams, strformat, times, tables, strutils, os, math, json]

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

  FullModelGpuState = object
    current_token: int32
    token_position: int32
    max_tokens: int32
    eos_token: int32
    generation_finished: int32
    current_layer: int32
    total_gpu_dispatches: int32

proc checkClLocal(err: cl_int, op: string) =
  if err != CL_SUCCESS:
    echo "FALHA OpenCL em ", op, ": erro ", err
    quit(1)

proc main() =
  echo "=== GPU-LLM-011: Subgate F1.2G — 22 Camadas + Logits (Device Enqueue vs E6) ==="
  if not initOpenCL2():
    echo "FALHA: Nao foi possivel carregar OpenCL 2.0"
    quit(1)

  let modelPath = "models/tinyllama-1.1b-chat-v1.0.Q8_0.gguf"
  let modelInfo = inspectLlamaGguf(modelPath)

  var layers = newSeq[LayerOffsetsStruct](22)
  for l in 0 ..< 22:
    layers[l].attn_norm = modelInfo.dataOffset + modelInfo.tensors[fmt"blk.{l}.attn_norm.weight"].offset
    layers[l].attn_q    = modelInfo.dataOffset + modelInfo.tensors[fmt"blk.{l}.attn_q.weight"].offset
    layers[l].attn_k    = modelInfo.dataOffset + modelInfo.tensors[fmt"blk.{l}.attn_k.weight"].offset
    layers[l].attn_v    = modelInfo.dataOffset + modelInfo.tensors[fmt"blk.{l}.attn_v.weight"].offset
    layers[l].attn_out  = modelInfo.dataOffset + modelInfo.tensors[fmt"blk.{l}.attn_output.weight"].offset
    layers[l].ffn_norm  = modelInfo.dataOffset + modelInfo.tensors[fmt"blk.{l}.ffn_norm.weight"].offset
    layers[l].ffn_gate  = modelInfo.dataOffset + modelInfo.tensors[fmt"blk.{l}.ffn_gate.weight"].offset
    layers[l].ffn_up    = modelInfo.dataOffset + modelInfo.tensors[fmt"blk.{l}.ffn_up.weight"].offset
    layers[l].ffn_down  = modelInfo.dataOffset + modelInfo.tensors[fmt"blk.{l}.ffn_down.weight"].offset

  let offEmbd    = modelInfo.dataOffset + modelInfo.tensors["token_embd.weight"].offset
  let offOutNorm = modelInfo.dataOffset + modelInfo.tensors["output_norm.weight"].offset
  let offLmHead  = modelInfo.dataOffset + modelInfo.tensors["output.weight"].offset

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

  # Fila On-Device (Tamanho de 256 KB)
  var queueProps: array[5, cl_queue_properties]
  queueProps[0] = CL_QUEUE_PROPERTIES
  queueProps[1] = (CL_QUEUE_ON_DEVICE or CL_QUEUE_ON_DEVICE_DEFAULT or CL_QUEUE_OUT_OF_ORDER_EXEC_MODE_ENABLE).cl_queue_properties
  queueProps[2] = CL_QUEUE_SIZE
  queueProps[3] = 4194304 # 4 MB (Device Max: 8 MB, Preferred: 256 KB)
  queueProps[4] = 0
  let devQueue = clCreateCommandQueueWithProperties(ctx, dev, addr queueProps[0], addr err)
  checkClLocal(err, "clCreateCommandQueueWithProperties devQueue")

  # Aloca pesos completos (1.17 GB em VRAM)
  let totalWeightsBytes = csize_t(modelInfo.fileSize)
  echo "Alocando buffer de pesos global na VRAM: ", totalWeightsBytes, " bytes (1.17 GB)..."
  let weightsVramBuf = clCreateBuffer(ctx, CL_MEM_READ_WRITE, totalWeightsBytes, nil, addr err)
  checkClLocal(err, "clCreateBuffer weightsVramBuf")

  echo "Fazendo streaming do arquivo GGUF para a VRAM (chunks de 64 MB)..."
  const CHUNK_SIZE = 64 * 1024 * 1024
  var fs = openFileStream(modelPath, fmRead)
  var uploadedBytes = 0
  var chunkBuf = newSeq[uint8](CHUNK_SIZE)
  while uploadedBytes < int(totalWeightsBytes):
    let toRead = min(CHUNK_SIZE, int(totalWeightsBytes) - uploadedBytes)
    let bytesRead = fs.readData(addr chunkBuf[0], toRead)
    if bytesRead <= 0: break
    checkClLocal(clEnqueueWriteBuffer(hostQueue, weightsVramBuf, 1, csize_t(uploadedBytes), csize_t(bytesRead), addr chunkBuf[0], 0, nil, nil), "upload chunk")
    uploadedBytes += bytesRead
  fs.close()
  checkClLocal(clFinish(hostQueue), "clFinish weights upload")
  echo "Upload concluido com sucesso!"

  # Compila Programas E6 e F1.2G
  echo "Compilando programa de referencia E6..."
  let e6Source = readFile("kernels/tinyllama_phase_e6.cl")
  var e6SrcCString = cstring(e6Source)
  var e6SrcLen = e6Source.len.csize_t
  let progE6 = clCreateProgramWithSource(ctx, 1, cast[cstringArray](addr e6SrcCString), addr e6SrcLen, addr err)
  checkClLocal(clBuildProgram(progE6, 1, addr dev, nil, nil, nil), "build E6")

  let kEmbedScalE6 = clCreateKernel(progE6, "k_embed_token_scalar_e6", addr err)
  let kRmsnormE6   = clCreateKernel(progE6, "k_rmsnorm_e6", addr err)
  let kQkvE6       = clCreateKernel(progE6, "k_matmul_qkv_fused_e6", addr err)
  let kRopeE6      = clCreateKernel(progE6, "k_rope_e6", addr err)
  let kAttnE6      = clCreateKernel(progE6, "k_gqa_attention_parallel_e6", addr err)
  let kMatmulE6    = clCreateKernel(progE6, "k_matmul_q8_e6", addr err)
  let kResAddE6    = clCreateKernel(progE6, "k_residual_add_e6", addr err)
  let kFfnE6       = clCreateKernel(progE6, "k_fused_gate_up_swiglu_e6", addr err)

  echo "Compilando programa mestre F1.2G (OpenCL C 2.0)..."
  let f1Source = readFile("GPU-LLM-011/kernels/f1_2g_full_model.cl")
  var f1SrcCString = cstring(f1Source)
  var f1SrcLen = f1Source.len.csize_t
  let progF1 = clCreateProgramWithSource(ctx, 1, cast[cstringArray](addr f1SrcCString), addr f1SrcLen, addr err)
  checkClLocal(clBuildProgram(progF1, 1, addr dev, "-cl-std=CL2.0", nil, nil), "build F1")
  let kParentFull = clCreateKernel(progF1, "parent_full_generation_start", addr err)

  const DIM = 2048
  const HIDDEN_DIM = 5632
  const NUM_HEADS = 32
  const NUM_KV_HEADS = 4
  const HEAD_DIM = 64
  const MAX_CONTEXT = 512
  const VOCAB_SIZE = 32000

  # Buffers Referencia E6
  var bufX_E6       = clCreateBuffer(ctx, CL_MEM_READ_WRITE, (DIM * sizeof(float32)).csize_t, nil, addr err)
  var bufNormX_E6   = clCreateBuffer(ctx, CL_MEM_READ_WRITE, (DIM * sizeof(float32)).csize_t, nil, addr err)
  var bufQ_E6       = clCreateBuffer(ctx, CL_MEM_READ_WRITE, (DIM * sizeof(float32)).csize_t, nil, addr err)
  var bufK_E6       = clCreateBuffer(ctx, CL_MEM_READ_WRITE, (256 * sizeof(float32)).csize_t, nil, addr err)
  var bufV_E6       = clCreateBuffer(ctx, CL_MEM_READ_WRITE, (256 * sizeof(float32)).csize_t, nil, addr err)
  var bufKvCache_E6 = clCreateBuffer(ctx, CL_MEM_READ_WRITE, (22 * 2 * MAX_CONTEXT * NUM_KV_HEADS * HEAD_DIM * sizeof(float32)).csize_t, nil, addr err)
  var bufAttOut_E6  = clCreateBuffer(ctx, CL_MEM_READ_WRITE, (DIM * sizeof(float32)).csize_t, nil, addr err)
  var bufXProj_E6   = clCreateBuffer(ctx, CL_MEM_READ_WRITE, (DIM * sizeof(float32)).csize_t, nil, addr err)
  var bufFfnAct_E6  = clCreateBuffer(ctx, CL_MEM_READ_WRITE, (HIDDEN_DIM * sizeof(float32)).csize_t, nil, addr err)
  var bufLogits_E6  = clCreateBuffer(ctx, CL_MEM_READ_WRITE, (VOCAB_SIZE * sizeof(float32)).csize_t, nil, addr err)

  # Buffers F1.2G (Device Enqueue)
  var bufX_F1       = clCreateBuffer(ctx, CL_MEM_READ_WRITE, (DIM * sizeof(float32)).csize_t, nil, addr err)
  var bufNormX_F1   = clCreateBuffer(ctx, CL_MEM_READ_WRITE, (DIM * sizeof(float32)).csize_t, nil, addr err)
  var bufQ_F1       = clCreateBuffer(ctx, CL_MEM_READ_WRITE, (DIM * sizeof(float32)).csize_t, nil, addr err)
  var bufK_F1       = clCreateBuffer(ctx, CL_MEM_READ_WRITE, (256 * sizeof(float32)).csize_t, nil, addr err)
  var bufV_F1       = clCreateBuffer(ctx, CL_MEM_READ_WRITE, (256 * sizeof(float32)).csize_t, nil, addr err)
  var bufKvCache_F1 = clCreateBuffer(ctx, CL_MEM_READ_WRITE, (22 * 2 * MAX_CONTEXT * NUM_KV_HEADS * HEAD_DIM * sizeof(float32)).csize_t, nil, addr err)
  var bufAttOut_F1  = clCreateBuffer(ctx, CL_MEM_READ_WRITE, (DIM * sizeof(float32)).csize_t, nil, addr err)
  var bufXProj_F1   = clCreateBuffer(ctx, CL_MEM_READ_WRITE, (DIM * sizeof(float32)).csize_t, nil, addr err)
  var bufFfnAct_F1  = clCreateBuffer(ctx, CL_MEM_READ_WRITE, (HIDDEN_DIM * sizeof(float32)).csize_t, nil, addr err)
  var bufLogits_F1  = clCreateBuffer(ctx, CL_MEM_READ_WRITE, (VOCAB_SIZE * sizeof(float32)).csize_t, nil, addr err)
  var bufHistory_F1 = clCreateBuffer(ctx, CL_MEM_READ_WRITE, (32 * sizeof(int32)).csize_t, nil, addr err)
  var bufState_F1   = clCreateBuffer(ctx, CL_MEM_READ_WRITE, sizeof(FullModelGpuState).csize_t, nil, addr err)
  var bufLayers_F1  = clCreateBuffer(ctx, CL_MEM_READ_WRITE, (22 * sizeof(LayerOffsetsStruct)).csize_t, nil, addr err)
  var bufStatus_F1  = clCreateBuffer(ctx, CL_MEM_READ_WRITE, (8 * sizeof(int32)).csize_t, nil, addr err)

  # Upload tabela de offsets para VRAM
  checkClLocal(clEnqueueWriteBuffer(hostQueue, bufLayers_F1, 1, 0, (22 * sizeof(LayerOffsetsStruct)).csize_t, addr layers[0], 0, nil, nil), "upload layer offsets")

  var dimVar: int32 = DIM.int32
  var hiddenDimVar: int32 = HIDDEN_DIM.int32
  var vocabVar: int32 = VOCAB_SIZE.int32
  var gDim: csize_t = DIM
  var l64: csize_t = 64
  var gQkv: csize_t = 2560
  var l256: csize_t = 256
  var gRope: csize_t = 32
  var gAttn: csize_t = 32 * 32
  var l32: csize_t = 32
  var gFfn: csize_t = HIDDEN_DIM
  var gVocab: csize_t = VOCAB_SIZE

  # Prompt inicial de teste (Token 1 = Bos)
  let promptToken: int32 = 1
  let posVar: int32 = 0

  # 1. Execucao Referencia E6 (Pre-enfileirada pelo Host para 1 token)
  echo "Executando 1 token de inferencia na Referencia E6..."
  var tokVar = promptToken
  checkClLocal(clSetKernelArg(kEmbedScalE6, 0, sizeof(cl_mem).csize_t, addr bufX_E6), "e6 emb")
  checkClLocal(clSetKernelArg(kEmbedScalE6, 1, sizeof(cl_mem).csize_t, addr weightsVramBuf), "e6 emb")
  checkClLocal(clSetKernelArg(kEmbedScalE6, 2, sizeof(uint64).csize_t, addr offEmbd), "e6 emb")
  checkClLocal(clSetKernelArg(kEmbedScalE6, 3, sizeof(int32).csize_t, addr tokVar), "e6 emb")
  checkClLocal(clEnqueueNDRangeKernel(hostQueue, kEmbedScalE6, 1, nil, addr gDim, addr l64, 0, nil, nil), "enq emb")

  for l in 0 ..< 22:
    var lVar: int32 = l.int32
    var pVar: int32 = posVar
    # Attn Norm
    checkClLocal(clSetKernelArg(kRmsnormE6, 0, sizeof(cl_mem).csize_t, addr bufNormX_E6), "norm")
    checkClLocal(clSetKernelArg(kRmsnormE6, 1, sizeof(cl_mem).csize_t, addr bufX_E6), "norm")
    checkClLocal(clSetKernelArg(kRmsnormE6, 2, sizeof(cl_mem).csize_t, addr weightsVramBuf), "norm")
    checkClLocal(clSetKernelArg(kRmsnormE6, 3, sizeof(uint64).csize_t, addr layers[l].attn_norm), "norm")
    checkClLocal(clSetKernelArg(kRmsnormE6, 4, sizeof(int32).csize_t, addr dimVar), "norm")
    checkClLocal(clEnqueueNDRangeKernel(hostQueue, kRmsnormE6, 1, nil, addr gDim, addr l64, 0, nil, nil), "enq norm")
    # QKV
    checkClLocal(clSetKernelArg(kQkvE6, 0, sizeof(cl_mem).csize_t, addr bufQ_E6), "qkv")
    checkClLocal(clSetKernelArg(kQkvE6, 1, sizeof(cl_mem).csize_t, addr bufK_E6), "qkv")
    checkClLocal(clSetKernelArg(kQkvE6, 2, sizeof(cl_mem).csize_t, addr bufV_E6), "qkv")
    checkClLocal(clSetKernelArg(kQkvE6, 3, sizeof(cl_mem).csize_t, addr bufNormX_E6), "qkv")
    checkClLocal(clSetKernelArg(kQkvE6, 4, sizeof(cl_mem).csize_t, addr weightsVramBuf), "qkv")
    checkClLocal(clSetKernelArg(kQkvE6, 5, sizeof(uint64).csize_t, addr layers[l].attn_q), "qkv")
    checkClLocal(clSetKernelArg(kQkvE6, 6, sizeof(uint64).csize_t, addr layers[l].attn_k), "qkv")
    checkClLocal(clSetKernelArg(kQkvE6, 7, sizeof(uint64).csize_t, addr layers[l].attn_v), "qkv")
    checkClLocal(clSetKernelArg(kQkvE6, 8, sizeof(int32).csize_t, addr dimVar), "qkv")
    checkClLocal(clEnqueueNDRangeKernel(hostQueue, kQkvE6, 1, nil, addr gQkv, addr l256, 0, nil, nil), "enq qkv")
    # RoPE
    checkClLocal(clSetKernelArg(kRopeE6, 0, sizeof(cl_mem).csize_t, addr bufQ_E6), "rope")
    checkClLocal(clSetKernelArg(kRopeE6, 1, sizeof(cl_mem).csize_t, addr bufK_E6), "rope")
    checkClLocal(clSetKernelArg(kRopeE6, 2, sizeof(cl_mem).csize_t, addr bufV_E6), "rope")
    checkClLocal(clSetKernelArg(kRopeE6, 3, sizeof(cl_mem).csize_t, addr bufKvCache_E6), "rope")
    checkClLocal(clSetKernelArg(kRopeE6, 4, sizeof(int32).csize_t, addr lVar), "rope")
    checkClLocal(clSetKernelArg(kRopeE6, 5, sizeof(int32).csize_t, addr pVar), "rope")
    checkClLocal(clEnqueueNDRangeKernel(hostQueue, kRopeE6, 1, nil, addr gRope, addr gRope, 0, nil, nil), "enq rope")
    # Attn
    checkClLocal(clSetKernelArg(kAttnE6, 0, sizeof(cl_mem).csize_t, addr bufAttOut_E6), "attn")
    checkClLocal(clSetKernelArg(kAttnE6, 1, sizeof(cl_mem).csize_t, addr bufQ_E6), "attn")
    checkClLocal(clSetKernelArg(kAttnE6, 2, sizeof(cl_mem).csize_t, addr bufKvCache_E6), "attn")
    checkClLocal(clSetKernelArg(kAttnE6, 3, sizeof(int32).csize_t, addr lVar), "attn")
    checkClLocal(clSetKernelArg(kAttnE6, 4, sizeof(int32).csize_t, addr pVar), "attn")
    checkClLocal(clEnqueueNDRangeKernel(hostQueue, kAttnE6, 1, nil, addr gAttn, addr l32, 0, nil, nil), "enq attn")
    # Proj + Res
    checkClLocal(clSetKernelArg(kMatmulE6, 0, sizeof(cl_mem).csize_t, addr bufXProj_E6), "proj")
    checkClLocal(clSetKernelArg(kMatmulE6, 1, sizeof(cl_mem).csize_t, addr bufAttOut_E6), "proj")
    checkClLocal(clSetKernelArg(kMatmulE6, 2, sizeof(cl_mem).csize_t, addr weightsVramBuf), "proj")
    checkClLocal(clSetKernelArg(kMatmulE6, 3, sizeof(uint64).csize_t, addr layers[l].attn_out), "proj")
    checkClLocal(clSetKernelArg(kMatmulE6, 4, sizeof(int32).csize_t, addr dimVar), "proj")
    checkClLocal(clSetKernelArg(kMatmulE6, 5, sizeof(int32).csize_t, addr dimVar), "proj")
    checkClLocal(clEnqueueNDRangeKernel(hostQueue, kMatmulE6, 1, nil, addr gDim, addr l64, 0, nil, nil), "enq proj")

    checkClLocal(clSetKernelArg(kResAddE6, 0, sizeof(cl_mem).csize_t, addr bufX_E6), "res")
    checkClLocal(clSetKernelArg(kResAddE6, 1, sizeof(cl_mem).csize_t, addr bufXProj_E6), "res")
    checkClLocal(clSetKernelArg(kResAddE6, 2, sizeof(int32).csize_t, addr dimVar), "res")
    checkClLocal(clEnqueueNDRangeKernel(hostQueue, kResAddE6, 1, nil, addr gDim, addr l64, 0, nil, nil), "enq res")
    # FFN Norm
    checkClLocal(clSetKernelArg(kRmsnormE6, 0, sizeof(cl_mem).csize_t, addr bufNormX_E6), "fnorm")
    checkClLocal(clSetKernelArg(kRmsnormE6, 1, sizeof(cl_mem).csize_t, addr bufX_E6), "fnorm")
    checkClLocal(clSetKernelArg(kRmsnormE6, 2, sizeof(cl_mem).csize_t, addr weightsVramBuf), "fnorm")
    checkClLocal(clSetKernelArg(kRmsnormE6, 3, sizeof(uint64).csize_t, addr layers[l].ffn_norm), "fnorm")
    checkClLocal(clSetKernelArg(kRmsnormE6, 4, sizeof(int32).csize_t, addr dimVar), "fnorm")
    checkClLocal(clEnqueueNDRangeKernel(hostQueue, kRmsnormE6, 1, nil, addr gDim, addr l64, 0, nil, nil), "enq fnorm")
    # SwiGLU
    checkClLocal(clSetKernelArg(kFfnE6, 0, sizeof(cl_mem).csize_t, addr bufFfnAct_E6), "swi")
    checkClLocal(clSetKernelArg(kFfnE6, 1, sizeof(cl_mem).csize_t, addr bufNormX_E6), "swi")
    checkClLocal(clSetKernelArg(kFfnE6, 2, sizeof(cl_mem).csize_t, addr weightsVramBuf), "swi")
    checkClLocal(clSetKernelArg(kFfnE6, 3, sizeof(uint64).csize_t, addr layers[l].ffn_gate), "swi")
    checkClLocal(clSetKernelArg(kFfnE6, 4, sizeof(uint64).csize_t, addr layers[l].ffn_up), "swi")
    checkClLocal(clSetKernelArg(kFfnE6, 5, sizeof(int32).csize_t, addr dimVar), "swi")
    checkClLocal(clSetKernelArg(kFfnE6, 6, sizeof(int32).csize_t, addr hiddenDimVar), "swi")
    checkClLocal(clEnqueueNDRangeKernel(hostQueue, kFfnE6, 1, nil, addr gFfn, addr l256, 0, nil, nil), "enq swi")
    # Down + Res
    checkClLocal(clSetKernelArg(kMatmulE6, 0, sizeof(cl_mem).csize_t, addr bufXProj_E6), "down")
    checkClLocal(clSetKernelArg(kMatmulE6, 1, sizeof(cl_mem).csize_t, addr bufFfnAct_E6), "down")
    checkClLocal(clSetKernelArg(kMatmulE6, 2, sizeof(cl_mem).csize_t, addr weightsVramBuf), "down")
    checkClLocal(clSetKernelArg(kMatmulE6, 3, sizeof(uint64).csize_t, addr layers[l].ffn_down), "down")
    checkClLocal(clSetKernelArg(kMatmulE6, 4, sizeof(int32).csize_t, addr dimVar), "down")
    checkClLocal(clSetKernelArg(kMatmulE6, 5, sizeof(int32).csize_t, addr hiddenDimVar), "down")
    checkClLocal(clEnqueueNDRangeKernel(hostQueue, kMatmulE6, 1, nil, addr gDim, addr l64, 0, nil, nil), "enq down")

    checkClLocal(clSetKernelArg(kResAddE6, 0, sizeof(cl_mem).csize_t, addr bufX_E6), "res2")
    checkClLocal(clSetKernelArg(kResAddE6, 1, sizeof(cl_mem).csize_t, addr bufXProj_E6), "res2")
    checkClLocal(clSetKernelArg(kResAddE6, 2, sizeof(int32).csize_t, addr dimVar), "res2")
    checkClLocal(clEnqueueNDRangeKernel(hostQueue, kResAddE6, 1, nil, addr gDim, addr l64, 0, nil, nil), "enq res2")

  # Final Norm + LM Head E6
  checkClLocal(clSetKernelArg(kRmsnormE6, 0, sizeof(cl_mem).csize_t, addr bufNormX_E6), "outnorm")
  checkClLocal(clSetKernelArg(kRmsnormE6, 1, sizeof(cl_mem).csize_t, addr bufX_E6), "outnorm")
  checkClLocal(clSetKernelArg(kRmsnormE6, 2, sizeof(cl_mem).csize_t, addr weightsVramBuf), "outnorm")
  checkClLocal(clSetKernelArg(kRmsnormE6, 3, sizeof(uint64).csize_t, addr offOutNorm), "outnorm")
  checkClLocal(clSetKernelArg(kRmsnormE6, 4, sizeof(int32).csize_t, addr dimVar), "outnorm")
  checkClLocal(clEnqueueNDRangeKernel(hostQueue, kRmsnormE6, 1, nil, addr gDim, addr l64, 0, nil, nil), "enq outnorm")

  checkClLocal(clSetKernelArg(kMatmulE6, 0, sizeof(cl_mem).csize_t, addr bufLogits_E6), "head")
  checkClLocal(clSetKernelArg(kMatmulE6, 1, sizeof(cl_mem).csize_t, addr bufNormX_E6), "head")
  checkClLocal(clSetKernelArg(kMatmulE6, 2, sizeof(cl_mem).csize_t, addr weightsVramBuf), "head")
  checkClLocal(clSetKernelArg(kMatmulE6, 3, sizeof(uint64).csize_t, addr offLmHead), "head")
  checkClLocal(clSetKernelArg(kMatmulE6, 4, sizeof(int32).csize_t, addr vocabVar), "head")
  checkClLocal(clSetKernelArg(kMatmulE6, 5, sizeof(int32).csize_t, addr dimVar), "head")
  checkClLocal(clEnqueueNDRangeKernel(hostQueue, kMatmulE6, 1, nil, addr gVocab, addr l64, 0, nil, nil), "enq head")
  checkClLocal(clFinish(hostQueue), "finish E6 full pass")

  # 2. Execucao F1.2G (1 UNICO DESPACHO DA CPU DISPARANDO O CONTROLADOR MESTRE NA GPU)
  echo "Executando 1 token de inferencia completo em F1.2G via Device-Side Enqueue..."
  var initState = FullModelGpuState(
    current_token: promptToken,
    token_position: 0,
    max_tokens: 1, # Executa 1 token e gera logits
    eos_token: 2,
    generation_finished: 0,
    current_layer: 0,
    total_gpu_dispatches: 0
  )
  checkClLocal(clEnqueueWriteBuffer(hostQueue, bufState_F1, 1, 0, sizeof(FullModelGpuState).csize_t, addr initState, 0, nil, nil), "w state")

  var uOffEmbd = cast[uint64](offEmbd)
  var uOffOutNorm = cast[uint64](offOutNorm)
  var uOffLmHead = cast[uint64](offLmHead)

  checkClLocal(clSetKernelArg(kParentFull, 0, sizeof(cl_mem).csize_t, addr bufState_F1), "a0")
  checkClLocal(clSetKernelArg(kParentFull, 1, sizeof(cl_mem).csize_t, addr bufX_F1), "a1")
  checkClLocal(clSetKernelArg(kParentFull, 2, sizeof(cl_mem).csize_t, addr bufNormX_F1), "a2")
  checkClLocal(clSetKernelArg(kParentFull, 3, sizeof(cl_mem).csize_t, addr bufQ_F1), "a3")
  checkClLocal(clSetKernelArg(kParentFull, 4, sizeof(cl_mem).csize_t, addr bufK_F1), "a4")
  checkClLocal(clSetKernelArg(kParentFull, 5, sizeof(cl_mem).csize_t, addr bufV_F1), "a5")
  checkClLocal(clSetKernelArg(kParentFull, 6, sizeof(cl_mem).csize_t, addr bufKvCache_F1), "a6")
  checkClLocal(clSetKernelArg(kParentFull, 7, sizeof(cl_mem).csize_t, addr bufAttOut_F1), "a7")
  checkClLocal(clSetKernelArg(kParentFull, 8, sizeof(cl_mem).csize_t, addr bufXProj_F1), "a8")
  checkClLocal(clSetKernelArg(kParentFull, 9, sizeof(cl_mem).csize_t, addr bufFfnAct_F1), "a9")
  checkClLocal(clSetKernelArg(kParentFull, 10, sizeof(cl_mem).csize_t, addr bufLogits_F1), "a10")
  checkClLocal(clSetKernelArg(kParentFull, 11, sizeof(cl_mem).csize_t, addr bufHistory_F1), "a11")
  checkClLocal(clSetKernelArg(kParentFull, 12, sizeof(cl_mem).csize_t, addr weightsVramBuf), "a12")
  checkClLocal(clSetKernelArg(kParentFull, 13, sizeof(cl_mem).csize_t, addr bufLayers_F1), "a13")
  checkClLocal(clSetKernelArg(kParentFull, 14, sizeof(uint64).csize_t, addr uOffEmbd), "a14")
  checkClLocal(clSetKernelArg(kParentFull, 15, sizeof(uint64).csize_t, addr uOffOutNorm), "a15")
  checkClLocal(clSetKernelArg(kParentFull, 16, sizeof(uint64).csize_t, addr uOffLmHead), "a16")
  checkClLocal(clSetKernelArg(kParentFull, 17, sizeof(cl_mem).csize_t, addr bufStatus_F1), "a17")

  var gwsParent: csize_t = 1
  var lwsParent: csize_t = 1
  let t0 = cpuTime()
  checkClLocal(clEnqueueNDRangeKernel(hostQueue, kParentFull, 1, nil, addr gwsParent, addr lwsParent, 0, nil, nil), "enq parent Full")
  checkClLocal(clFinish(hostQueue), "finish F1 full generation")
  let t1 = cpuTime()

  var finalState: FullModelGpuState
  checkClLocal(clEnqueueReadBuffer(hostQueue, bufState_F1, 1, 0, sizeof(FullModelGpuState).csize_t, addr finalState, 0, nil, nil), "r state")

  var statArr: array[8, int32]
  checkClLocal(clEnqueueReadBuffer(hostQueue, bufStatus_F1, 1, 0, (8 * sizeof(int32)).csize_t, addr statArr[0], 0, nil, nil), "r stat")
  echo "  Status retornado pelo parent_full: ", statArr[0]

  var xE6 = newSeq[float32](DIM)
  var xF1 = newSeq[float32](DIM)
  checkClLocal(clEnqueueReadBuffer(hostQueue, bufX_E6, 1, 0, (DIM * sizeof(float32)).csize_t, addr xE6[0], 0, nil, nil), "r x E6")
  checkClLocal(clEnqueueReadBuffer(hostQueue, bufX_F1, 1, 0, (DIM * sizeof(float32)).csize_t, addr xF1[0], 0, nil, nil), "r x F1")
  var maxDiffX: float32 = 0.0
  for i in 0 ..< DIM:
    let d = abs(xF1[i] - xE6[i])
    if d > maxDiffX: maxDiffX = d
  echo "Diff x (pos-camadas) max: ", maxDiffX

  var logitsE6 = newSeq[float32](VOCAB_SIZE)
  var logitsF1 = newSeq[float32](VOCAB_SIZE)
  checkClLocal(clEnqueueReadBuffer(hostQueue, bufLogits_E6, 1, 0, (VOCAB_SIZE * sizeof(float32)).csize_t, addr logitsE6[0], 0, nil, nil), "r logits E6")
  checkClLocal(clEnqueueReadBuffer(hostQueue, bufLogits_F1, 1, 0, (VOCAB_SIZE * sizeof(float32)).csize_t, addr logitsF1[0], 0, nil, nil), "r logits F1")

  echo "Logits E6 [0..4]: ", logitsE6[0], ", ", logitsE6[1], ", ", logitsE6[2], ", ", logitsE6[3], ", ", logitsE6[4]
  echo "Logits F1 [0..4]: ", logitsF1[0], ", ", logitsF1[1], ", ", logitsF1[2], ", ", logitsF1[3], ", ", logitsF1[4]
  echo "Token History F1 [0]: ", finalState.current_token

  var maxDiffLogits: float32 = 0.0
  var sumDiffLogits: float64 = 0.0
  var nanCount = 0

  for i in 0 ..< VOCAB_SIZE:
    if logitsF1[i].classify in {fcNan, fcInf, fcNegInf}: nanCount.inc
    let d = abs(logitsF1[i] - logitsE6[i])
    if d > maxDiffLogits: maxDiffLogits = d
    sumDiffLogits += d
  let maeLogits = sumDiffLogits / VOCAB_SIZE.float64

  echo "  Total Dispatches GPU: ", finalState.total_gpu_dispatches
  echo "  Tokens Gerados: ", finalState.token_position
  echo "  Generation Finished Flag: ", finalState.generation_finished
  echo "  Max Diff Logits (L_inf): ", maxDiffLogits
  echo "  MAE Logits: ", maeLogits
  echo "  NaNs/Infs: ", nanCount
  echo "  Latencia Total 22 Camadas na GPU: ", (t1 - t0) * 1000.0, " ms"

  let passScen = maxDiffLogits < 1e-4 and maeLogits < 1e-5 and nanCount == 0 and finalState.generation_finished == 1
  echo "  Resultado Subgate F1.2G (22 Camadas): ", (if passScen: "PASS TOTAL" else: "FAIL")

  let subgateJson = %*{
    "gate": "F1.2G",
    "target": "22 Camadas Transformer + Logits Parity Device-Enqueue vs E6",
    "timestamp": $now(),
    "total_gpu_dispatches": finalState.total_gpu_dispatches,
    "tokens_generated": finalState.token_position,
    "generation_finished": finalState.generation_finished,
    "max_diff_logits_linf": maxDiffLogits,
    "mae_logits": maeLogits,
    "nan_count": nanCount,
    "latency_ms": (t1 - t0) * 1000.0,
    "pass": passScen,
    "verdict": (if passScen: "PASS TOTAL" else: "FAIL")
  }

  writeFile("GPU-LLM-011/metrics/f1_2g_full_model_metrics.json", pretty(subgateJson))
  echo "Metricas salvas em GPU-LLM-011/metrics/f1_2g_full_model_metrics.json"

  # Cleanup
  checkClLocal(clReleaseKernel(kEmbedScalE6), "rel")
  checkClLocal(clReleaseKernel(kRmsnormE6), "rel")
  checkClLocal(clReleaseKernel(kQkvE6), "rel")
  checkClLocal(clReleaseKernel(kRopeE6), "rel")
  checkClLocal(clReleaseKernel(kAttnE6), "rel")
  checkClLocal(clReleaseKernel(kMatmulE6), "rel")
  checkClLocal(clReleaseKernel(kResAddE6), "rel")
  checkClLocal(clReleaseKernel(kFfnE6), "rel")
  checkClLocal(clReleaseKernel(kParentFull), "rel")
  checkClLocal(clReleaseMemObject(bufX_E6), "rel")
  checkClLocal(clReleaseMemObject(bufNormX_E6), "rel")
  checkClLocal(clReleaseMemObject(bufQ_E6), "rel")
  checkClLocal(clReleaseMemObject(bufK_E6), "rel")
  checkClLocal(clReleaseMemObject(bufV_E6), "rel")
  checkClLocal(clReleaseMemObject(bufKvCache_E6), "rel")
  checkClLocal(clReleaseMemObject(bufAttOut_E6), "rel")
  checkClLocal(clReleaseMemObject(bufXProj_E6), "rel")
  checkClLocal(clReleaseMemObject(bufFfnAct_E6), "rel")
  checkClLocal(clReleaseMemObject(bufLogits_E6), "rel")
  checkClLocal(clReleaseMemObject(bufX_F1), "rel")
  checkClLocal(clReleaseMemObject(bufNormX_F1), "rel")
  checkClLocal(clReleaseMemObject(bufQ_F1), "rel")
  checkClLocal(clReleaseMemObject(bufK_F1), "rel")
  checkClLocal(clReleaseMemObject(bufV_F1), "rel")
  checkClLocal(clReleaseMemObject(bufKvCache_F1), "rel")
  checkClLocal(clReleaseMemObject(bufAttOut_F1), "rel")
  checkClLocal(clReleaseMemObject(bufXProj_F1), "rel")
  checkClLocal(clReleaseMemObject(bufFfnAct_F1), "rel")
  checkClLocal(clReleaseMemObject(bufLogits_F1), "rel")
  checkClLocal(clReleaseMemObject(bufHistory_F1), "rel")
  checkClLocal(clReleaseMemObject(bufState_F1), "rel")
  checkClLocal(clReleaseMemObject(bufLayers_F1), "rel")
  checkClLocal(clReleaseMemObject(bufStatus_F1), "rel")
  checkClLocal(clReleaseMemObject(weightsVramBuf), "rel")
  checkClLocal(clReleaseProgram(progE6), "rel")
  checkClLocal(clReleaseProgram(progF1), "rel")
  checkClLocal(clReleaseCommandQueue(devQueue), "rel")
  checkClLocal(clReleaseCommandQueue(hostQueue), "rel")
  checkClLocal(clReleaseContext(ctx), "rel")

when isMainModule:
  main()
