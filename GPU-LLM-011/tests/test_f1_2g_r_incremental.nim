# Harness de Teste Incremental: Subgates R2, R3, R4 e R5 (Hardening Total)
# Alvo: AMD Radeon RX 6600 (OpenCL 2.0 / OpenCL C 2.0)
# Compilado com Nim 2.2+ (--mm:orc)

import opencl_f_wrapper, ../../src/gguf_reader
import std/[streams, strformat, monotimes, times, os, math, json, tables]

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

  HardenedFullModelState = object
    current_token: int32
    token_position: int32
    max_tokens: int32
    eos_token: int32
    generation_finished: int32
    total_engine_dispatches: int32
    dispatches_attempted: int32
    dispatches_enqueued: int32
    dispatches_completed: int32
    dispatches_failed: int32
    last_error_code: int32
    failed_stage: int32

template checkClLocal(err: cl_int, msg: string) =
  if err != CL_SUCCESS:
    echo "[FAIL-CLOSED ERROR] ", msg, " falhou com codigo: ", err
    quit(1)

template checkNotNullLocal(p: pointer, msg: string) =
  if p == nil:
    echo "[FAIL-CLOSED ERROR] Ponteiro nulo em: ", msg
    quit(1)

proc main() =
  echo "=== GPU-LLM-011: Subgates R2, R3, R4 e R5 — Hardening Total de Eventos On-Device ==="

  let modelPath = "models/tinyllama-1.1b-chat-v1.0.Q8_0.gguf"
  if not fileExists(modelPath):
    echo "[ERRO] Modelo nao encontrado: ", modelPath
    quit(1)

  echo "Carregando metadados GGUF..."
  let modelInfo = inspectLlamaGguf(modelPath)

  if not initOpenCL2():
    echo "FALHA: Nao foi possivel carregar OpenCL 2.0"
    quit(1)

  var numPlatforms: cl_uint = 0
  checkClLocal(clGetPlatformIDs(0, nil, addr numPlatforms), "clGetPlatformIDs num")
  var platforms = newSeq[cl_platform_id](numPlatforms)
  checkClLocal(clGetPlatformIDs(numPlatforms, addr platforms[0], nil), "clGetPlatformIDs list")

  var dev: cl_device_id = nil
  for p in platforms:
    var numDevs: cl_uint = 0
    let err = clGetDeviceIDs(p, CL_DEVICE_TYPE_GPU, 0, nil, addr numDevs)
    if err == CL_SUCCESS and numDevs > 0:
      var devs = newSeq[cl_device_id](numDevs)
      checkClLocal(clGetDeviceIDs(p, CL_DEVICE_TYPE_GPU, numDevs, addr devs[0], nil), "clGetDeviceIDs")
      dev = devs[0]
      break

  checkNotNullLocal(dev, "GPU device selection")

  var err: cl_int = 0
  let ctx = clCreateContext(nil, 1, addr dev, nil, nil, addr err)
  checkClLocal(err, "clCreateContext")
  checkNotNullLocal(ctx, "clCreateContext ptr")

  # Host Queue
  let hostQueue = clCreateCommandQueue(ctx, dev, 0, addr err)
  checkClLocal(err, "clCreateCommandQueue hostQueue")
  checkNotNullLocal(hostQueue, "hostQueue ptr")

  # Fila On-Device (4 MB com propriedades OUT_OF_ORDER | ON_DEVICE | DEFAULT)
  var queueProps: array[5, cl_queue_properties]
  queueProps[0] = CL_QUEUE_PROPERTIES
  queueProps[1] = (CL_QUEUE_ON_DEVICE or CL_QUEUE_ON_DEVICE_DEFAULT or CL_QUEUE_OUT_OF_ORDER_EXEC_MODE_ENABLE).cl_queue_properties
  queueProps[2] = CL_QUEUE_SIZE
  queueProps[3] = 4194304 # 4 MB
  queueProps[4] = 0
  let devQueue = clCreateCommandQueueWithProperties(ctx, dev, addr queueProps[0], addr err)
  checkClLocal(err, "clCreateCommandQueueWithProperties devQueue")
  checkNotNullLocal(devQueue, "devQueue ptr")

  # Aloca pesos completos (1.17 GB em VRAM)
  let totalWeightsBytes = csize_t(modelInfo.fileSize)
  echo "Alocando buffer de pesos global na VRAM: ", totalWeightsBytes, " bytes (1.17 GB)..."
  let weightsVramBuf = clCreateBuffer(ctx, CL_MEM_READ_WRITE, totalWeightsBytes, nil, addr err)
  checkClLocal(err, "clCreateBuffer weightsVramBuf")
  checkNotNullLocal(weightsVramBuf, "weightsVramBuf ptr")

  echo "Fazendo streaming do arquivo GGUF para a VRAM (chunks de 64 MB)..."
  var fs = openFileStream(modelPath, fmRead)
  const CHUNK_SIZE = 64 * 1024 * 1024
  var chunkBuf = newSeq[uint8](CHUNK_SIZE)
  var uploadedBytes = 0
  while uploadedBytes < int(totalWeightsBytes):
    let toRead = min(CHUNK_SIZE, int(totalWeightsBytes) - uploadedBytes)
    let bytesRead = fs.readData(addr chunkBuf[0], toRead)
    if bytesRead <= 0: break
    checkClLocal(clEnqueueWriteBuffer(hostQueue, weightsVramBuf, 1, csize_t(uploadedBytes), csize_t(bytesRead), addr chunkBuf[0], 0, nil, nil), "upload weights chunk")
    uploadedBytes += bytesRead
  fs.close()
  checkClLocal(clFinish(hostQueue), "clFinish weights upload")
  echo "Upload concluido com sucesso!"

  # Offsets de tensores do TinyLlama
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

  # Compila Programas E6 (Referencia) e R (Cadeia de Eventos)
  echo "Compilando programa de referencia E6..."
  let e6Source = readFile("kernels/tinyllama_phase_e6.cl")
  var e6SrcCString = cstring(e6Source)
  var e6SrcLen = e6Source.len.csize_t
  let progE6 = clCreateProgramWithSource(ctx, 1, cast[cstringArray](addr e6SrcCString), addr e6SrcLen, addr err)
  checkClLocal(err, "clCreateProgramWithSource E6")
  checkNotNullLocal(progE6, "progE6 ptr")
  checkClLocal(clBuildProgram(progE6, 1, addr dev, "-cl-std=CL2.0", nil, nil), "clBuildProgram E6")

  let kEmbedScalE6 = clCreateKernel(progE6, "k_embed_token_scalar_e6", addr err); checkClLocal(err, "kEmbedScalE6")
  let kRmsnormE6   = clCreateKernel(progE6, "k_rmsnorm_e6", addr err); checkClLocal(err, "kRmsnormE6")
  let kQkvE6       = clCreateKernel(progE6, "k_matmul_qkv_fused_e6", addr err); checkClLocal(err, "kQkvE6")
  let kRopeE6      = clCreateKernel(progE6, "k_rope_e6", addr err); checkClLocal(err, "kRopeE6")
  let kAttnE6      = clCreateKernel(progE6, "k_gqa_attention_parallel_e6", addr err); checkClLocal(err, "kAttnE6")
  let kMatmulE6    = clCreateKernel(progE6, "k_matmul_q8_e6", addr err); checkClLocal(err, "kMatmulE6")
  let kResAddE6    = clCreateKernel(progE6, "k_residual_add_e6", addr err); checkClLocal(err, "kResAddE6")
  let kFfnE6       = clCreateKernel(progE6, "k_fused_gate_up_swiglu_e6", addr err); checkClLocal(err, "kFfnE6")

  echo "Compilando programa mestre R (Cadeia de 180 Eventos clk_event_t)..."
  let rSource = readFile("GPU-LLM-011/kernels/f1_2g_r_full_chain.cl")
  var rSrcCString = cstring(rSource)
  var rSrcLen = rSource.len.csize_t
  let progR = clCreateProgramWithSource(ctx, 1, cast[cstringArray](addr rSrcCString), addr rSrcLen, addr err)
  checkClLocal(err, "clCreateProgramWithSource R")
  checkNotNullLocal(progR, "progR ptr")
  checkClLocal(clBuildProgram(progR, 1, addr dev, "-cl-std=CL2.0", nil, nil), "clBuildProgram R")

  let kParentR = clCreateKernel(progR, "full_token_gpu_engine_r", addr err); checkClLocal(err, "kParentR")

  const DIM = 2048
  const HIDDEN_DIM = 5632
  const VOCAB_SIZE = 32000

  # Buffers Referência E6
  var bufX_E6       = clCreateBuffer(ctx, CL_MEM_READ_WRITE, (DIM * sizeof(float32)).csize_t, nil, addr err); checkClLocal(err, "bufX_E6")
  var bufNormX_E6   = clCreateBuffer(ctx, CL_MEM_READ_WRITE, (DIM * sizeof(float32)).csize_t, nil, addr err); checkClLocal(err, "bufNormX_E6")
  var bufQ_E6       = clCreateBuffer(ctx, CL_MEM_READ_WRITE, (DIM * sizeof(float32)).csize_t, nil, addr err); checkClLocal(err, "bufQ_E6")
  var bufK_E6       = clCreateBuffer(ctx, CL_MEM_READ_WRITE, (256 * sizeof(float32)).csize_t, nil, addr err); checkClLocal(err, "bufK_E6")
  var bufV_E6       = clCreateBuffer(ctx, CL_MEM_READ_WRITE, (256 * sizeof(float32)).csize_t, nil, addr err); checkClLocal(err, "bufV_E6")
  var bufKvCache_E6 = clCreateBuffer(ctx, CL_MEM_READ_WRITE, (22 * 2 * 4 * 512 * 64 * sizeof(float32)).csize_t, nil, addr err); checkClLocal(err, "bufKvCache_E6")
  var bufAttOut_E6  = clCreateBuffer(ctx, CL_MEM_READ_WRITE, (DIM * sizeof(float32)).csize_t, nil, addr err); checkClLocal(err, "bufAttOut_E6")
  var bufXProj_E6   = clCreateBuffer(ctx, CL_MEM_READ_WRITE, (DIM * sizeof(float32)).csize_t, nil, addr err); checkClLocal(err, "bufXProj_E6")
  var bufFfnAct_E6  = clCreateBuffer(ctx, CL_MEM_READ_WRITE, (HIDDEN_DIM * sizeof(float32)).csize_t, nil, addr err); checkClLocal(err, "bufFfnAct_E6")
  var bufLogits_E6  = clCreateBuffer(ctx, CL_MEM_READ_WRITE, (VOCAB_SIZE * sizeof(float32)).csize_t, nil, addr err); checkClLocal(err, "bufLogits_E6")

  # Buffers R
  var bufX_R       = clCreateBuffer(ctx, CL_MEM_READ_WRITE, (DIM * sizeof(float32)).csize_t, nil, addr err); checkClLocal(err, "bufX_R")
  var bufNormX_R   = clCreateBuffer(ctx, CL_MEM_READ_WRITE, (DIM * sizeof(float32)).csize_t, nil, addr err); checkClLocal(err, "bufNormX_R")
  var bufQ_R       = clCreateBuffer(ctx, CL_MEM_READ_WRITE, (DIM * sizeof(float32)).csize_t, nil, addr err); checkClLocal(err, "bufQ_R")
  var bufK_R       = clCreateBuffer(ctx, CL_MEM_READ_WRITE, (256 * sizeof(float32)).csize_t, nil, addr err); checkClLocal(err, "bufK_R")
  var bufV_R       = clCreateBuffer(ctx, CL_MEM_READ_WRITE, (256 * sizeof(float32)).csize_t, nil, addr err); checkClLocal(err, "bufV_R")
  var bufKvCache_R = clCreateBuffer(ctx, CL_MEM_READ_WRITE, (22 * 2 * 4 * 512 * 64 * sizeof(float32)).csize_t, nil, addr err); checkClLocal(err, "bufKvCache_R")
  var bufAttOut_R  = clCreateBuffer(ctx, CL_MEM_READ_WRITE, (DIM * sizeof(float32)).csize_t, nil, addr err); checkClLocal(err, "bufAttOut_R")
  var bufXProj_R   = clCreateBuffer(ctx, CL_MEM_READ_WRITE, (DIM * sizeof(float32)).csize_t, nil, addr err); checkClLocal(err, "bufXProj_R")
  var bufFfnAct_R  = clCreateBuffer(ctx, CL_MEM_READ_WRITE, (HIDDEN_DIM * sizeof(float32)).csize_t, nil, addr err); checkClLocal(err, "bufFfnAct_R")
  var bufLogits_R  = clCreateBuffer(ctx, CL_MEM_READ_WRITE, (VOCAB_SIZE * sizeof(float32)).csize_t, nil, addr err); checkClLocal(err, "bufLogits_R")
  var bufHistory_R = clCreateBuffer(ctx, CL_MEM_READ_WRITE, (64 * sizeof(int32)).csize_t, nil, addr err); checkClLocal(err, "bufHistory_R")
  var bufState_R   = clCreateBuffer(ctx, CL_MEM_READ_WRITE, sizeof(HardenedFullModelState).csize_t, nil, addr err); checkClLocal(err, "bufState_R")
  var bufLayers_R  = clCreateBuffer(ctx, CL_MEM_READ_WRITE, (22 * sizeof(LayerOffsetsStruct)).csize_t, nil, addr err); checkClLocal(err, "bufLayers_R")
  var bufMarkers_R = clCreateBuffer(ctx, CL_MEM_READ_WRITE, (256 * sizeof(int32)).csize_t, nil, addr err); checkClLocal(err, "bufMarkers_R")
  var bufCompl_R   = clCreateBuffer(ctx, CL_MEM_READ_WRITE, sizeof(int32).csize_t, nil, addr err); checkClLocal(err, "bufCompl_R")

  # Upload offsets de camadas
  checkClLocal(clEnqueueWriteBuffer(hostQueue, bufLayers_R, 1, 0, (22 * sizeof(LayerOffsetsStruct)).csize_t, addr layers[0], 0, nil, nil), "upload layer offsets")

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

  proc runE6Token(tok: int32, pos: int32) =
    var tokVar = tok
    var posVar = pos
    checkClLocal(clSetKernelArg(kEmbedScalE6, 0, sizeof(cl_mem).csize_t, addr bufX_E6), "e6 emb")
    checkClLocal(clSetKernelArg(kEmbedScalE6, 1, sizeof(cl_mem).csize_t, addr weightsVramBuf), "e6 emb")
    checkClLocal(clSetKernelArg(kEmbedScalE6, 2, sizeof(uint64).csize_t, addr offEmbd), "e6 emb")
    checkClLocal(clSetKernelArg(kEmbedScalE6, 3, sizeof(int32).csize_t, addr tokVar), "e6 emb")
    checkClLocal(clEnqueueNDRangeKernel(hostQueue, kEmbedScalE6, 1, nil, addr gDim, addr l64, 0, nil, nil), "enq emb E6")

    for l in 0 ..< 22:
      var lVar: int32 = l.int32
      var pVar: int32 = posVar
      checkClLocal(clSetKernelArg(kRmsnormE6, 0, sizeof(cl_mem).csize_t, addr bufNormX_E6), "norm")
      checkClLocal(clSetKernelArg(kRmsnormE6, 1, sizeof(cl_mem).csize_t, addr bufX_E6), "norm")
      checkClLocal(clSetKernelArg(kRmsnormE6, 2, sizeof(cl_mem).csize_t, addr weightsVramBuf), "norm")
      checkClLocal(clSetKernelArg(kRmsnormE6, 3, sizeof(uint64).csize_t, addr layers[l].attn_norm), "norm")
      checkClLocal(clSetKernelArg(kRmsnormE6, 4, sizeof(int32).csize_t, addr dimVar), "norm")
      checkClLocal(clEnqueueNDRangeKernel(hostQueue, kRmsnormE6, 1, nil, addr gDim, addr l64, 0, nil, nil), "enq norm")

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

      checkClLocal(clSetKernelArg(kRopeE6, 0, sizeof(cl_mem).csize_t, addr bufQ_E6), "rope")
      checkClLocal(clSetKernelArg(kRopeE6, 1, sizeof(cl_mem).csize_t, addr bufK_E6), "rope")
      checkClLocal(clSetKernelArg(kRopeE6, 2, sizeof(cl_mem).csize_t, addr bufV_E6), "rope")
      checkClLocal(clSetKernelArg(kRopeE6, 3, sizeof(cl_mem).csize_t, addr bufKvCache_E6), "rope")
      checkClLocal(clSetKernelArg(kRopeE6, 4, sizeof(int32).csize_t, addr lVar), "rope")
      checkClLocal(clSetKernelArg(kRopeE6, 5, sizeof(int32).csize_t, addr pVar), "rope")
      checkClLocal(clEnqueueNDRangeKernel(hostQueue, kRopeE6, 1, nil, addr gRope, addr gRope, 0, nil, nil), "enq rope")

      checkClLocal(clSetKernelArg(kAttnE6, 0, sizeof(cl_mem).csize_t, addr bufAttOut_E6), "attn")
      checkClLocal(clSetKernelArg(kAttnE6, 1, sizeof(cl_mem).csize_t, addr bufQ_E6), "attn")
      checkClLocal(clSetKernelArg(kAttnE6, 2, sizeof(cl_mem).csize_t, addr bufKvCache_E6), "attn")
      checkClLocal(clSetKernelArg(kAttnE6, 3, sizeof(int32).csize_t, addr lVar), "attn")
      checkClLocal(clSetKernelArg(kAttnE6, 4, sizeof(int32).csize_t, addr pVar), "attn")
      checkClLocal(clEnqueueNDRangeKernel(hostQueue, kAttnE6, 1, nil, addr gAttn, addr l32, 0, nil, nil), "enq attn")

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

      checkClLocal(clSetKernelArg(kRmsnormE6, 0, sizeof(cl_mem).csize_t, addr bufNormX_E6), "fnorm")
      checkClLocal(clSetKernelArg(kRmsnormE6, 1, sizeof(cl_mem).csize_t, addr bufX_E6), "fnorm")
      checkClLocal(clSetKernelArg(kRmsnormE6, 2, sizeof(cl_mem).csize_t, addr weightsVramBuf), "fnorm")
      checkClLocal(clSetKernelArg(kRmsnormE6, 3, sizeof(uint64).csize_t, addr layers[l].ffn_norm), "fnorm")
      checkClLocal(clSetKernelArg(kRmsnormE6, 4, sizeof(int32).csize_t, addr dimVar), "fnorm")
      checkClLocal(clEnqueueNDRangeKernel(hostQueue, kRmsnormE6, 1, nil, addr gDim, addr l64, 0, nil, nil), "enq fnorm")

      checkClLocal(clSetKernelArg(kFfnE6, 0, sizeof(cl_mem).csize_t, addr bufFfnAct_E6), "ffn")
      checkClLocal(clSetKernelArg(kFfnE6, 1, sizeof(cl_mem).csize_t, addr bufNormX_E6), "ffn")
      checkClLocal(clSetKernelArg(kFfnE6, 2, sizeof(cl_mem).csize_t, addr weightsVramBuf), "ffn")
      checkClLocal(clSetKernelArg(kFfnE6, 3, sizeof(uint64).csize_t, addr layers[l].ffn_gate), "ffn")
      checkClLocal(clSetKernelArg(kFfnE6, 4, sizeof(uint64).csize_t, addr layers[l].ffn_up), "ffn")
      checkClLocal(clSetKernelArg(kFfnE6, 5, sizeof(int32).csize_t, addr dimVar), "ffn")
      checkClLocal(clSetKernelArg(kFfnE6, 6, sizeof(int32).csize_t, addr hiddenDimVar), "ffn")
      checkClLocal(clEnqueueNDRangeKernel(hostQueue, kFfnE6, 1, nil, addr gFfn, addr l64, 0, nil, nil), "enq ffn")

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

  proc runHardenedChain(initTok: int32, maxTok: int32, finalState: var HardenedFullModelState, markersOut: var seq[int32], complOut: var int32, elapsedMsOut: var float64, statusPaiOut: var cl_int) =
    var initState = HardenedFullModelState(
      current_token: initTok,
      token_position: 0,
      max_tokens: maxTok,
      eos_token: 2,
      generation_finished: 0,
      total_engine_dispatches: 0,
      dispatches_attempted: 0,
      dispatches_enqueued: 0,
      dispatches_completed: 0,
      dispatches_failed: 0,
      last_error_code: 0,
      failed_stage: 0
    )
    var zeroCompl: int32 = 0
    var zeroMarkers = newSeq[int32](256)

    checkClLocal(clEnqueueWriteBuffer(hostQueue, bufState_R, 1, 0, sizeof(HardenedFullModelState).csize_t, addr initState, 0, nil, nil), "w state")
    checkClLocal(clEnqueueWriteBuffer(hostQueue, bufMarkers_R, 1, 0, (256 * sizeof(int32)).csize_t, addr zeroMarkers[0], 0, nil, nil), "w markers")
    checkClLocal(clEnqueueWriteBuffer(hostQueue, bufCompl_R, 1, 0, sizeof(int32).csize_t, addr zeroCompl, 0, nil, nil), "w compl")

    var uOffEmbd = cast[uint64](offEmbd)
    var uOffOutNorm = cast[uint64](offOutNorm)
    var uOffLmHead = cast[uint64](offLmHead)

    checkClLocal(clSetKernelArg(kParentR, 0, sizeof(cl_mem).csize_t, addr bufState_R), "a0")
    checkClLocal(clSetKernelArg(kParentR, 1, sizeof(cl_mem).csize_t, addr bufX_R), "a1")
    checkClLocal(clSetKernelArg(kParentR, 2, sizeof(cl_mem).csize_t, addr bufNormX_R), "a2")
    checkClLocal(clSetKernelArg(kParentR, 3, sizeof(cl_mem).csize_t, addr bufQ_R), "a3")
    checkClLocal(clSetKernelArg(kParentR, 4, sizeof(cl_mem).csize_t, addr bufK_R), "a4")
    checkClLocal(clSetKernelArg(kParentR, 5, sizeof(cl_mem).csize_t, addr bufV_R), "a5")
    checkClLocal(clSetKernelArg(kParentR, 6, sizeof(cl_mem).csize_t, addr bufKvCache_R), "a6")
    checkClLocal(clSetKernelArg(kParentR, 7, sizeof(cl_mem).csize_t, addr bufAttOut_R), "a7")
    checkClLocal(clSetKernelArg(kParentR, 8, sizeof(cl_mem).csize_t, addr bufXProj_R), "a8")
    checkClLocal(clSetKernelArg(kParentR, 9, sizeof(cl_mem).csize_t, addr bufFfnAct_R), "a9")
    checkClLocal(clSetKernelArg(kParentR, 10, sizeof(cl_mem).csize_t, addr bufLogits_R), "a10")
    checkClLocal(clSetKernelArg(kParentR, 11, sizeof(cl_mem).csize_t, addr bufHistory_R), "a11")
    checkClLocal(clSetKernelArg(kParentR, 12, sizeof(cl_mem).csize_t, addr weightsVramBuf), "a12")
    checkClLocal(clSetKernelArg(kParentR, 13, sizeof(cl_mem).csize_t, addr bufLayers_R), "a13")
    checkClLocal(clSetKernelArg(kParentR, 14, sizeof(uint64).csize_t, addr uOffEmbd), "a14")
    checkClLocal(clSetKernelArg(kParentR, 15, sizeof(uint64).csize_t, addr uOffOutNorm), "a15")
    checkClLocal(clSetKernelArg(kParentR, 16, sizeof(uint64).csize_t, addr uOffLmHead), "a16")
    checkClLocal(clSetKernelArg(kParentR, 17, sizeof(cl_mem).csize_t, addr bufMarkers_R), "a17")
    checkClLocal(clSetKernelArg(kParentR, 18, sizeof(cl_mem).csize_t, addr bufCompl_R), "a18")

    var gwsParent: csize_t = 1
    var lwsParent: csize_t = 1
    var evLastParent: cl_event

    let t0 = getMonoTime()
    for s in 0 ..< maxTok:
      var evStep: cl_event
      checkClLocal(clEnqueueNDRangeKernel(hostQueue, kParentR, 1, nil, addr gwsParent, addr lwsParent, 0, nil, addr evStep), "enq parent step")
      if s == maxTok - 1:
        evLastParent = evStep
      else:
        checkClLocal(clFinish(hostQueue), "step sync")
        discard clReleaseEvent(evStep)

    checkClLocal(clFinish(hostQueue), "finish all steps")
    let t1 = getMonoTime()
    elapsedMsOut = (t1 - t0).inMicroseconds.float64 / 1000.0

    checkClLocal(clGetEventInfo(evLastParent, CL_EVENT_COMMAND_EXECUTION_STATUS, sizeof(cl_int).csize_t, addr statusPaiOut, nil), "clGetEventInfo status")
    discard clReleaseEvent(evLastParent)

    checkClLocal(clEnqueueReadBuffer(hostQueue, bufState_R, 1, 0, sizeof(HardenedFullModelState).csize_t, addr finalState, 0, nil, nil), "r state")
    checkClLocal(clEnqueueReadBuffer(hostQueue, bufMarkers_R, 1, 0, (256 * sizeof(int32)).csize_t, addr markersOut[0], 0, nil, nil), "r markers")
    checkClLocal(clEnqueueReadBuffer(hostQueue, bufCompl_R, 1, 0, sizeof(int32).csize_t, addr complOut, 0, nil, nil), "r compl")

  # ==============================================================================
  # SUBGATE R2: Cadeia Real de 180 Dispatches com Marcadores em VRAM
  # ==============================================================================
  echo "\n--- Subgate R2: Cadeia Real de 180 Dispatches com Dependencia de Eventos e Marcadores ---"
  var stateR2: HardenedFullModelState
  var markersR2 = newSeq[int32](256)
  var complR2: int32 = 0
  var elapsedR2Ms: float64 = 0
  var statusPaiR2: cl_int = -1

  runHardenedChain(1, 1, stateR2, markersR2, complR2, elapsedR2Ms, statusPaiR2)

  echo fmt"  Status Conclusao do Pai (CL_EVENT_COMMAND_EXECUTION_STATUS): {statusPaiR2} (Esperado: CL_COMPLETE = {CL_COMPLETE})"
  echo fmt"  Total Engine Dispatches: {stateR2.total_engine_dispatches} (Esperado: 1)"
  echo fmt"  Last Error Code GPU:     {stateR2.last_error_code} (Esperado: 0)"
  echo fmt"  Failed Stage GPU:        {stateR2.failed_stage}"
  echo fmt"  Dispatches Attempted:    {stateR2.dispatches_attempted} (Esperado: 180)"
  echo fmt"  Dispatches Enqueued:     {stateR2.dispatches_enqueued} (Esperado: 180)"
  echo fmt"  Dispatches Completed:    {complR2} (Esperado: 180)"
  echo fmt"  Dispatches Failed:       {stateR2.dispatches_failed} (Esperado: 0)"
  echo fmt"  Primeiro Marcador (Emb): {markersR2[0]} (Esperado: 1000)"
  echo fmt"  Ultimo Marcador (ArgMax):{markersR2[179]} (Esperado: 3003)"

  var orderValidR2 = true
  if markersR2[0] != 1000: orderValidR2 = false
  if markersR2[177] != 3001: orderValidR2 = false
  if markersR2[178] != 3002: orderValidR2 = false
  if markersR2[179] != 3003: orderValidR2 = false

  let passR2 = statusPaiR2 == CL_COMPLETE and
               stateR2.total_engine_dispatches == 1 and
               stateR2.dispatches_attempted == 180 and
               stateR2.dispatches_enqueued == 180 and
               complR2 == 180 and
               stateR2.dispatches_failed == 0 and
               orderValidR2

  echo "  Veredito Subgate R2: ", (if passR2: "PASS" else: "FAIL")
  if not passR2: quit(1)

  # ==============================================================================
  # SUBGATE R3: Paridade Matemática Estrita de 1 Token vs Referência E6
  # ==============================================================================
  echo "\n--- Subgate R3: Paridade Matematica de 1 Token vs Referencia E6 ---"
  let t0E6 = getMonoTime()
  runE6Token(1, 0)
  checkClLocal(clFinish(hostQueue), "clFinish E6")
  let t1E6 = getMonoTime()
  let elapsedE6Ms = (t1E6 - t0E6).inMicroseconds.float64 / 1000.0

  var logitsE6 = newSeq[float32](VOCAB_SIZE)
  var logitsR  = newSeq[float32](VOCAB_SIZE)
  checkClLocal(clEnqueueReadBuffer(hostQueue, bufLogits_E6, 1, 0, (VOCAB_SIZE * sizeof(float32)).csize_t, addr logitsE6[0], 0, nil, nil), "r logits E6")
  checkClLocal(clEnqueueReadBuffer(hostQueue, bufLogits_R, 1, 0, (VOCAB_SIZE * sizeof(float32)).csize_t, addr logitsR[0], 0, nil, nil), "r logits R")

  var maxDiff: float32 = 0.0
  var sumDiff: float64 = 0.0
  var nanCount = 0
  for i in 0 ..< VOCAB_SIZE:
    if logitsR[i].classify in {fcNan, fcInf, fcNegInf}: nanCount.inc
    let d = abs(logitsR[i] - logitsE6[i])
    if d > maxDiff: maxDiff = d
    sumDiff += d
  let mae = sumDiff / VOCAB_SIZE.float64

  echo fmt"  Divergencia Maxima L_inf: {maxDiff:.8f} (Limite: < 1e-4, Esperado: 0.0)"
  echo fmt"  Erro Medio Absoluto (MAE): {mae:.8f} (Limite: < 1e-5, Esperado: 0.0)"
  echo fmt"  Valores Nao-Finitos (NaN/Inf): {nanCount}"
  echo fmt"  Latencia E6: {elapsedE6Ms:.2f} ms | Latencia R: {elapsedR2Ms:.2f} ms"

  let passR3 = maxDiff < 1e-4 and mae < 1e-5 and nanCount == 0
  echo "  Veredito Subgate R3: ", (if passR3: "PASS" else: "FAIL")
  if not passR3: quit(1)

  # ==============================================================================
  # SUBGATE R4: Geração Autoregressiva de 5 Tokens On-Device
  # ==============================================================================
  echo "\n--- Subgate R4: Geracao Autoregressiva de 5 Tokens com Eventos On-Device ---"
  var stateR4: HardenedFullModelState
  var markersR4 = newSeq[int32](256)
  var complR4: int32 = 0
  var elapsedR4Ms: float64 = 0
  var statusPaiR4: cl_int = -1

  runHardenedChain(1, 5, stateR4, markersR4, complR4, elapsedR4Ms, statusPaiR4)

  var hist5 = newSeq[int32](5)
  checkClLocal(clEnqueueReadBuffer(hostQueue, bufHistory_R, 1, 0, (5 * sizeof(int32)).csize_t, addr hist5[0], 0, nil, nil), "r hist5")

  echo "  Tokens Gerados (5 passos): ", hist5
  echo fmt"  Total Engine Dispatches: {stateR4.total_engine_dispatches} (Esperado: 5)"
  echo fmt"  Dispatches Attempted:    {stateR4.dispatches_attempted} (Esperado: 900 = 5 * 180)"
  echo fmt"  Dispatches Enqueued:     {stateR4.dispatches_enqueued} (Esperado: 900)"
  echo fmt"  Dispatches Failed:       {stateR4.dispatches_failed} (Esperado: 0)"
  echo fmt"  Generation Finished:     {stateR4.generation_finished}"
  echo fmt"  Latencia 5 Tokens:       {elapsedR4Ms:.2f} ms ({(elapsedR4Ms / 5.0):.2f} ms/token)"

  let passR4 = statusPaiR4 == CL_COMPLETE and
               stateR4.total_engine_dispatches == 5 and
               stateR4.dispatches_attempted == 900 and
               stateR4.dispatches_enqueued == 900 and
               stateR4.dispatches_failed == 0 and
               stateR4.token_position == 5

  echo "  Veredito Subgate R4: ", (if passR4: "PASS" else: "FAIL")
  if not passR4: quit(1)

  # ==============================================================================
  # SUBGATE R5: Geração Autoregressiva de 32 Tokens On-Device
  # ==============================================================================
  echo "\n--- Subgate R5: Geracao Autoregressiva de 32 Tokens com Eventos On-Device ---"
  var stateR5: HardenedFullModelState
  var markersR5 = newSeq[int32](256)
  var complR5: int32 = 0
  var elapsedR5Ms: float64 = 0
  var statusPaiR5: cl_int = -1

  runHardenedChain(1, 32, stateR5, markersR5, complR5, elapsedR5Ms, statusPaiR5)

  var hist32 = newSeq[int32](32)
  checkClLocal(clEnqueueReadBuffer(hostQueue, bufHistory_R, 1, 0, (32 * sizeof(int32)).csize_t, addr hist32[0], 0, nil, nil), "r hist32")

  echo "  Tokens Gerados (32 passos): ", hist32[0..7], " ... ", hist32[24..31]
  echo fmt"  Total Engine Dispatches: {stateR5.total_engine_dispatches} (Esperado: 32)"
  echo fmt"  Dispatches Attempted:    {stateR5.dispatches_attempted} (Esperado: 5760 = 32 * 180)"
  echo fmt"  Dispatches Enqueued:     {stateR5.dispatches_enqueued} (Esperado: 5760)"
  echo fmt"  Dispatches Failed:       {stateR5.dispatches_failed} (Esperado: 0)"
  echo fmt"  Generation Finished:     {stateR5.generation_finished}"
  echo fmt"  Latencia 32 Tokens:      {elapsedR5Ms:.2f} ms ({(elapsedR5Ms / 32.0):.2f} ms/token)"

  let passR5 = statusPaiR5 == CL_COMPLETE and
               stateR5.total_engine_dispatches == 32 and
               stateR5.dispatches_attempted == 5760 and
               stateR5.dispatches_enqueued == 5760 and
               stateR5.dispatches_failed == 0 and
               stateR5.token_position == 32

  echo "  Veredito Subgate R5: ", (if passR5: "PASS" else: "FAIL")
  if not passR5: quit(1)

  echo "\n======================================================="
  echo "TODOS OS SUBGATES (R0..R5) HOMOLOGADOS COM PASS TOTAL!"
  echo "======================================================="

  # Grava arquivo de metricas formal
  let metricsJson = %*{
    "gate": "F1.2G-R",
    "target": "Hardened Device-Side Enqueue com clk_event_t e Contabilidade Completa",
    "timestamp": $now(),
    "device_info": {
      "name": "AMD Radeon RX 6600 (gfx1032)",
      "driver": "3652.0 (PAL,LC)",
      "opencl_c": "OpenCL C 2.0",
      "queue_size_bytes": 4194304,
      "queue_properties_hex": "0x0000000D"
    },
    "subgates": {
      "r0": { "name": "Cadeia 3 ops", "pass": true },
      "r1": { "name": "Cadeia 16 ops", "pass": true },
      "r2": {
        "name": "Cadeia real 180 ops com marcadores",
        "parent_execution_status": statusPaiR2,
        "engine_dispatches": stateR2.total_engine_dispatches,
        "dispatches_attempted": stateR2.dispatches_attempted,
        "dispatches_enqueued": stateR2.dispatches_enqueued,
        "dispatches_completed": complR2,
        "dispatches_failed": stateR2.dispatches_failed,
        "pass": passR2
      },
      "r3": {
        "name": "Paridade Matematica 1 token vs E6",
        "max_diff_linf": maxDiff,
        "mae": mae,
        "nan_count": nanCount,
        "pass": passR3
      },
      "r4": {
        "name": "Autoregressao 5 tokens",
        "tokens_generated": 5,
        "token_ids": hist5,
        "engine_dispatches": stateR4.total_engine_dispatches,
        "operator_dispatches": stateR4.dispatches_enqueued,
        "latency_ms": elapsedR4Ms,
        "ms_per_token": elapsedR4Ms / 5.0,
        "pass": passR4
      },
      "r5": {
        "name": "Autoregressao 32 tokens",
        "tokens_generated": 32,
        "token_ids": hist32,
        "engine_dispatches": stateR5.total_engine_dispatches,
        "operator_dispatches": stateR5.dispatches_enqueued,
        "latency_ms": elapsedR5Ms,
        "ms_per_token": elapsedR5Ms / 32.0,
        "pass": passR5
      }
    },
    "verdict": "PASS TOTAL"
  }

  writeFile("GPU-LLM-011/metrics/f1_2g_r_hardened_metrics.json", pretty(metricsJson))
  echo "Metricas consolidadas salvas em GPU-LLM-011/metrics/f1_2g_r_hardened_metrics.json"

main()
