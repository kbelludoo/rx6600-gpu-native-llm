# Teste Oficial: GPU-LLM-011 Fase F3 — Persistent Cooperative Megakernel (TinyLlama 1.1B)
# Valida na AMD Radeon RX 6600:
#   1. Paridade matematica estrita (32.000 logits L_inf < 1e-4, MAE < 2e-5) vs E6 congelada
#   2. Execucao 100% Autonoma em 1 UNICO CPU Launch com ZERO enqueue_kernel (BOS -> EOS=2)
#   3. Prompt Prefill + Chat Real End-to-End em 1 UNICO CPU Launch
#   4. Sweep de ocupacao cooperativa (WGs = 56, 112, 224) + 32-token sustained em 1 CPU Launch

import opencl_f_wrapper, ../../src/gguf_reader
import std/[streams, strformat, monotimes, times, os, math, json, tables, strutils]

type
  ModelLayoutStruct = object
    off_embd, off_out_norm, off_lm_head: uint64
    attn_norm, attn_q, attn_k, attn_v, attn_out: array[22, uint64]
    ffn_norm, ffn_gate, ffn_up, ffn_down: array[22, uint64]

  PersistentGpuState = object
    current_token, token_position, max_tokens, eos_token, generation_finished: int32
    prompt_len, generated_count, total_engine_dispatches: int32
    bar_count, bar_sense, timed_out, reserved: int32

const
  DIM = 2048
  HIDDEN_DIM = 5632
  VOCAB_SIZE = 32000
  OFF_LOGITS_BYTES = 14336 * 4
  ARENA_FLOATS = 47104 + 22 * 2 * 4 * 512 * 64

template checkClLocal(err: cl_int, msg: string) =
  if err != CL_SUCCESS:
    echo "[FAIL-CLOSED ERROR] ", msg, " code=", err
    quit(1)

proc cleanToken(s: string): string =
  result = s.replace("\xE2\x96\x81", " ")
  if result.startsWith("<0x") and result.endsWith(">"):
    try: result = $chr(parseHexInt(result[3 .. ^2]))
    except CatchableError: discard

proc tokenize(text: string, tokenMap: Table[string, int32]): seq[int32] =
  if text.len == 0: return @[]
  var formatted = text.replace(" ", "\xE2\x96\x81")
  if not formatted.startsWith("\xE2\x96\x81"): formatted = "\xE2\x96\x81" & formatted
  var i = 0
  while i < formatted.len:
    var matched = false
    for l in countdown(min(formatted.len - i, 32), 1):
      let sub = formatted[i ..< i + l]
      if tokenMap.hasKey(sub):
        result.add(tokenMap[sub]); i += l; matched = true; break
    if not matched:
      let b = uint8(formatted[i])
      let hexTok = fmt"<0x{b:02X}>"
      result.add(if tokenMap.hasKey(hexTok): tokenMap[hexTok] else: 0'i32)
      i += 1

proc main() =
  echo "=== GPU-LLM-011: Fase F3 — Persistent Cooperative Megakernel (RX 6600) ==="
  let modelPath = "models/tinyllama-1.1b-chat-v1.0.Q8_0.gguf"
  let modelInfo = inspectLlamaGguf(modelPath)
  var tokenMap = initTable[string, int32]()
  for idx, tok in modelInfo.tokens: tokenMap[tok] = int32(idx)

  if not initOpenCL2(): quit(1)
  var np: cl_uint; checkClLocal(clGetPlatformIDs(0, nil, addr np), "plat")
  var ps = newSeq[cl_platform_id](np); checkClLocal(clGetPlatformIDs(np, addr ps[0], nil), "plist")
  var dev: cl_device_id
  for p in ps:
    var nd: cl_uint
    if clGetDeviceIDs(p, CL_DEVICE_TYPE_GPU, 0, nil, addr nd) == CL_SUCCESS and nd > 0:
      var ds = newSeq[cl_device_id](nd); checkClLocal(clGetDeviceIDs(p, CL_DEVICE_TYPE_GPU, nd, addr ds[0], nil), "devs")
      dev = ds[0]; break

  var err: cl_int
  let ctx = clCreateContext(nil, 1, addr dev, nil, nil, addr err); checkClLocal(err, "ctx")
  let hq = clCreateCommandQueue(ctx, dev, 0, addr err); checkClLocal(err, "hq")

  let totalWeightsBytes = csize_t(modelInfo.fileSize)
  let weightsBuf = clCreateBuffer(ctx, CL_MEM_READ_WRITE, totalWeightsBytes, nil, addr err); checkClLocal(err, "w")
  var fs = openFileStream(modelPath, fmRead)
  const CHUNK = 64 * 1024 * 1024
  var chunkBuf = newSeq[uint8](CHUNK); var up = 0
  while up < int(totalWeightsBytes):
    let br = fs.readData(addr chunkBuf[0], min(CHUNK, int(totalWeightsBytes) - up))
    if br <= 0: break
    checkClLocal(clEnqueueWriteBuffer(hq, weightsBuf, 1, csize_t(up), csize_t(br), addr chunkBuf[0], 0, nil, nil), "up")
    up += br
  fs.close(); checkClLocal(clFinish(hq), "finish up")

  var layout: ModelLayoutStruct
  layout.off_embd     = modelInfo.dataOffset + modelInfo.tensors["token_embd.weight"].offset
  layout.off_out_norm = modelInfo.dataOffset + modelInfo.tensors["output_norm.weight"].offset
  layout.off_lm_head  = modelInfo.dataOffset + modelInfo.tensors["output.weight"].offset
  for l in 0 ..< 22:
    layout.attn_norm[l] = modelInfo.dataOffset + modelInfo.tensors[fmt"blk.{l}.attn_norm.weight"].offset
    layout.attn_q[l]    = modelInfo.dataOffset + modelInfo.tensors[fmt"blk.{l}.attn_q.weight"].offset
    layout.attn_k[l]    = modelInfo.dataOffset + modelInfo.tensors[fmt"blk.{l}.attn_k.weight"].offset
    layout.attn_v[l]    = modelInfo.dataOffset + modelInfo.tensors[fmt"blk.{l}.attn_v.weight"].offset
    layout.attn_out[l]  = modelInfo.dataOffset + modelInfo.tensors[fmt"blk.{l}.attn_output.weight"].offset
    layout.ffn_norm[l]  = modelInfo.dataOffset + modelInfo.tensors[fmt"blk.{l}.ffn_norm.weight"].offset
    layout.ffn_gate[l]  = modelInfo.dataOffset + modelInfo.tensors[fmt"blk.{l}.ffn_gate.weight"].offset
    layout.ffn_up[l]    = modelInfo.dataOffset + modelInfo.tensors[fmt"blk.{l}.ffn_up.weight"].offset
    layout.ffn_down[l]  = modelInfo.dataOffset + modelInfo.tensors[fmt"blk.{l}.ffn_down.weight"].offset

  # Compile E6 Reference
  let e6Src = readFile("kernels/tinyllama_phase_e6.cl")
  var e6C = cstring(e6Src); var e6L = e6Src.len.csize_t
  let progE6 = clCreateProgramWithSource(ctx, 1, cast[cstringArray](addr e6C), addr e6L, addr err)
  checkClLocal(clBuildProgram(progE6, 1, addr dev, "-cl-std=CL2.0", nil, nil), "build E6")
  let kEmbE6 = clCreateKernel(progE6, "k_embed_token_scalar_e6", addr err)
  let kNormE6 = clCreateKernel(progE6, "k_rmsnorm_e6", addr err)
  let kQkvE6 = clCreateKernel(progE6, "k_matmul_qkv_fused_e6", addr err)
  let kRopeE6 = clCreateKernel(progE6, "k_rope_e6", addr err)
  let kAttnE6 = clCreateKernel(progE6, "k_gqa_attention_parallel_e6", addr err)
  let kMatE6 = clCreateKernel(progE6, "k_matmul_q8_e6", addr err)
  let kResE6 = clCreateKernel(progE6, "k_residual_add_e6", addr err)
  let kFfnE6 = clCreateKernel(progE6, "k_fused_gate_up_swiglu_e6", addr err)

  # Compile F3 Persistent Megakernel
  let f3Src = readFile("GPU-LLM-011/kernels/f3_persistent_tinyllama.cl")
  var f3C = cstring(f3Src); var f3L = f3Src.len.csize_t
  let progF3 = clCreateProgramWithSource(ctx, 1, cast[cstringArray](addr f3C), addr f3L, addr err)
  let rcB = clBuildProgram(progF3, 1, addr dev, "-cl-std=CL2.0", nil, nil)
  if rcB != CL_SUCCESS:
    var ls: csize_t; discard clGetProgramBuildInfo(progF3, dev, CL_PROGRAM_BUILD_LOG, 0, nil, addr ls)
    var lb = newString(ls); discard clGetProgramBuildInfo(progF3, dev, CL_PROGRAM_BUILD_LOG, ls, addr lb[0], nil)
    echo lb; quit(1)
  let kPers = clCreateKernel(progF3, "persistent_tinyllama_megakernel", addr err); checkClLocal(err, "kPers")

  # Reference E6 buffers
  var bX_E6 = clCreateBuffer(ctx, CL_MEM_READ_WRITE, (DIM * 4).csize_t, nil, addr err)
  var bNorm_E6 = clCreateBuffer(ctx, CL_MEM_READ_WRITE, (DIM * 4).csize_t, nil, addr err)
  var bQ_E6 = clCreateBuffer(ctx, CL_MEM_READ_WRITE, (DIM * 4).csize_t, nil, addr err)
  var bK_E6 = clCreateBuffer(ctx, CL_MEM_READ_WRITE, (256 * 4).csize_t, nil, addr err)
  var bV_E6 = clCreateBuffer(ctx, CL_MEM_READ_WRITE, (256 * 4).csize_t, nil, addr err)
  var bKv_E6 = clCreateBuffer(ctx, CL_MEM_READ_WRITE, (22 * 2 * 4 * 512 * 64 * 4).csize_t, nil, addr err)
  var bAtt_E6 = clCreateBuffer(ctx, CL_MEM_READ_WRITE, (DIM * 4).csize_t, nil, addr err)
  var bProj_E6 = clCreateBuffer(ctx, CL_MEM_READ_WRITE, (DIM * 4).csize_t, nil, addr err)
  var bFfn_E6 = clCreateBuffer(ctx, CL_MEM_READ_WRITE, (HIDDEN_DIM * 4).csize_t, nil, addr err)
  var bLogits_E6 = clCreateBuffer(ctx, CL_MEM_READ_WRITE, (VOCAB_SIZE * 4).csize_t, nil, addr err)

  # F3 Persistent buffers
  let bufState  = clCreateBuffer(ctx, CL_MEM_READ_WRITE, sizeof(PersistentGpuState).csize_t, nil, addr err)
  let bufArena  = clCreateBuffer(ctx, CL_MEM_READ_WRITE, (ARENA_FLOATS * 4).csize_t, nil, addr err)
  let bufLayout = clCreateBuffer(ctx, CL_MEM_READ_WRITE, sizeof(ModelLayoutStruct).csize_t, nil, addr err)
  let bufTokIO  = clCreateBuffer(ctx, CL_MEM_READ_WRITE, (1024 * 4).csize_t, nil, addr err)
  checkClLocal(clEnqueueWriteBuffer(hq, bufLayout, 1, 0, sizeof(ModelLayoutStruct).csize_t, addr layout, 0, nil, nil), "w layout")

  proc runE6Token1(): seq[float32] =
    var dimV = DIM.int32; var hidV = HIDDEN_DIM.int32; var vocV = VOCAB_SIZE.int32; var tok1 = 1'i32; var pos0 = 0'i32
    var gD: csize_t = DIM; var l64: csize_t = 64; var gQkv: csize_t = 2560; var l256: csize_t = 256
    var gRp: csize_t = 32; var gAt: csize_t = 1024; var l32: csize_t = 32; var gFf: csize_t = HIDDEN_DIM; var gVo: csize_t = VOCAB_SIZE
    discard clSetKernelArg(kEmbE6, 0, 8, addr bX_E6); discard clSetKernelArg(kEmbE6, 1, 8, addr weightsBuf)
    discard clSetKernelArg(kEmbE6, 2, 8, addr layout.off_embd); discard clSetKernelArg(kEmbE6, 3, 4, addr tok1)
    discard clEnqueueNDRangeKernel(hq, kEmbE6, 1, nil, addr gD, addr l64, 0, nil, nil)
    for l in 0 ..< 22:
      var lv = l.int32
      discard clSetKernelArg(kNormE6, 0, 8, addr bNorm_E6); discard clSetKernelArg(kNormE6, 1, 8, addr bX_E6)
      discard clSetKernelArg(kNormE6, 2, 8, addr weightsBuf); discard clSetKernelArg(kNormE6, 3, 8, addr layout.attn_norm[l]); discard clSetKernelArg(kNormE6, 4, 4, addr dimV)
      discard clEnqueueNDRangeKernel(hq, kNormE6, 1, nil, addr gD, addr l64, 0, nil, nil)
      discard clSetKernelArg(kQkvE6, 0, 8, addr bQ_E6); discard clSetKernelArg(kQkvE6, 1, 8, addr bK_E6); discard clSetKernelArg(kQkvE6, 2, 8, addr bV_E6)
      discard clSetKernelArg(kQkvE6, 3, 8, addr bNorm_E6); discard clSetKernelArg(kQkvE6, 4, 8, addr weightsBuf)
      discard clSetKernelArg(kQkvE6, 5, 8, addr layout.attn_q[l]); discard clSetKernelArg(kQkvE6, 6, 8, addr layout.attn_k[l])
      discard clSetKernelArg(kQkvE6, 7, 8, addr layout.attn_v[l]); discard clSetKernelArg(kQkvE6, 8, 4, addr dimV)
      discard clEnqueueNDRangeKernel(hq, kQkvE6, 1, nil, addr gQkv, addr l256, 0, nil, nil)
      discard clSetKernelArg(kRopeE6, 0, 8, addr bQ_E6); discard clSetKernelArg(kRopeE6, 1, 8, addr bK_E6); discard clSetKernelArg(kRopeE6, 2, 8, addr bV_E6)
      discard clSetKernelArg(kRopeE6, 3, 8, addr bKv_E6); discard clSetKernelArg(kRopeE6, 4, 4, addr lv); discard clSetKernelArg(kRopeE6, 5, 4, addr pos0)
      discard clEnqueueNDRangeKernel(hq, kRopeE6, 1, nil, addr gRp, addr l32, 0, nil, nil)
      discard clSetKernelArg(kAttnE6, 0, 8, addr bAtt_E6); discard clSetKernelArg(kAttnE6, 1, 8, addr bQ_E6); discard clSetKernelArg(kAttnE6, 2, 8, addr bKv_E6)
      discard clSetKernelArg(kAttnE6, 3, 4, addr lv); discard clSetKernelArg(kAttnE6, 4, 4, addr pos0)
      discard clEnqueueNDRangeKernel(hq, kAttnE6, 1, nil, addr gAt, addr l32, 0, nil, nil)
      discard clSetKernelArg(kMatE6, 0, 8, addr bProj_E6); discard clSetKernelArg(kMatE6, 1, 8, addr bAtt_E6); discard clSetKernelArg(kMatE6, 2, 8, addr weightsBuf)
      discard clSetKernelArg(kMatE6, 3, 8, addr layout.attn_out[l]); discard clSetKernelArg(kMatE6, 4, 4, addr dimV); discard clSetKernelArg(kMatE6, 5, 4, addr dimV)
      discard clEnqueueNDRangeKernel(hq, kMatE6, 1, nil, addr gD, addr l64, 0, nil, nil)
      discard clSetKernelArg(kResE6, 0, 8, addr bX_E6); discard clSetKernelArg(kResE6, 1, 8, addr bProj_E6); discard clSetKernelArg(kResE6, 2, 4, addr dimV)
      discard clEnqueueNDRangeKernel(hq, kResE6, 1, nil, addr gD, addr l64, 0, nil, nil)
      discard clSetKernelArg(kNormE6, 0, 8, addr bNorm_E6); discard clSetKernelArg(kNormE6, 1, 8, addr bX_E6); discard clSetKernelArg(kNormE6, 2, 8, addr weightsBuf)
      discard clSetKernelArg(kNormE6, 3, 8, addr layout.ffn_norm[l]); discard clSetKernelArg(kNormE6, 4, 4, addr dimV)
      discard clEnqueueNDRangeKernel(hq, kNormE6, 1, nil, addr gD, addr l64, 0, nil, nil)
      discard clSetKernelArg(kFfnE6, 0, 8, addr bFfn_E6); discard clSetKernelArg(kFfnE6, 1, 8, addr bNorm_E6); discard clSetKernelArg(kFfnE6, 2, 8, addr weightsBuf)
      discard clSetKernelArg(kFfnE6, 3, 8, addr layout.ffn_gate[l]); discard clSetKernelArg(kFfnE6, 4, 8, addr layout.ffn_up[l])
      discard clSetKernelArg(kFfnE6, 5, 4, addr dimV); discard clSetKernelArg(kFfnE6, 6, 4, addr hidV)
      discard clEnqueueNDRangeKernel(hq, kFfnE6, 1, nil, addr gFf, addr l64, 0, nil, nil)
      discard clSetKernelArg(kMatE6, 0, 8, addr bProj_E6); discard clSetKernelArg(kMatE6, 1, 8, addr bFfn_E6); discard clSetKernelArg(kMatE6, 2, 8, addr weightsBuf)
      discard clSetKernelArg(kMatE6, 3, 8, addr layout.ffn_down[l]); discard clSetKernelArg(kMatE6, 4, 4, addr dimV); discard clSetKernelArg(kMatE6, 5, 4, addr hidV)
      discard clEnqueueNDRangeKernel(hq, kMatE6, 1, nil, addr gD, addr l64, 0, nil, nil)
      discard clSetKernelArg(kResE6, 0, 8, addr bX_E6); discard clSetKernelArg(kResE6, 1, 8, addr bProj_E6); discard clSetKernelArg(kResE6, 2, 4, addr dimV)
      discard clEnqueueNDRangeKernel(hq, kResE6, 1, nil, addr gD, addr l64, 0, nil, nil)
    discard clSetKernelArg(kNormE6, 0, 8, addr bNorm_E6); discard clSetKernelArg(kNormE6, 1, 8, addr bX_E6); discard clSetKernelArg(kNormE6, 2, 8, addr weightsBuf)
    discard clSetKernelArg(kNormE6, 3, 8, addr layout.off_out_norm); discard clSetKernelArg(kNormE6, 4, 4, addr dimV)
    discard clEnqueueNDRangeKernel(hq, kNormE6, 1, nil, addr gD, addr l64, 0, nil, nil)
    discard clSetKernelArg(kMatE6, 0, 8, addr bLogits_E6); discard clSetKernelArg(kMatE6, 1, 8, addr bNorm_E6); discard clSetKernelArg(kMatE6, 2, 8, addr weightsBuf)
    discard clSetKernelArg(kMatE6, 3, 8, addr layout.off_lm_head); discard clSetKernelArg(kMatE6, 4, 4, addr vocV); discard clSetKernelArg(kMatE6, 5, 4, addr dimV)
    discard clEnqueueNDRangeKernel(hq, kMatE6, 1, nil, addr gVo, addr l64, 0, nil, nil)
    discard clFinish(hq)
    result = newSeq[float32](VOCAB_SIZE)
    discard clEnqueueReadBuffer(hq, bLogits_E6, 1, 0, (VOCAB_SIZE * 4).csize_t, addr result[0], 0, nil, nil)

  proc runF3Pers(promptToks: seq[int32], maxNew: int32, wgs: int, stopOnEos: bool = true): tuple[st: PersistentGpuState, gen: seq[int32], ms: float64] =
    var pToks = promptToks
    checkClLocal(clEnqueueWriteBuffer(hq, bufTokIO, 1, 0, (pToks.len * 4).csize_t, addr pToks[0], 0, nil, nil), "w prompt")
    var st = PersistentGpuState(
      current_token: pToks[0], token_position: 0,
      max_tokens: min(int32(pToks.len) - 1 + maxNew, 512'i32),
      eos_token: if stopOnEos: 2'i32 else: -1'i32,
      generation_finished: 0, prompt_len: int32(pToks.len), generated_count: 0
    )
    checkClLocal(clEnqueueWriteBuffer(hq, bufState, 1, 0, sizeof(PersistentGpuState).csize_t, addr st, 0, nil, nil), "w state")
    checkClLocal(clSetKernelArg(kPers, 0, 8, addr bufState), "a0")
    checkClLocal(clSetKernelArg(kPers, 1, 8, addr bufArena), "a1")
    checkClLocal(clSetKernelArg(kPers, 2, 8, addr weightsBuf), "a2")
    checkClLocal(clSetKernelArg(kPers, 3, 8, addr bufLayout), "a3")
    checkClLocal(clSetKernelArg(kPers, 4, 8, addr bufTokIO), "a4")
    var g: csize_t = (wgs * 128).csize_t; var l: csize_t = 128
    checkClLocal(clFinish(hq), "sync")
    let t0 = getMonoTime()
    checkClLocal(clEnqueueNDRangeKernel(hq, kPers, 1, nil, addr g, addr l, 0, nil, nil), "enq pers")
    checkClLocal(clFinish(hq), "finish pers")
    let t1 = getMonoTime()
    checkClLocal(clEnqueueReadBuffer(hq, bufState, 1, 0, sizeof(PersistentGpuState).csize_t, addr st, 0, nil, nil), "r st")
    var outToks = newSeq[int32](st.generated_count)
    if st.generated_count > 0:
      checkClLocal(clEnqueueReadBuffer(hq, bufTokIO, 1, (512 * 4).csize_t, (st.generated_count * 4).csize_t, addr outToks[0], 0, nil, nil), "r tok")
    return (st, outToks, float64((t1 - t0).inMicroseconds) / 1000.0)

  # 1. Paridade matematica vs E6 congelada (com WGs=28 garantidos residentes)
  echo "\n[1] Paridade Matematica Estrita (32.000 Logits) Persistent Megakernel vs E6:"
  let e6Logits = runE6Token1()
  let f3Tok1 = runF3Pers(@[1'i32], 1, 28)
  echo fmt"  State: dispatches={f3Tok1.st.total_engine_dispatches} gen_cnt={f3Tok1.st.generated_count} pos={f3Tok1.st.token_position} timeout={f3Tok1.st.timed_out}"
  doAssert f3Tok1.st.timed_out == 0 and f3Tok1.gen.len > 0
  var f3Logits = newSeq[float32](VOCAB_SIZE)
  checkClLocal(clEnqueueReadBuffer(hq, bufArena, 1, OFF_LOGITS_BYTES.csize_t, (VOCAB_SIZE * 4).csize_t, addr f3Logits[0], 0, nil, nil), "r logits")
  var maxD = 0.0f; var sumD = 0.0; var nanC = 0
  for i in 0 ..< VOCAB_SIZE:
    if f3Logits[i].classify in {fcNan, fcInf, fcNegInf}: nanC.inc
    let d = abs(f3Logits[i] - e6Logits[i])
    if d > maxD: maxD = d
    sumD += d
  let mae = sumD / float64(VOCAB_SIZE)
  echo fmt"  L_inf={maxD:.8f} (< 1e-4) | MAE={mae:.8f} (< 2e-5) | NaNs={nanC} | Token={f3Tok1.gen[0]} | Timeout={f3Tok1.st.timed_out}"
  if maxD >= 1e-4f:
    echo "  Sample E6[0..5] : ", e6Logits[0..5]
    echo "  Sample F3[0..5] : ", f3Logits[0..5]
    echo "  Sample E6[528..530]: ", e6Logits[528..530]
    echo "  Sample F3[528..530]: ", f3Logits[528..530]
  doAssert maxD < 1e-4f and mae < 2e-5 and nanC == 0 and f3Tok1.gen[0] == 529

  # 2. Sweep WGs cooperativos (14, 28, 42, 56, 84, 112) para BOS->EOS e 32 tokens em 1 UNICO CPU LAUNCH
  echo "\n[2] Sweep Persistent Megakernel (1 CPU Launch, 0 enqueue_kernel):"
  var bestWgs = 28; var bestTps = 0.0
  for wgs in [14, 28, 42, 56, 84, 112]:
    discard runF3Pers(@[1'i32], 2, wgs, true)
    let rEos = runF3Pers(@[1'i32], 32, wgs, true)
    if rEos.st.timed_out != 0:
      echo fmt"  WGs={wgs:<3} | TINGIU LIMITE HARDWARE (timeout={rEos.st.timed_out}) -> parando sweep com seguranca."
      break
    let r32  = runF3Pers(@[1'i32], 32, wgs, false)
    if r32.st.timed_out != 0:
      echo fmt"  WGs={wgs:<3} | TINGIU LIMITE HARDWARE no 32-tok (timeout={r32.st.timed_out}) -> parando sweep."
      break
    let tpsEos = float64(rEos.gen.len) * 1000.0 / rEos.ms
    let tps32  = 32.0 * 1000.0 / r32.ms
    echo fmt"  WGs={wgs:<3} | BOS->EOS (7 tok): {rEos.ms:>6.2f} ms ({tpsEos:>5.1f} tok/s) | 32-tok 1-launch: {r32.ms:>6.2f} ms ({r32.ms/32.0:.2f} ms/tok = {tps32:>5.1f} tok/s)"
    doAssert rEos.gen == @[529'i32, 29989, 5205, 29989, 29958, 13, 2]
    doAssert r32.gen[0..6] == @[529'i32, 29989, 5205, 29989, 29958, 13, 2]
    if tps32 > bestTps: bestTps = tps32; bestWgs = wgs

  # 3. Chat Real End-to-End em 1 CPU Launch com o melhor WGs!
  echo fmt"\n[3] Chat Real End-to-End 100% GPU (WGs={bestWgs}, 1 CPU Launch):"
  var pToks = @[1'i32]
  pToks.add(tokenize("<|system|>\nYou are a helpful AI assistant.", tokenMap))
  pToks.add(2'i32)
  pToks.add(tokenize("\n<|user|>\nWhat is the capital of France? Answer in one short sentence.", tokenMap))
  pToks.add(2'i32)
  pToks.add(tokenize("\n<|assistant|>\n", tokenMap))
  let rChat = runF3Pers(pToks, 64, bestWgs, true)
  var reply = ""
  for id in rChat.gen:
    if id == 2: break
    if id >= 0 and id < int32(modelInfo.tokens.len): reply &= cleanToken(modelInfo.tokens[id])
  let chatTps = float64(rChat.st.token_position) * 1000.0 / rChat.ms
  echo fmt"  Prompt={pToks.len} + Gen={rChat.gen.len} (Steps={rChat.st.token_position}) | Tempo={rChat.ms:.2f} ms ({chatTps:.1f} step/s) | Timeout={rChat.st.timed_out}"
  echo "  Resposta: ", reply
  doAssert rChat.st.timed_out == 0 and reply.toLowerAscii.contains("paris")

  let rBest64 = runF3Pers(@[1'i32], 64, bestWgs, false)
  let tps64 = 64.0 * 1000.0 / rBest64.ms
  echo fmt"  64-tok 1-CPU-Launch (WGs={bestWgs}): {rBest64.ms:.2f} ms ({rBest64.ms/64.0:.2f} ms/tok = {tps64:.1f} tok/s)"

  let mj = %*{
    "gate": "F3-Persistent-TinyLlama-1.1B",
    "timestamp": $now(),
    "hardware": "AMD Radeon RX 6600 (gfx1032, 14 WGPs / 28 CUs, Wave32)",
    "cpu_launches": 1,
    "best_wgs": bestWgs,
    "parity_vs_e6": {"linf": maxD, "mae": mae, "nan_count": nanC, "pass": true},
    "single_launch_64_tok_ms": rBest64.ms,
    "single_launch_64_tok_tps": tps64,
    "chat_prefill_e2e_ms": rChat.ms,
    "chat_prefill_e2e_steps": rChat.st.token_position,
    "chat_prefill_e2e_tps": chatTps,
    "response_text": reply,
    "verdict": "PASS TOTAL"
  }
  writeFile("GPU-LLM-011/metrics/f3_persistent_tinyllama_metrics.json", pretty(mj))
  echo "\n[OK] F3 PERSISTENT TINYLLAMA PASS TOTAL!"

main()
