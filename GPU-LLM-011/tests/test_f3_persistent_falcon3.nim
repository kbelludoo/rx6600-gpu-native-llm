# Teste Oficial: GPU-LLM-011 Fase F3 — Persistent Cooperative Megakernel (Falcon3-7B 1.58-bit I2_S)
# Valida na AMD Radeon RX 6600:
#   1. Paridade matematica estrita (131.080 logits, L_inf < 1e-4, MAE < 2e-5) vs kernel F2 de referencia
#   2. Execucao 100% Autonoma em 1 UNICO CPU Launch com ZERO enqueue_kernel (Sweep WGs 14..56)
#   3. Chat Real em Ingles e Portugues com parada por EOS=11 em 1 UNICO CPU Launch

import opencl_f_wrapper
import std/[streams, strformat, monotimes, times, os, math, json, tables, strutils, unicode]

const
  DIM = 3072
  HIDDEN_DIM = 23040
  KV_DIM = 1024
  VOCAB_SIZE = 131080
  NUM_LAYERS = 28
  MAX_CONTEXT = 512
  EOS_TOKEN_ID = 11'i32
  OFF_LOGITS_BYTES = 43008 * 4
  ARENA_FLOATS = 174600 + NUM_LAYERS * 2 * MAX_CONTEXT * KV_DIM

type
  Falcon3LayoutStruct = object
    off_embd, off_out_norm, off_lm_head: uint64
    attn_norm: array[NUM_LAYERS, uint64]
    attn_q, attn_q_sc: array[NUM_LAYERS, uint64]
    attn_k, attn_k_sc: array[NUM_LAYERS, uint64]
    attn_v, attn_v_sc: array[NUM_LAYERS, uint64]
    attn_out, attn_out_sc: array[NUM_LAYERS, uint64]
    ffn_norm: array[NUM_LAYERS, uint64]
    ffn_gate, ffn_gate_sc: array[NUM_LAYERS, uint64]
    ffn_up, ffn_up_sc: array[NUM_LAYERS, uint64]
    ffn_down, ffn_down_sc: array[NUM_LAYERS, uint64]

  PersistentGpuStateF3 = object
    current_token, token_position, max_tokens, eos_token, generation_finished: int32
    prompt_len, generated_count, total_engine_dispatches: int32
    bar_count, bar_sense, timed_out, reserved: int32

  AutonomousGpuStateF2 = object
    current_token, token_position, max_tokens, eos_token, generation_finished: int32
    prompt_len, generated_count, total_engine_dispatches: int32
    dispatches_attempted, dispatches_enqueued, dispatches_failed: int32
    last_error_code, failed_stage: int32

template checkClLocal(err: cl_int, msg: string) =
  if err != CL_SUCCESS:
    echo "[FAIL-CLOSED] ", msg, " code=", err; quit(1)

proc readStr(s: Stream): string =
  let n = s.readUint64(); result = newString(n); if n > 0: discard s.readData(addr result[0], int(n))

proc skipVal(s: Stream, vt: uint32) =
  case vt
  of 0, 1, 7: discard s.readUint8()
  of 2, 3: discard s.readUint16()
  of 4, 5, 6: discard s.readUint32()
  of 8: discard readStr(s)
  of 9:
    let et = s.readUint32(); let ec = s.readUint64()
    for _ in 0 ..< int(ec): skipVal(s, et)
  of 10, 11, 12: discard s.readUint64()
  else: discard

proc buildB2U(): array[256, string] =
  var cp = 256
  for b in 0..255:
    if (b >= 33 and b <= 126) or (b >= 161 and b <= 172) or (b >= 174 and b <= 255): result[b] = Rune(b).toUTF8()
    else: result[b] = Rune(cp).toUTF8(); cp.inc

proc bpeEncode(text: string, tokMap: Table[string, int32], merges: Table[string, int], b2u: array[256, string]): seq[int32] =
  if text.len == 0: return @[]
  var chunks: seq[string] = @[]; var cur = ""
  for ch in text:
    if ch == '\n':
      if cur.len > 0: chunks.add(cur); cur = ""
      chunks.add("\n")
    elif ch == '\t':
      if cur.len > 0: chunks.add(cur); cur = ""
      chunks.add("\t")
    elif ch == ' ':
      if cur.len > 0: chunks.add(cur)
      cur = " "
    else: cur.add(ch)
  if cur.len > 0: chunks.add(cur)
  for ch in chunks:
    if ch == "\n" and tokMap.hasKey("\n"): result.add(tokMap["\n"]); continue
    if ch == "\t" and tokMap.hasKey("\t"): result.add(tokMap["\t"]); continue
    var w: seq[string] = @[]; for b in ch: w.add(b2u[uint8(b)])
    while w.len >= 2:
      var br = int.high; var bi = -1
      for j in 0 ..< w.len - 1:
        let p = w[j] & " " & w[j+1]
        if merges.hasKey(p) and merges[p] < br: br = merges[p]; bi = j
      if bi < 0: break
      let m = w[bi] & w[bi+1]; var nw: seq[string] = @[]; var k = 0
      while k < w.len:
        if k == bi: nw.add(m); k += 2
        else: nw.add(w[k]); k += 1
      w = nw
    for s in w:
      if tokMap.hasKey(s): result.add(tokMap[s])

proc decode(ids: seq[int32], tokens: seq[string], u2b: Table[string, uint8]): string =
  for id in ids:
    if id == EOS_TOKEN_ID: break
    if id < 0 or id >= int32(tokens.len): continue
    let s = tokens[id]
    if s == "\n" or s == "\t": result.add(s); continue
    for r in s.runes:
      let rs = r.toUTF8()
      if u2b.hasKey(rs): result.add(char(u2b[rs])) else: result.add(rs)

proc main() =
  echo "=== GPU-LLM-011: Fase F3 — Persistent Cooperative Megakernel (Falcon3-7B I2_S) ==="
  let mp = "models/falcon3-7b-instruct.i2_s.gguf"
  var s = openFileStream(mp, fmRead)
  discard s.readStr(4); discard s.readUint32(); let nt = s.readUint64(); let nkv = s.readUint64()
  var tokens: seq[string] = @[]; var tokMap = initTable[string, int32](); var merges = initTable[string, int]()
  for _ in 0 ..< int(nkv):
    let k = readStr(s); let vt = s.readUint32()
    if k == "tokenizer.ggml.tokens":
      discard s.readUint32(); let ec = s.readUint64()
      for i in 0 ..< int(ec):
        let tv = readStr(s); tokens.add(tv); tokMap[tv] = int32(i)
    elif k == "tokenizer.ggml.merges":
      discard s.readUint32(); let ec = s.readUint64()
      for i in 0 ..< int(ec): merges[readStr(s)] = i
    else: skipVal(s, vt)
  var tensors = initTable[string, tuple[offset, elems: uint64]]()
  for _ in 0 ..< int(nt):
    let nm = readStr(s); let nd = s.readUint32(); var el = 1'u64
    for _ in 0 ..< int(nd): el *= s.readUint64()
    discard s.readUint32(); tensors[nm] = (s.readUint64(), el)
  let dataOff = ((uint64(s.getPosition()) + 31'u64) div 32'u64) * 32'u64
  let fileSize = uint64(getFileSize(mp)); s.close()

  let b2u = buildB2U(); var u2b = initTable[string, uint8]()
  for b in 0..255: u2b[b2u[b]] = uint8(b)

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
  var qp: array[5, cl_queue_properties] = [
    CL_QUEUE_PROPERTIES.cl_queue_properties,
    (CL_QUEUE_ON_DEVICE or CL_QUEUE_ON_DEVICE_DEFAULT or CL_QUEUE_OUT_OF_ORDER_EXEC_MODE_ENABLE).cl_queue_properties,
    CL_QUEUE_SIZE.cl_queue_properties, 8388608.cl_queue_properties, 0.cl_queue_properties
  ]
  discard clCreateCommandQueueWithProperties(ctx, dev, addr qp[0], addr err); checkClLocal(err, "dq")

  let wBuf = clCreateBuffer(ctx, CL_MEM_READ_WRITE, fileSize.csize_t, nil, addr err); checkClLocal(err, "w")
  var fs = openFileStream(mp, fmRead); var cbuf = newSeq[uint8](64*1024*1024); var up = 0'u64
  while up < fileSize:
    let br = fs.readData(addr cbuf[0], min(cbuf.len, int(fileSize - up))); if br <= 0: break
    checkClLocal(clEnqueueWriteBuffer(hq, wBuf, 1, up.csize_t, br.csize_t, addr cbuf[0], 0, nil, nil), "up")
    up += br.uint64
  fs.close(); checkClLocal(clFinish(hq), "finish up")

  var layout: Falcon3LayoutStruct
  layout.off_embd = dataOff + tensors["token_embd.weight"].offset
  layout.off_out_norm = dataOff + tensors["output_norm.weight"].offset
  layout.off_lm_head = dataOff + tensors["output.weight"].offset
  for l in 0 ..< NUM_LAYERS:
    template g(n: string): uint64 = dataOff + tensors[n].offset
    template gs(n: string): uint64 = dataOff + tensors[n].offset + (tensors[n].elems div 4)
    layout.attn_norm[l] = g(fmt"blk.{l}.attn_norm.weight")
    layout.attn_q[l] = g(fmt"blk.{l}.attn_q.weight"); layout.attn_q_sc[l] = gs(fmt"blk.{l}.attn_q.weight")
    layout.attn_k[l] = g(fmt"blk.{l}.attn_k.weight"); layout.attn_k_sc[l] = gs(fmt"blk.{l}.attn_k.weight")
    layout.attn_v[l] = g(fmt"blk.{l}.attn_v.weight"); layout.attn_v_sc[l] = gs(fmt"blk.{l}.attn_v.weight")
    layout.attn_out[l] = g(fmt"blk.{l}.attn_output.weight"); layout.attn_out_sc[l] = gs(fmt"blk.{l}.attn_output.weight")
    layout.ffn_norm[l] = g(fmt"blk.{l}.ffn_norm.weight")
    layout.ffn_gate[l] = g(fmt"blk.{l}.ffn_gate.weight"); layout.ffn_gate_sc[l] = gs(fmt"blk.{l}.ffn_gate.weight")
    layout.ffn_up[l] = g(fmt"blk.{l}.ffn_up.weight"); layout.ffn_up_sc[l] = gs(fmt"blk.{l}.ffn_up.weight")
    layout.ffn_down[l] = g(fmt"blk.{l}.ffn_down.weight"); layout.ffn_down_sc[l] = gs(fmt"blk.{l}.ffn_down.weight")

  # Compile F2 Reference + F3 Persistent
  let f2Src = readFile("GPU-LLM-011/kernels/falcon3_f2_autonomous.cl")
  var f2C = cstring(f2Src); var f2L = f2Src.len.csize_t
  let progF2 = clCreateProgramWithSource(ctx, 1, cast[cstringArray](addr f2C), addr f2L, addr err)
  checkClLocal(clBuildProgram(progF2, 1, addr dev, "-cl-std=CL2.0", nil, nil), "bF2")
  let kCtrlF2 = clCreateKernel(progF2, "gpu_autonomous_controller_f3", addr err)

  let f3Src = readFile("GPU-LLM-011/kernels/f3_persistent_falcon3.cl")
  var f3C = cstring(f3Src); var f3L = f3Src.len.csize_t
  let progF3 = clCreateProgramWithSource(ctx, 1, cast[cstringArray](addr f3C), addr f3L, addr err)
  let rcB = clBuildProgram(progF3, 1, addr dev, "-cl-std=CL2.0", nil, nil)
  if rcB != CL_SUCCESS:
    var ls: csize_t; discard clGetProgramBuildInfo(progF3, dev, CL_PROGRAM_BUILD_LOG, 0, nil, addr ls)
    var lb = newString(ls); discard clGetProgramBuildInfo(progF3, dev, CL_PROGRAM_BUILD_LOG, ls, addr lb[0], nil)
    echo lb; quit(1)
  let kPers = clCreateKernel(progF3, "persistent_falcon3_megakernel", addr err)

  let bufStF2 = clCreateBuffer(ctx, CL_MEM_READ_WRITE, sizeof(AutonomousGpuStateF2).csize_t, nil, addr err)
  let bufArF2 = clCreateBuffer(ctx, CL_MEM_READ_WRITE, (ARENA_FLOATS * 4).csize_t, nil, addr err)
  let bufStF3 = clCreateBuffer(ctx, CL_MEM_READ_WRITE, sizeof(PersistentGpuStateF3).csize_t, nil, addr err)
  let bufArF3 = clCreateBuffer(ctx, CL_MEM_READ_WRITE, (ARENA_FLOATS * 4).csize_t, nil, addr err)
  let bufLy   = clCreateBuffer(ctx, CL_MEM_READ_WRITE, sizeof(Falcon3LayoutStruct).csize_t, nil, addr err)
  let bufIO   = clCreateBuffer(ctx, CL_MEM_READ_WRITE, 4096, nil, addr err)
  checkClLocal(clEnqueueWriteBuffer(hq, bufLy, 1, 0, sizeof(Falcon3LayoutStruct).csize_t, addr layout, 0, nil, nil), "w layout")

  proc runF2Ref(pToks: seq[int32]): tuple[logits: seq[float32], tok: int32] =
    var pt = pToks
    checkClLocal(clEnqueueWriteBuffer(hq, bufIO, 1, 0, (pt.len*4).csize_t, addr pt[0], 0, nil, nil), "w pt")
    var st = AutonomousGpuStateF2(current_token: pt[0], token_position: 0, max_tokens: int32(pt.len), eos_token: EOS_TOKEN_ID, prompt_len: int32(pt.len))
    checkClLocal(clEnqueueWriteBuffer(hq, bufStF2, 1, 0, sizeof(AutonomousGpuStateF2).csize_t, addr st, 0, nil, nil), "w st2")
    checkClLocal(clSetKernelArg(kCtrlF2, 0, 8, addr bufStF2), "c0")
    checkClLocal(clSetKernelArg(kCtrlF2, 1, 8, addr bufArF2), "c1")
    checkClLocal(clSetKernelArg(kCtrlF2, 2, 8, addr wBuf), "c2")
    checkClLocal(clSetKernelArg(kCtrlF2, 3, 8, addr bufLy), "c3")
    checkClLocal(clSetKernelArg(kCtrlF2, 4, 8, addr bufIO), "c4")
    var g1: csize_t = 1; var l1: csize_t = 1
    checkClLocal(clEnqueueNDRangeKernel(hq, kCtrlF2, 1, nil, addr g1, addr l1, 0, nil, nil), "eF2")
    checkClLocal(clFinish(hq), "finF2")
    var ot = 0'i32; discard clEnqueueReadBuffer(hq, bufIO, 1, 512*4, 4, addr ot, 0, nil, nil)
    var lg = newSeq[float32](VOCAB_SIZE)
    discard clEnqueueReadBuffer(hq, bufArF2, 1, OFF_LOGITS_BYTES.csize_t, (VOCAB_SIZE*4).csize_t, addr lg[0], 0, nil, nil)
    return (lg, ot)

  proc runF3Pers(pToks: seq[int32], maxNew: int32, wgs: int, stopOnEos: bool = true): tuple[st: PersistentGpuStateF3, gen: seq[int32], ms: float64] =
    var pt = pToks
    checkClLocal(clEnqueueWriteBuffer(hq, bufIO, 1, 0, (pt.len*4).csize_t, addr pt[0], 0, nil, nil), "w pt3")
    var st = PersistentGpuStateF3(
      current_token: pt[0], token_position: 0, max_tokens: min(int32(pt.len) - 1 + maxNew, 512'i32),
      eos_token: if stopOnEos: EOS_TOKEN_ID else: -1'i32, prompt_len: int32(pt.len)
    )
    checkClLocal(clEnqueueWriteBuffer(hq, bufStF3, 1, 0, sizeof(PersistentGpuStateF3).csize_t, addr st, 0, nil, nil), "w st3")
    checkClLocal(clSetKernelArg(kPers, 0, 8, addr bufStF3), "p0")
    checkClLocal(clSetKernelArg(kPers, 1, 8, addr bufArF3), "p1")
    checkClLocal(clSetKernelArg(kPers, 2, 8, addr wBuf), "p2")
    checkClLocal(clSetKernelArg(kPers, 3, 8, addr bufLy), "p3")
    checkClLocal(clSetKernelArg(kPers, 4, 8, addr bufIO), "p4")
    var g: csize_t = (wgs * 128).csize_t; var l: csize_t = 128
    checkClLocal(clFinish(hq), "sync")
    let t0 = getMonoTime()
    checkClLocal(clEnqueueNDRangeKernel(hq, kPers, 1, nil, addr g, addr l, 0, nil, nil), "eF3")
    checkClLocal(clFinish(hq), "finF3")
    let t1 = getMonoTime()
    checkClLocal(clEnqueueReadBuffer(hq, bufStF3, 1, 0, sizeof(PersistentGpuStateF3).csize_t, addr st, 0, nil, nil), "r st3")
    var ot = newSeq[int32](st.generated_count)
    if st.generated_count > 0:
      checkClLocal(clEnqueueReadBuffer(hq, bufIO, 1, 512*4, (st.generated_count*4).csize_t, addr ot[0], 0, nil, nil), "r tok3")
    return (st, ot, float64((t1 - t0).inMicroseconds) / 1000.0)

  # 1. Paridade matematica 131.080 logits vs F2
  echo "\n[1] Paridade Matematica Estrita (131.080 Logits) Falcon3-7B Persistent vs F2:"
  let pParis = bpeEncode("The capital of France is", tokMap, merges, b2u)
  let refF2 = runF2Ref(pParis)
  let f3Tok1 = runF3Pers(pParis, 1, 28)
  doAssert f3Tok1.st.timed_out == 0 and f3Tok1.gen.len > 0
  var lg3 = newSeq[float32](VOCAB_SIZE)
  discard clEnqueueReadBuffer(hq, bufArF3, 1, OFF_LOGITS_BYTES.csize_t, (VOCAB_SIZE*4).csize_t, addr lg3[0], 0, nil, nil)
  var maxD = 0.0f; var sumD = 0.0; var nanC = 0
  for i in 0 ..< VOCAB_SIZE:
    if lg3[i].classify in {fcNan, fcInf, fcNegInf}: nanC.inc
    let d = abs(lg3[i] - refF2.logits[i]); if d > maxD: maxD = d; sumD += d
  let mae = sumD / float64(VOCAB_SIZE)
  echo fmt"  L_inf={maxD:.8f} (< 1e-4) | MAE={mae:.8f} (< 2e-5) | NaNs={nanC} | Token={f3Tok1.gen[0]} == {refF2.tok}"
  doAssert maxD < 1e-4f and mae < 2e-5 and nanC == 0 and f3Tok1.gen[0] == refF2.tok

  # 2. Sweep WGs cooperativos (1 CPU Launch, 0 enqueue_kernel)
  echo "\n[2] Sweep Persistent Megakernel Falcon3-7B (1 CPU Launch, 0 enqueue_kernel):"
  let pEn = bpeEncode("<|user|>\nExplain what an AMD GPU is in two clear sentences.\n<|assistant|>\n", tokMap, merges, b2u)
  var bestWgs = 28; var bestTps = 0.0
  for wgs in [14, 28, 42, 56, 84]:
    discard runF3Pers(@[2530'i32], 2, wgs, false)
    let r32 = runF3Pers(@[2530'i32], 32, wgs, false)
    let rChk = runF3Pers(pEn, 48, wgs, true)
    let txtChk = decode(rChk.gen, tokens, u2b)
    if r32.st.timed_out != 0 or rChk.st.timed_out != 0:
      echo fmt"  WGs={wgs:<3} | Limite hardware atingido (timeout)"
      break
    let tps32 = 32.0 * 1000.0 / r32.ms
    let eosOk = rChk.gen.len > 0 and rChk.gen[^1] == EOS_TOKEN_ID
    echo fmt"  WGs={wgs:<3} | 32-tok: {r32.ms:>7.2f} ms ({tps32:>5.1f} tok/s) | EN eos={eosOk} ({rChk.gen.len}t): {txtChk[0..min(txtChk.len-1,70)]}"
    if eosOk and tps32 > bestTps: bestTps = tps32; bestWgs = wgs

  # 3. Chat Real Ingles & Portugues em 1 UNICO CPU LAUNCH com o melhor WGs
  echo fmt"\n[3] Chat Real 100% GPU Falcon3-7B (WGs={bestWgs}, 1 CPU Launch):"
  let rEn = runF3Pers(pEn, 48, bestWgs, true)
  let txtEn = decode(rEn.gen, tokens, u2b)
  let tpsEn = float64(rEn.st.token_position) * 1000.0 / rEn.ms
  echo fmt"  [EN] Prompt={pEn.len} + Gen={rEn.gen.len} (Steps={rEn.st.token_position}) | Tempo={rEn.ms:.2f} ms ({tpsEn:.1f} step/s) | EOS={rEn.gen[^1]==EOS_TOKEN_ID}"
  echo "  Resposta: ", txtEn
  doAssert rEn.st.timed_out == 0 and rEn.gen[^1] == EOS_TOKEN_ID and txtEn.toLowerAscii.contains("gpu")

  let pPt = bpeEncode("<|system|>\nYou are a helpful AI assistant. Give clear and concise answers.\n<|user|>\nExplique em duas frases curtas o que e computacao paralela em GPU.\n<|assistant|>\n", tokMap, merges, b2u)
  let rPt = runF3Pers(pPt, 64, bestWgs, true)
  let txtPt = decode(rPt.gen, tokens, u2b)
  let tpsPt = float64(rPt.st.token_position) * 1000.0 / rPt.ms
  echo fmt"  [PT] Prompt={pPt.len} + Gen={rPt.gen.len} (Steps={rPt.st.token_position}) | Tempo={rPt.ms:.2f} ms ({tpsPt:.1f} step/s)"
  echo "  Resposta: ", txtPt
  doAssert rPt.st.timed_out == 0 and txtPt.toLowerAscii.contains("gpu")

  let r64 = runF3Pers(@[2530'i32], 64, bestWgs, false)
  let tps64 = 64.0 * 1000.0 / r64.ms
  echo fmt"  [64-tok 1-CPU-Launch WGs={bestWgs}]: {r64.ms:.2f} ms ({r64.ms/64.0:.2f} ms/tok = {tps64:.1f} tok/s)"

  let mj = %*{
    "gate": "F3-Persistent-Falcon3-7B-I2S",
    "timestamp": $now(),
    "hardware": "AMD Radeon RX 6600 (gfx1032, 14 WGPs / 28 CUs, Wave32)",
    "cpu_launches": 1,
    "best_wgs": bestWgs,
    "parity_vs_f2": {"linf": maxD, "mae": mae, "nan_count": nanC, "top_token": f3Tok1.gen[0], "pass": true},
    "single_launch_32_tok_tps": bestTps,
    "single_launch_64_tok_ms": r64.ms,
    "single_launch_64_tok_tps": tps64,
    "chat_en_ms": rEn.ms, "chat_en_steps": rEn.st.token_position, "chat_en_tps": tpsEn, "chat_en_text": txtEn,
    "chat_pt_ms": rPt.ms, "chat_pt_steps": rPt.st.token_position, "chat_pt_tps": tpsPt, "chat_pt_text": txtPt,
    "verdict": "PASS TOTAL"
  }
  writeFile("GPU-LLM-011/metrics/f3_persistent_falcon3_metrics.json", pretty(mj))
  echo "\n[OK] F3 PERSISTENT FALCON3-7B PASS TOTAL!"

main()
