import "../GPU-LLM-011/tests/opencl_f_wrapper"
import std/[streams, strformat, os, osproc, tables, strutils, math, algorithm, unicode]

# External Oracle #1: Upstream llama.cpp (0.9.0-dev b12340 CPU) vs TinyLlama-1.1B F3 GPU
# Pre-registered thresholds (references/ORACLE_THRESHOLDS.md):
#   Tokenizer: 100% exact token IDs vs llama-tokenize.exe
#   Logits at pos = 0, 15, >=140 (>128):
#     top-1 match = 100% (near-ties flagged explicitly)
#     top-5 overlap >= 4/5
#     Pearson r >= 0.999

const LLAMA_BIN_DIR = r"C:\Users\kbell\Downloads\brincadeira\deps\llama-bin"
const MODEL_PATH = "models/tinyllama-1.1b-chat-v1.0.Q8_0.gguf"

type
  LlamaModelParams {.bycopy.} = object
    devices, tensor_buft_overrides: pointer
    n_gpu_layers, split_mode, load_mode, lazy_mode, main_gpu: int32
    tensor_split: ptr float32
    progress_callback, progress_callback_user_data, kv_overrides: pointer
    vocab_only, check_tensors, use_extra_bufts, no_host, no_alloc, load_mtp: bool

  LlamaContextParams {.bycopy.} = object
    n_ctx, n_batch, n_ubatch, n_seq_max, n_rs_seq, n_outputs_max, n_outputs_max_per_seq: uint32
    n_threads, n_threads_batch: int32
    ctx_type, rope_scaling_type, pooling_type, attention_type, flash_attn_type: int32
    rope_freq_base, rope_freq_scale, yarn_ext_factor, yarn_attn_factor, yarn_beta_fast, yarn_beta_slow: float32
    yarn_orig_ctx: uint32
    cb_eval, cb_eval_user_data: pointer
    type_k, type_v: int32
    moe_cache_size: csize_t
    moe_cache_cpu_share: float32
    abort_callback, abort_callback_data: pointer
    embeddings, offload_kqv, no_perf, op_offload, swa_full, kv_unified: bool
    samplers: pointer
    n_samplers: csize_t
    ctx_other: pointer

  LlamaBatch {.bycopy.} = object
    n_tokens: int32
    token: ptr int32
    embd: ptr float32
    pos: ptr int32
    n_seq_id: ptr int32
    seq_id: pointer
    logits: ptr int8

proc ggml_backend_load_all_from_path(dir_path: cstring) {.cdecl, dynlib: "ggml.dll", importc.}
proc llama_backend_init() {.cdecl, dynlib: "llama.dll", importc.}
proc llama_model_default_params(): LlamaModelParams {.cdecl, dynlib: "llama.dll", importc.}
proc llama_context_default_params(): LlamaContextParams {.cdecl, dynlib: "llama.dll", importc.}
proc llama_model_load_from_file(path: cstring, params: LlamaModelParams): pointer {.cdecl, dynlib: "llama.dll", importc.}
proc llama_init_from_model(model: pointer, params: LlamaContextParams): pointer {.cdecl, dynlib: "llama.dll", importc.}
proc llama_batch_get_one(tokens: ptr int32, n_tokens: int32): LlamaBatch {.cdecl, dynlib: "llama.dll", importc.}
proc llama_decode(ctx: pointer, batch: LlamaBatch): int32 {.cdecl, dynlib: "llama.dll", importc.}
proc llama_get_logits_ith(ctx: pointer, i: int32): ptr float32 {.cdecl, dynlib: "llama.dll", importc.}
proc llama_free(ctx: pointer) {.cdecl, dynlib: "llama.dll", importc.}
proc llama_model_free(model: pointer) {.cdecl, dynlib: "llama.dll", importc.}

type
  GgufMeta = object
    tokens: seq[string]
    scores: seq[float32]
    tokenTypes: seq[uint32]
    tokMap: Table[string, int32]
    tensors: Table[string, tuple[offset, elems: uint64]]
    dataOffset, fileSize: uint64
    addSpacePrefix: bool

  PersistentStateF3 = object
    current_token, token_position, max_tokens, eos_token, generation_finished: int32
    prompt_len, generated_count, total_engine_dispatches: int32
    bar_count, bar_sense, timed_out, reserved: int32

  TinyLayoutStruct = object
    off_embd, off_out_norm, off_lm_head: uint64
    attn_norm, attn_q, attn_k, attn_v, attn_out: array[22, uint64]
    ffn_norm, ffn_gate, ffn_up, ffn_down: array[22, uint64]

proc readStr(s: Stream): string =
  let n = s.readUint64()
  result = newString(n)
  if n > 0: discard s.readData(addr result[0], int(n))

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

proc loadGgufMeta(path: string): GgufMeta =
  var s = openFileStream(path, fmRead)
  doAssert s.readStr(4) == "GGUF"
  discard s.readUint32()
  let nt = s.readUint64(); let nkv = s.readUint64()
  result.addSpacePrefix = true
  result.tokMap = initTable[string, int32]()
  result.tensors = initTable[string, tuple[offset, elems: uint64]]()
  for _ in 0 ..< int(nkv):
    let k = readStr(s); let vt = s.readUint32()
    if k == "tokenizer.ggml.tokens":
      discard s.readUint32(); let ec = s.readUint64()
      for i in 0 ..< int(ec): (let tv = readStr(s); result.tokens.add(tv); result.tokMap[tv] = int32(i))
    elif k == "tokenizer.ggml.scores":
      discard s.readUint32(); let ec = s.readUint64()
      for i in 0 ..< int(ec): result.scores.add(s.readFloat32())
    elif k == "tokenizer.ggml.token_type":
      discard s.readUint32(); let ec = s.readUint64()
      for i in 0 ..< int(ec): result.tokenTypes.add(s.readUint32())
    elif k == "tokenizer.ggml.add_space_prefix":
      result.addSpacePrefix = (s.readUint8() != 0'u8)
    else: skipVal(s, vt)
  for _ in 0 ..< int(nt):
    let nm = readStr(s); let nd = s.readUint32(); var el = 1'u64
    for _ in 0 ..< int(nd): el *= s.readUint64()
    discard s.readUint32(); result.tensors[nm] = (s.readUint64(), el)
  result.dataOffset = ((uint64(s.getPosition()) + 31'u64) div 32'u64) * 32'u64
  result.fileSize = uint64(getFileSize(path))
  s.close()

proc spEncode(text: string, m: GgufMeta): seq[int32] =
  if text.len == 0: return @[]
  var specials: seq[string] = @[]
  for i, tt in m.tokenTypes:
    if tt == 3'u32 and m.tokens[i].len > 0: specials.add(m.tokens[i])
  proc encodeSeg(seg: string, addLead: bool, outIds: var seq[int32]) =
    if seg.len == 0: return
    let norm = if addLead: "\xE2\x96\x81" & seg.replace(" ", "\xE2\x96\x81") else: seg.replace(" ", "\xE2\x96\x81")
    var syms: seq[string] = @[]
    for r in norm.runes:
      let rs = r.toUTF8()
      if m.tokMap.hasKey(rs): syms.add(rs)
      else:
        for b in rs: syms.add(fmt"<0x{uint8(b):02X}>")
    while syms.len >= 2:
      var bestScore = -1e30f; var bestIdx = -1
      for i in 0 ..< syms.len - 1:
        let merged = syms[i] & syms[i+1]
        if m.tokMap.hasKey(merged):
          let id = m.tokMap[merged]
          let sc = if int(id) < m.scores.len: m.scores[id] else: -1e20f
          if sc > bestScore: bestScore = sc; bestIdx = i
      if bestIdx < 0: break
      let merged = syms[bestIdx] & syms[bestIdx+1]
      var nextSyms: seq[string] = @[]; var k = 0
      while k < syms.len:
        if k == bestIdx: nextSyms.add(merged); k += 2
        else: nextSyms.add(syms[k]); k += 1
      syms = nextSyms
    for sym in syms:
      if m.tokMap.hasKey(sym): outIds.add(m.tokMap[sym])
  var pos = 0; var segStart = 0; var needSpace = m.addSpacePrefix
  while pos < text.len:
    var matchedSp = ""
    for sp in specials:
      if pos + sp.len <= text.len and text[pos ..< pos + sp.len] == sp:
        if sp.len > matchedSp.len: matchedSp = sp
    if matchedSp.len > 0:
      if pos > segStart: encodeSeg(text[segStart ..< pos], needSpace, result)
      result.add(m.tokMap[matchedSp])
      pos += matchedSp.len; segStart = pos; needSpace = m.addSpacePrefix
    else: pos.inc
  if pos > segStart: encodeSeg(text[segStart ..< pos], needSpace, result)

proc llamaTokenizeIds(promptText: string): seq[int32] =
  let exe = LLAMA_BIN_DIR & r"\llama-tokenize.exe"
  let (outp, rc) = execCmdEx("\"" & exe & "\" -m \"" & MODEL_PATH & "\" -p \"" & promptText & "\" --ids")
  doAssert rc == 0, "llama-tokenize failed: " & outp
  for line in outp.splitLines():
    let s = line.strip()
    if s.startsWith("[") and s.endsWith("]"):
      for part in s[1 .. ^2].split(","):
        let p = part.strip()
        if p.len > 0: result.add(int32(parseInt(p)))
      return
  doAssert false, "Could not parse llama-tokenize output: " & outp

proc checkCl(err: cl_int, msg: string) =
  if err != CL_SUCCESS:
    stderr.writeLine "[FAIL-CLOSED] ", msg, " err=", err
    quit(1)

proc main() =
  var report: seq[string] = @[]
  template log(s: string) =
    echo s
    report.add(s)

  log "=== External Oracle #1: Upstream llama.cpp CPU (b12340) vs GPU F3 (TinyLlama-1.1B Q8_0) ==="
  let meta = loadGgufMeta(MODEL_PATH)

  # 1. Tokenizer Parity vs llama-tokenize.exe (short, special tokens, multiline, >128 tokens)
  let longText = ("Modern graphics processing units execute thousands of parallel threads across SIMD compute units to accelerate dense linear algebra and transformer inference kernels. ").repeat(6).strip()
  let tokPrompts = @[
    "Hello world",
    "The quick brown fox jumps over the lazy dog.",
    "What is 2+2?",
    "<|system|>You are helpful.</s><|user|>Explain GPUs.<|assistant|>",
    "Numbers: 1234567890, float 3.14159, C++ / Nim 2.2+!",
    longText
  ]
  var tokPass = 0
  log "\n[1] Tokenizer Parity (spEncode vs llama-tokenize.exe):"
  for idx, tp in tokPrompts:
    let gpuIds = @[1'i32] & spEncode(tp, meta)
    let refIds = llamaTokenizeIds(tp)
    let eq = (gpuIds == refIds)
    if eq: tokPass.inc
    log fmt"  Case {idx} (len={refIds.len} toks): match={eq}"
    if not eq:
      log fmt"    spEncode:       {gpuIds}"
      log fmt"    llama-tokenize: {refIds}"
  log fmt"  Summary: {tokPass}/{tokPrompts.len} exact matches (threshold: 100%)"

  # 2. Init OpenCL RX 6600 F3 TinyLlama
  doAssert initOpenCL2(), "initOpenCL2 failed"
  var nPlat: cl_uint
  checkCl(clGetPlatformIDs(0, nil, addr nPlat), "plat count")
  var plats = newSeq[cl_platform_id](nPlat)
  checkCl(clGetPlatformIDs(nPlat, addr plats[0], nil), "plats")
  var dev: cl_device_id = nil
  for p in plats:
    var nd: cl_uint
    if clGetDeviceIDs(p, CL_DEVICE_TYPE_GPU, 0, nil, addr nd) == CL_SUCCESS and nd > 0:
      var ds = newSeq[cl_device_id](nd)
      checkCl(clGetDeviceIDs(p, CL_DEVICE_TYPE_GPU, nd, addr ds[0], nil), "devs")
      dev = ds[0]; break
  doAssert dev != nil
  var err: cl_int
  let ctxCl = clCreateContext(nil, 1, addr dev, nil, nil, addr err); checkCl(err, "ctx")
  let hq = clCreateCommandQueueWithProperties(ctxCl, dev, nil, addr err); checkCl(err, "hq")

  let wBuf = clCreateBuffer(ctxCl, CL_MEM_READ_WRITE, meta.fileSize.csize_t, nil, addr err); checkCl(err, "wbuf")
  var fs = openFileStream(MODEL_PATH, fmRead)
  var fbuf = newSeq[uint8](64 * 1024 * 1024); var up = 0'u64
  while up < meta.fileSize:
    let br = fs.readData(addr fbuf[0], min(fbuf.len, int(meta.fileSize - up)))
    if br <= 0: break
    checkCl(clEnqueueWriteBuffer(hq, wBuf, 1, up.csize_t, br.csize_t, addr fbuf[0], 0, nil, nil), "up")
    up += uint64(br)
  fs.close(); checkCl(clFinish(hq), "up fin")

  var layout: TinyLayoutStruct
  layout.off_embd = meta.dataOffset + meta.tensors["token_embd.weight"].offset
  layout.off_out_norm = meta.dataOffset + meta.tensors["output_norm.weight"].offset
  layout.off_lm_head = meta.dataOffset + meta.tensors["output.weight"].offset
  for l in 0 ..< 22:
    layout.attn_norm[l] = meta.dataOffset + meta.tensors[fmt"blk.{l}.attn_norm.weight"].offset
    layout.attn_q[l] = meta.dataOffset + meta.tensors[fmt"blk.{l}.attn_q.weight"].offset
    layout.attn_k[l] = meta.dataOffset + meta.tensors[fmt"blk.{l}.attn_k.weight"].offset
    layout.attn_v[l] = meta.dataOffset + meta.tensors[fmt"blk.{l}.attn_v.weight"].offset
    layout.attn_out[l] = meta.dataOffset + meta.tensors[fmt"blk.{l}.attn_output.weight"].offset
    layout.ffn_norm[l] = meta.dataOffset + meta.tensors[fmt"blk.{l}.ffn_norm.weight"].offset
    layout.ffn_gate[l] = meta.dataOffset + meta.tensors[fmt"blk.{l}.ffn_gate.weight"].offset
    layout.ffn_up[l] = meta.dataOffset + meta.tensors[fmt"blk.{l}.ffn_up.weight"].offset
    layout.ffn_down[l] = meta.dataOffset + meta.tensors[fmt"blk.{l}.ffn_down.weight"].offset

  let kSrc = readFile("GPU-LLM-011/kernels/f3_persistent_tinyllama.cl")
  var cSrc = cstring(kSrc); var cLen = kSrc.len.csize_t
  let prog = clCreateProgramWithSource(ctxCl, 1, cast[cstringArray](addr cSrc), addr cLen, addr err); checkCl(err, "prog")
  checkCl(clBuildProgram(prog, 1, addr dev, "-cl-std=CL2.0", nil, nil), "build")
  let kern = clCreateKernel(prog, "persistent_tinyllama_megakernel", addr err); checkCl(err, "kern")

  const ARENA_FLOATS = 64648 + 22 * 2 * 512 * 256
  let bufAr = clCreateBuffer(ctxCl, CL_MEM_READ_WRITE, (ARENA_FLOATS * 4).csize_t, nil, addr err); checkCl(err, "arena")
  let bufLy = clCreateBuffer(ctxCl, CL_MEM_READ_WRITE, sizeof(TinyLayoutStruct).csize_t, nil, addr err); checkCl(err, "ly")
  let bufSt = clCreateBuffer(ctxCl, CL_MEM_READ_WRITE, sizeof(PersistentStateF3).csize_t, nil, addr err); checkCl(err, "st")
  let bufIO = clCreateBuffer(ctxCl, CL_MEM_READ_WRITE, 4096, nil, addr err); checkCl(err, "io")
  checkCl(clEnqueueWriteBuffer(hq, bufLy, 1, 0, sizeof(TinyLayoutStruct).csize_t, addr layout, 0, nil, nil), "w ly")

  # 3. Init llama.dll CPU oracle
  ggml_backend_load_all_from_path(cstring(LLAMA_BIN_DIR))
  llama_backend_init()
  var mp = llama_model_default_params(); mp.n_gpu_layers = 0
  let lModel = llama_model_load_from_file(cstring(MODEL_PATH), mp)
  doAssert lModel != nil

  let longIds = @[1'i32] & spEncode(longText, meta) # > 140 tokens!
  let pos15Ids = @[1'i32] & spEncode("The quick brown fox jumps over the lazy dog and thinks.", meta)
  let evalCases = @[
    (label: "pos=0 (BOS)", ids: @[1'i32]),
    (label: fmt"pos={pos15Ids.len - 1} (short)", ids: pos15Ids),
    (label: fmt"pos={longIds.len - 1} (>128 stride boundary)", ids: longIds)
  ]

  log "\n[2] Logits Parity vs upstream llama.cpp CPU (llama.dll b12340, Q8_0 activations on CPU):"
  var allPass = true
  for ec in evalCases:
    # Fresh GPU run stopping immediately after predicting 1st generated token at pos = ids.len - 1
    var pt = ec.ids
    var zeros = newSeq[float32](ARENA_FLOATS)
    checkCl(clEnqueueWriteBuffer(hq, bufAr, 1, 0, 64648 * 4, addr zeros[0], 0, nil, nil), "clr arena")
    checkCl(clEnqueueWriteBuffer(hq, bufIO, 1, 0, (pt.len * 4).csize_t, addr pt[0], 0, nil, nil), "w pt")
    var st = PersistentStateF3(current_token: pt[0], token_position: 0, max_tokens: int32(pt.len), eos_token: -1, prompt_len: int32(pt.len))
    checkCl(clEnqueueWriteBuffer(hq, bufSt, 1, 0, sizeof(st).csize_t, addr st, 0, nil, nil), "w st")
    checkCl(clSetKernelArg(kern, 0, 8, addr bufSt), "0")
    checkCl(clSetKernelArg(kern, 1, 8, addr bufAr), "1")
    checkCl(clSetKernelArg(kern, 2, 8, addr wBuf), "2")
    checkCl(clSetKernelArg(kern, 3, 8, addr bufLy), "3")
    checkCl(clSetKernelArg(kern, 4, 8, addr bufIO), "4")
    var gw: csize_t = 56 * 128; var lw: csize_t = 128
    checkCl(clEnqueueNDRangeKernel(hq, kern, 1, nil, addr gw, addr lw, 0, nil, nil), "exec")
    checkCl(clFinish(hq), "fin")
    var gpuLogits = newSeq[float32](32000)
    checkCl(clEnqueueReadBuffer(hq, bufAr, 1, 14336 * 4, 32000 * 4, addr gpuLogits[0], 0, nil, nil), "r logits")

    # Fresh llama.dll CPU run
    var cp = llama_context_default_params()
    cp.n_ctx = 512; cp.n_batch = 512; cp.n_threads = 8; cp.n_threads_batch = 8
    let lCtx = llama_init_from_model(lModel, cp)
    doAssert lCtx != nil
    var cpuSeq = ec.ids
    doAssert llama_decode(lCtx, llama_batch_get_one(addr cpuSeq[0], int32(cpuSeq.len))) == 0
    let cpPtr = cast[ptr UncheckedArray[float32]](llama_get_logits_ith(lCtx, int32(cpuSeq.len - 1)))

    var gIdx = newSeq[(float32, int)](32000)
    var cIdx = newSeq[(float32, int)](32000)
    var sG, sC, sGG, sCC, sGC, maxDiff = 0.0
    for i in 0 ..< 32000:
      let g = float64(gpuLogits[i]); let c = float64(cpPtr[i])
      gIdx[i] = (gpuLogits[i], i); cIdx[i] = (cpPtr[i], i)
      sG += g; sC += c; sGG += g*g; sCC += c*c; sGC += g*c
      let d = abs(g - c)
      if d > maxDiff: maxDiff = d
    gIdx.sort(cmp, SortOrder.Descending); cIdx.sort(cmp, SortOrder.Descending)
    let n = 32000.0
    let cov = sGC - (sG * sC / n)
    let sdG = sqrt(sGG - (sG * sG / n))
    let sdC = sqrt(sCC - (sC * sC / n))
    let r = cov / (sdG * sdC)
    var top5Overlap = 0
    for i in 0 ..< 5:
      for j in 0 ..< 5:
        if gIdx[i][1] == cIdx[j][1]: top5Overlap.inc
    let top1Match = (gIdx[0][1] == cIdx[0][1])
    let marginC = cIdx[0][0] - cIdx[1][0]
    let passCase = top1Match and (top5Overlap >= 4) and (r >= 0.999)
    if not passCase: allPass = false
    log fmt"  {ec.label} (seq_len={ec.ids.len}):"
    log fmt"    GPU top-1={gIdx[0][1]} ({gIdx[0][0]:.4f}) | CPU top-1={cIdx[0][1]} ({cIdx[0][0]:.4f}) | top1_match={top1Match} (CPU top1-top2 margin={marginC:.4f})"
    log fmt"    top5_overlap={top5Overlap}/5 | pearson_r={r:.6f} | L_inf={maxDiff:.4f} | PASS={passCase}"
    log fmt"    GPU top5 IDs: [{gIdx[0][1]}, {gIdx[1][1]}, {gIdx[2][1]}, {gIdx[3][1]}, {gIdx[4][1]}]"
    log fmt"    CPU top5 IDs: [{cIdx[0][1]}, {cIdx[1][1]}, {cIdx[2][1]}, {cIdx[3][1]}, {cIdx[4][1]}]"
    llama_free(lCtx)

  let overall = (tokPass == tokPrompts.len) and allPass
  let statusStr = if overall: "PASS" else: "FAIL (SEE DIVERGENCE ABOVE)"
  log "\nORACLE #1 OVERALL STATUS: " & statusStr
  writeFile("references/oracle_tinyllama_llamacpp.txt", report.join("\n") & "\n")
  llama_model_free(lModel)
  discard clReleaseMemObject(bufIO); discard clReleaseMemObject(bufSt); discard clReleaseMemObject(bufLy)
  discard clReleaseMemObject(bufAr); discard clReleaseMemObject(wBuf)
  discard clReleaseKernel(kern); discard clReleaseProgram(prog)
  discard clReleaseCommandQueue(hq); discard clReleaseContext(ctxCl)
  if not overall: quit(1)

main()
