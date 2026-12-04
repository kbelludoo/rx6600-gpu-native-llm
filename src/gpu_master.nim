# GPU-LLM-011 Master CLI — Execucao 100% na AMD Radeon RX 6600 (gfx1032)
# Unifica os 3 modelos reais (TinyLlama-1.1B Q8_0, BitNet-b1.58-2B-4T I2_S, Falcon3-7B I2_S),
# o estudo de silicio / bits e os modos 1-CPU-Launch (Persistent Cooperative & OpenCL 2.0 DSE).

import "../GPU-LLM-011/tests/opencl_f_wrapper"
import std/[streams, strformat, monotimes, times, os, json, tables, strutils, unicode]

type
  ModelKind = enum
    mkTinyLlama = "tinyllama"
    mkBitNet    = "bitnet"
    mkFalcon3   = "falcon3"

  ExecMode = enum
    emPersistent = "persistent"
    emDse        = "dse"

  GgufMeta = object
    tokens: seq[string]
    scores: seq[float32]
    tokenTypes: seq[uint32]
    tokMap: Table[string, int32]
    merges: Table[string, int]
    tensors: Table[string, tuple[offset, elems: uint64]]
    dataOffset: uint64
    fileSize: uint64
    bosToken: int32
    eosToken: int32
    eosToken2: int32
    addSpacePrefix: bool

  PersistentStateF3 = object
    current_token, token_position, max_tokens, eos_token, generation_finished: int32
    prompt_len, generated_count, total_engine_dispatches: int32
    bar_count, bar_sense, timed_out, reserved: int32

  PersistentStateBN = object
    current_token, token_position, max_tokens, eos_token, eos_token2: int32
    generation_finished, prompt_len, generated_count, total_engine_dispatches: int32
    bar_count, bar_sense, timed_out: int32

  DseStateF2 = object
    current_token, token_position, max_tokens, eos_token, generation_finished: int32
    prompt_len, generated_count, total_engine_dispatches: int32
    dispatches_attempted, dispatches_enqueued, dispatches_failed: int32
    last_error_code, failed_stage: int32

  TinyLayoutStruct = object
    off_embd, off_out_norm, off_lm_head: uint64
    attn_norm, attn_q, attn_k, attn_v, attn_out: array[22, uint64]
    ffn_norm, ffn_gate, ffn_up, ffn_down: array[22, uint64]

  BitNetLayoutStruct = object
    off_embd, off_out_norm: uint64
    attn_norm, attn_sub_norm: array[30, uint64]
    attn_q, attn_q_sc, attn_k, attn_k_sc, attn_v, attn_v_sc, attn_out, attn_out_sc: array[30, uint64]
    ffn_norm, ffn_sub_norm: array[30, uint64]
    ffn_gate, ffn_gate_sc, ffn_up, ffn_up_sc, ffn_down, ffn_down_sc: array[30, uint64]

  Falcon3LayoutStruct = object
    off_embd, off_out_norm, off_lm_head: uint64
    attn_norm: array[28, uint64]
    attn_q, attn_q_sc, attn_k, attn_k_sc, attn_v, attn_v_sc, attn_out, attn_out_sc: array[28, uint64]
    ffn_norm: array[28, uint64]
    ffn_gate, ffn_gate_sc, ffn_up, ffn_up_sc, ffn_down, ffn_down_sc: array[28, uint64]

  GpuCtx = object
    dev: cl_device_id
    ctx: cl_context
    hq: cl_command_queue
    dq: cl_command_queue

proc checkCl(err: cl_int, ctxMsg: string) =
  if err != CL_SUCCESS:
    stderr.writeLine "[FAIL-CLOSED] ", ctxMsg, " (OpenCL err=", err, ")"
    quit(1)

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

proc loadGgufMeta(path: string, defBos, defEos, defEos2: int32): GgufMeta =
  if not fileExists(path):
    stderr.writeLine "[FAIL-CLOSED] GGUF nao encontrado: ", path
    quit(1)
  var s = openFileStream(path, fmRead)
  let magic = s.readStr(4)
  if magic != "GGUF":
    stderr.writeLine "[FAIL-CLOSED] Magic invalido em ", path
    quit(1)
  discard s.readUint32()
  let nt = s.readUint64(); let nkv = s.readUint64()
  result.bosToken = defBos; result.eosToken = defEos; result.eosToken2 = defEos2
  result.addSpacePrefix = true
  result.tokMap = initTable[string, int32]()
  result.merges = initTable[string, int]()
  result.tensors = initTable[string, tuple[offset, elems: uint64]]()
  for _ in 0 ..< int(nkv):
    let k = readStr(s); let vt = s.readUint32()
    if k == "tokenizer.ggml.tokens":
      discard s.readUint32(); let ec = s.readUint64()
      for i in 0 ..< int(ec):
        let tv = readStr(s); result.tokens.add(tv); result.tokMap[tv] = int32(i)
    elif k == "tokenizer.ggml.scores":
      discard s.readUint32(); let ec = s.readUint64()
      for _ in 0 ..< int(ec): result.scores.add(s.readFloat32())
    elif k == "tokenizer.ggml.token_type":
      discard s.readUint32(); let ec = s.readUint64()
      for _ in 0 ..< int(ec): result.tokenTypes.add(s.readUint32())
    elif k == "tokenizer.ggml.merges":
      discard s.readUint32(); let ec = s.readUint64()
      for i in 0 ..< int(ec): result.merges[readStr(s)] = i
    elif k == "tokenizer.ggml.add_space_prefix":
      result.addSpacePrefix = (s.readUint8() != 0'u8)
    elif k == "tokenizer.ggml.bos_token_id": result.bosToken = int32(s.readUint32())
    elif k == "tokenizer.ggml.eos_token_id": result.eosToken = int32(s.readUint32())
    else: skipVal(s, vt)
  for _ in 0 ..< int(nt):
    let nm = readStr(s); let nd = s.readUint32(); var el = 1'u64
    for _ in 0 ..< int(nd): el *= s.readUint64()
    discard s.readUint32(); result.tensors[nm] = (s.readUint64(), el)
  result.dataOffset = ((uint64(s.getPosition()) + 31'u64) div 32'u64) * 32'u64
  result.fileSize = uint64(getFileSize(path))
  s.close()

proc buildB2U(): array[256, string] =
  var cp = 256
  for b in 0..255:
    if (b >= 33 and b <= 126) or (b >= 161 and b <= 172) or (b >= 174 and b <= 255):
      result[b] = Rune(b).toUTF8()
    else:
      result[b] = Rune(cp).toUTF8(); cp.inc

proc isBpeLetter(r: Rune): bool = isAlpha(r)
proc isBpeDigit(r: Rune): bool = r.int32 >= ord('0') and r.int32 <= ord('9')
proc isBpeWs(r: Rune): bool = r.int32 in [9, 10, 11, 12, 13, 32]

proc collectSpecialTokens(m: GgufMeta): seq[string] =
  for i, tt in m.tokenTypes:
    if tt == 3'u32 and i < m.tokens.len and m.tokens[i].len > 0:
      result.add(m.tokens[i])

proc preTokenizeBpe(seg: string): seq[string] =
  let runes = toRunes(seg)
  var i = 0
  let n = runes.len
  while i < n:
    let r = runes[i]
    if r == Rune('\'') and i + 1 < n:
      let c1 = unicode.toLower(runes[i+1])
      if c1 in [Rune('s'), Rune('t'), Rune('m'), Rune('d')]:
        result.add(runes[i].toUTF8() & runes[i+1].toUTF8())
        i += 2; continue
      elif i + 2 < n:
        let c2 = unicode.toLower(runes[i+2])
        if (c1 == Rune('r') and c2 == Rune('e')) or (c1 == Rune('v') and c2 == Rune('e')) or (c1 == Rune('l') and c2 == Rune('l')):
          result.add(runes[i].toUTF8() & runes[i+1].toUTF8() & runes[i+2].toUTF8())
          i += 3; continue
    if not isBpeWs(r) and not isBpeLetter(r) and not isBpeDigit(r) and i + 1 < n and isBpeLetter(runes[i+1]):
      var j = i + 1
      while j < n and isBpeLetter(runes[j]): j.inc
      var sOut = ""; for k in i ..< j: sOut.add(runes[k].toUTF8())
      result.add(sOut); i = j; continue
    if r == Rune(' ') and i + 1 < n and isBpeLetter(runes[i+1]):
      var j = i + 1
      while j < n and isBpeLetter(runes[j]): j.inc
      var sOut = ""; for k in i ..< j: sOut.add(runes[k].toUTF8())
      result.add(sOut); i = j; continue
    if isBpeLetter(r):
      var j = i
      while j < n and isBpeLetter(runes[j]): j.inc
      var sOut = ""; for k in i ..< j: sOut.add(runes[k].toUTF8())
      result.add(sOut); i = j; continue
    if isBpeDigit(r):
      var j = i
      while j < n and j - i < 3 and isBpeDigit(runes[j]): j.inc
      var sOut = ""; for k in i ..< j: sOut.add(runes[k].toUTF8())
      result.add(sOut); i = j; continue
    if r == Rune(' ') and i + 1 < n and not isBpeWs(runes[i+1]) and not isBpeLetter(runes[i+1]) and not isBpeDigit(runes[i+1]):
      var j = i + 1
      while j < n and not isBpeWs(runes[j]) and not isBpeLetter(runes[j]) and not isBpeDigit(runes[j]): j.inc
      while j < n and runes[j] in [Rune('\r'), Rune('\n')]: j.inc
      var sOut = ""; for k in i ..< j: sOut.add(runes[k].toUTF8())
      result.add(sOut); i = j; continue
    if not isBpeWs(r) and not isBpeLetter(r) and not isBpeDigit(r):
      var j = i
      while j < n and not isBpeWs(runes[j]) and not isBpeLetter(runes[j]) and not isBpeDigit(runes[j]): j.inc
      while j < n and runes[j] in [Rune('\r'), Rune('\n')]: j.inc
      var sOut = ""; for k in i ..< j: sOut.add(runes[k].toUTF8())
      result.add(sOut); i = j; continue
    if isBpeWs(r):
      var j = i; var hasNl = false
      while j < n and isBpeWs(runes[j]):
        if runes[j] in [Rune('\r'), Rune('\n')]: hasNl = true
        j.inc
      if hasNl:
        var lastNl = i
        for m in i ..< j:
          if runes[m] in [Rune('\r'), Rune('\n')]: lastNl = m
        var sOut = ""; for m in i .. lastNl: sOut.add(runes[m].toUTF8())
        result.add(sOut); i = lastNl + 1; continue
      elif j < n and j - i > 1:
        var sOut = ""; for m in i ..< j - 1: sOut.add(runes[m].toUTF8())
        result.add(sOut); i = j - 1; continue
      else:
        var sOut = ""; for m in i ..< j: sOut.add(runes[m].toUTF8())
        result.add(sOut); i = j; continue

proc bpeEncode(text: string, m: GgufMeta, b2u: array[256, string]): seq[int32] =
  if text.len == 0: return @[]
  let specials = collectSpecialTokens(m)
  proc encSeg(seg: string, outIds: var seq[int32]) =
    for ch in preTokenizeBpe(seg):
      var w: seq[string] = @[]
      for b in ch: w.add(b2u[uint8(b)])
      while w.len >= 2:
        var br = int.high; var bi = -1
        for j in 0 ..< w.len - 1:
          let p = w[j] & " " & w[j+1]
          if m.merges.hasKey(p) and m.merges[p] < br: br = m.merges[p]; bi = j
        if bi < 0: break
        let merged = w[bi] & w[bi+1]
        var nw: seq[string] = @[]; var k = 0
        while k < w.len:
          if k == bi: nw.add(merged); k += 2
          else: nw.add(w[k]); k += 1
        w = nw
      for s in w:
        if m.tokMap.hasKey(s): outIds.add(m.tokMap[s])
  var pos = 0; var segStart = 0
  while pos < text.len:
    var matchedSp = ""
    for sp in specials:
      if pos + sp.len <= text.len and text[pos ..< pos + sp.len] == sp:
        if sp.len > matchedSp.len: matchedSp = sp
    if matchedSp.len > 0:
      if pos > segStart: encSeg(text[segStart ..< pos], result)
      result.add(m.tokMap[matchedSp])
      pos += matchedSp.len; segStart = pos
    else:
      pos.inc
  if pos > segStart: encSeg(text[segStart ..< pos], result)

proc spEncode(text: string, m: GgufMeta): seq[int32] =
  if text.len == 0: return @[]
  let specials = collectSpecialTokens(m)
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
          if sc > bestScore:
            bestScore = sc; bestIdx = i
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
    else:
      pos.inc
  if pos > segStart: encodeSeg(text[segStart ..< pos], needSpace, result)

proc validatePromptLimits(ptLen: int, maxNew: int32, ctxLimit: int = 512) =
  if ptLen < 1 or ptLen >= ctxLimit:
    stderr.writeLine fmt"[FAIL-CLOSED] Prompt possui {ptLen} tokens, fora do limite seguro 1..{ctxLimit - 1} (KV cache MAX_SEQ={ctxLimit})."
    quit(1)
  if maxNew < 1:
    stderr.writeLine fmt"[FAIL-CLOSED] --max-tokens invalido ({maxNew}); informe valor >= 1."
    quit(1)

proc decodeTokens(ids: seq[int32], m: GgufMeta, u2b: Table[string, uint8], isSp: bool): string =
  for id in ids:
    if id == m.eosToken or (m.eosToken2 >= 0 and id == m.eosToken2): break
    if id < 0 or id >= int32(m.tokens.len): continue
    let s = m.tokens[id]
    if isSp:
      if s == "<0x0A>": result.add("\n")
      elif s == "<0x09>": result.add("\t")
      else: result.add(s.replace("\xE2\x96\x81", " "))
    else:
      if s == "\n" or s == "\t": result.add(s); continue
      for r in s.runes:
        let rs = r.toUTF8()
        if u2b.hasKey(rs): result.add(char(u2b[rs])) else: result.add(rs)

proc initRx6600(needDeviceQueue: bool): GpuCtx =
  if not initOpenCL2():
    stderr.writeLine "[FAIL-CLOSED] Falha ao carregar OpenCL 2.0"
    quit(1)
  var np: cl_uint; checkCl(clGetPlatformIDs(0, nil, addr np), "clGetPlatformIDs count")
  var ps = newSeq[cl_platform_id](np); checkCl(clGetPlatformIDs(np, addr ps[0], nil), "clGetPlatformIDs")
  for p in ps:
    var nd: cl_uint
    if clGetDeviceIDs(p, CL_DEVICE_TYPE_GPU, 0, nil, addr nd) == CL_SUCCESS and nd > 0:
      var ds = newSeq[cl_device_id](nd); checkCl(clGetDeviceIDs(p, CL_DEVICE_TYPE_GPU, nd, addr ds[0], nil), "clGetDeviceIDs")
      result.dev = ds[0]; break
  if result.dev == nil:
    stderr.writeLine "[FAIL-CLOSED] Nenhuma GPU OpenCL detectada"
    quit(1)
  var err: cl_int
  result.ctx = clCreateContext(nil, 1, addr result.dev, nil, nil, addr err); checkCl(err, "clCreateContext")
  result.hq  = clCreateCommandQueue(result.ctx, result.dev, 0, addr err); checkCl(err, "clCreateCommandQueue")
  if needDeviceQueue:
    var qp: array[5, cl_queue_properties] = [
      CL_QUEUE_PROPERTIES.cl_queue_properties,
      (CL_QUEUE_ON_DEVICE or CL_QUEUE_ON_DEVICE_DEFAULT or CL_QUEUE_OUT_OF_ORDER_EXEC_MODE_ENABLE).cl_queue_properties,
      CL_QUEUE_SIZE.cl_queue_properties, 8388608.cl_queue_properties, 0.cl_queue_properties
    ]
    result.dq = clCreateCommandQueueWithProperties(result.ctx, result.dev, addr qp[0], addr err)
    checkCl(err, "clCreateCommandQueueWithProperties(device)")

proc uploadWeights(g: GpuCtx, path: string, fileSize: uint64): cl_mem =
  var err: cl_int
  result = clCreateBuffer(g.ctx, CL_MEM_READ_WRITE, fileSize.csize_t, nil, addr err); checkCl(err, "alloc weights")
  var fs = openFileStream(path, fmRead)
  var buf = newSeq[uint8](64 * 1024 * 1024); var up = 0'u64
  while up < fileSize:
    let br = fs.readData(addr buf[0], min(buf.len, int(fileSize - up))); if br <= 0: break
    checkCl(clEnqueueWriteBuffer(g.hq, result, 1, up.csize_t, br.csize_t, addr buf[0], 0, nil, nil), "upload weights")
    up += uint64(br)
  fs.close(); checkCl(clFinish(g.hq), "finish upload")

proc buildProgramKernel(g: GpuCtx, clPath, kernelName: string): tuple[prog: cl_program, kern: cl_kernel] =
  let src = readFile(clPath)
  var cSrc = cstring(src); var cLen = src.len.csize_t; var err: cl_int
  result.prog = clCreateProgramWithSource(g.ctx, 1, cast[cstringArray](addr cSrc), addr cLen, addr err)
  checkCl(err, "clCreateProgramWithSource " & clPath)
  let rc = clBuildProgram(result.prog, 1, addr g.dev, "-cl-std=CL2.0", nil, nil)
  if rc != CL_SUCCESS:
    var ls: csize_t; discard clGetProgramBuildInfo(result.prog, g.dev, CL_PROGRAM_BUILD_LOG, 0, nil, addr ls)
    var lb = newString(ls); discard clGetProgramBuildInfo(result.prog, g.dev, CL_PROGRAM_BUILD_LOG, ls, addr lb[0], nil)
    stderr.writeLine lb; quit(1)
  result.kern = clCreateKernel(result.prog, cstring(kernelName), addr err)
  checkCl(err, "clCreateKernel " & kernelName)

proc runTinyLlama(g: GpuCtx, mode: ExecMode, prompt: string, maxNew, wgs: int32, bench: bool) =
  let mp = "models/tinyllama-1.1b-chat-v1.0.Q8_0.gguf"
  let meta = loadGgufMeta(mp, 1, 2, -1)
  let wBuf = uploadWeights(g, mp, meta.fileSize)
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

  const ARENA_BYTES = (64648 + 22 * 2 * 512 * 256) * 4
  var err: cl_int
  let bufAr = clCreateBuffer(g.ctx, CL_MEM_READ_WRITE, ARENA_BYTES.csize_t, nil, addr err); checkCl(err, "arena")
  let bufLy = clCreateBuffer(g.ctx, CL_MEM_READ_WRITE, sizeof(TinyLayoutStruct).csize_t, nil, addr err)
  let bufIO = clCreateBuffer(g.ctx, CL_MEM_READ_WRITE, 4096, nil, addr err)
  checkCl(clEnqueueWriteBuffer(g.hq, bufLy, 1, 0, sizeof(TinyLayoutStruct).csize_t, addr layout, 0, nil, nil), "w ly")

  let pToks = @[1'i32] & spEncode(fmt"<|system|>\nYou are a helpful AI assistant.</s>\n<|user|>\n{prompt}</s>\n<|assistant|>\n", meta)
  validatePromptLimits(pToks.len, maxNew, 512)

  if mode == emPersistent:
    let (prog, kPers) = buildProgramKernel(g, "GPU-LLM-011/kernels/f3_persistent_tinyllama.cl", "persistent_tinyllama_megakernel")
    let bufSt = clCreateBuffer(g.ctx, CL_MEM_READ_WRITE, sizeof(PersistentStateF3).csize_t, nil, addr err)
    proc execOnce(toks: seq[int32], mn: int32, useEos: bool): tuple[st: PersistentStateF3, gen: seq[int32], ms: float64] =
      validatePromptLimits(toks.len, mn, 512)
      var pt = toks
      checkCl(clEnqueueWriteBuffer(g.hq, bufIO, 1, 0, (pt.len*4).csize_t, addr pt[0], 0, nil, nil), "w pt")
      var st = PersistentStateF3(current_token: pt[0], token_position: 0, max_tokens: min(int32(pt.len)-1+mn, 512'i32), eos_token: if useEos: meta.eosToken else: -1'i32, prompt_len: int32(pt.len))
      checkCl(clEnqueueWriteBuffer(g.hq, bufSt, 1, 0, sizeof(st).csize_t, addr st, 0, nil, nil), "w st")
      checkCl(clSetKernelArg(kPers, 0, 8, addr bufSt), "0"); checkCl(clSetKernelArg(kPers, 1, 8, addr bufAr), "1")
      checkCl(clSetKernelArg(kPers, 2, 8, addr wBuf), "2"); checkCl(clSetKernelArg(kPers, 3, 8, addr bufLy), "3"); checkCl(clSetKernelArg(kPers, 4, 8, addr bufIO), "4")
      var gw: csize_t = (wgs * 128).csize_t; var lw: csize_t = 128
      checkCl(clFinish(g.hq), "sync")
      let t0 = getMonoTime()
      checkCl(clEnqueueNDRangeKernel(g.hq, kPers, 1, nil, addr gw, addr lw, 0, nil, nil), "exec")
      checkCl(clFinish(g.hq), "fin")
      let t1 = getMonoTime()
      checkCl(clEnqueueReadBuffer(g.hq, bufSt, 1, 0, sizeof(st).csize_t, addr st, 0, nil, nil), "r st")
      var ot = newSeq[int32](st.generated_count)
      if st.generated_count > 0: checkCl(clEnqueueReadBuffer(g.hq, bufIO, 1, 512*4, (st.generated_count*4).csize_t, addr ot[0], 0, nil, nil), "r tok")
      return (st, ot, float64((t1 - t0).inMicroseconds) / 1000.0)
    if bench:
      discard execOnce(@[1'i32], 2, false)
      let b32 = execOnce(@[1'i32], 32, false); let b64 = execOnce(@[1'i32], 64, false)
      echo fmt"[TinyLlama-1.1B Q8_0 | Persistent WGs={wgs} | 1 CPU Launch] 32-tok: {b32.ms:.2f} ms ({32000.0/b32.ms:.1f} tok/s) | 64-tok: {b64.ms:.2f} ms ({64000.0/b64.ms:.1f} tok/s)"
    let r = execOnce(pToks, maxNew, true)
    let txt = decodeTokens(r.gen, meta, initTable[string, uint8](), true)
    echo fmt"[TinyLlama-1.1B Persistent | 1 CPU Launch | WGs={wgs}] Prompt={pToks.len} Gen={r.gen.len} ({r.st.token_position} steps in {r.ms:.2f} ms = {float64(r.st.token_position)*1000.0/r.ms:.1f} step/s)"
    echo "Resposta: ", txt
    discard clReleaseMemObject(bufSt); discard clReleaseKernel(kPers); discard clReleaseProgram(prog)
  else:
    let (prog, kCtrl) = buildProgramKernel(g, "GPU-LLM-011/kernels/f2_autonomous_optimized.cl", "gpu_autonomous_controller_f2")
    let bufSt = clCreateBuffer(g.ctx, CL_MEM_READ_WRITE, sizeof(DseStateF2).csize_t, nil, addr err)
    var pt = pToks
    checkCl(clEnqueueWriteBuffer(g.hq, bufIO, 1, 0, (pt.len*4).csize_t, addr pt[0], 0, nil, nil), "w pt")
    var st = DseStateF2(current_token: pt[0], token_position: 0, max_tokens: min(int32(pt.len)-1+maxNew, 512'i32), eos_token: meta.eosToken, prompt_len: int32(pt.len))
    checkCl(clEnqueueWriteBuffer(g.hq, bufSt, 1, 0, sizeof(st).csize_t, addr st, 0, nil, nil), "w st")
    checkCl(clSetKernelArg(kCtrl, 0, 8, addr bufSt), "0"); checkCl(clSetKernelArg(kCtrl, 1, 8, addr bufAr), "1")
    checkCl(clSetKernelArg(kCtrl, 2, 8, addr wBuf), "2"); checkCl(clSetKernelArg(kCtrl, 3, 8, addr bufLy), "3"); checkCl(clSetKernelArg(kCtrl, 4, 8, addr bufIO), "4")
    var g1: csize_t = 1; var l1: csize_t = 1
    let t0 = getMonoTime()
    checkCl(clEnqueueNDRangeKernel(g.hq, kCtrl, 1, nil, addr g1, addr l1, 0, nil, nil), "exec")
    checkCl(clFinish(g.hq), "fin")
    let t1 = getMonoTime()
    checkCl(clEnqueueReadBuffer(g.hq, bufSt, 1, 0, sizeof(st).csize_t, addr st, 0, nil, nil), "r st")
    var ot = newSeq[int32](st.generated_count)
    if st.generated_count > 0: checkCl(clEnqueueReadBuffer(g.hq, bufIO, 1, 512*4, (st.generated_count*4).csize_t, addr ot[0], 0, nil, nil), "r tok")
    let ms = float64((t1 - t0).inMicroseconds) / 1000.0
    let txt = decodeTokens(ot, meta, initTable[string, uint8](), true)
    echo fmt"[TinyLlama-1.1B DSE F2 | 1 CPU Launch] Prompt={pt.len} Gen={ot.len} ({st.token_position} steps in {ms:.2f} ms = {float64(st.token_position)*1000.0/ms:.1f} step/s) | DSE={st.dispatches_enqueued}"
    echo "Resposta: ", txt
    discard clReleaseMemObject(bufSt); discard clReleaseKernel(kCtrl); discard clReleaseProgram(prog)
  discard clReleaseMemObject(bufIO); discard clReleaseMemObject(bufLy); discard clReleaseMemObject(bufAr); discard clReleaseMemObject(wBuf)

proc buildBitNetPromptTokens(prompt, bitnetTpl: string, meta: GgufMeta, b2u: array[256, string]): seq[int32] =
  case bitnetTpl
  of "user":
    # Microsoft BitNet issue #688 official tokenizer_config.json chat format
    return @[128000'i32] & bpeEncode(fmt"User: {prompt}<|eot_id|>Assistant:", meta, b2u)
  of "human":
    # GGUF embedded tokenizer.chat_template variant
    return @[128000'i32] & bpeEncode(fmt"Human: {prompt}\n\nBITNETAssistant: ", meta, b2u)
  of "llama3":
    return bpeEncode(fmt"<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n{prompt}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n", meta, b2u)
  of "raw":
    return @[128000'i32] & bpeEncode(prompt, meta, b2u)
  else:
    stderr.writeLine "[FAIL-CLOSED] --bitnet-tpl desconhecido: ", bitnetTpl
    quit(1)

proc runBitNet2B(g: GpuCtx, mode: ExecMode, prompt: string, maxNew, wgs: int32, bench: bool, bitnetTpl: string) =
  if mode == emDse:
    stderr.writeLine "[FAIL-CLOSED] BitNet-b1.58-2B utiliza o Persistent Cooperative Megakernel (1 CPU launch, 0 enqueue_kernel). Use --mode:persistent."
    quit(1)
  let mp = "models/bitnet-b1.58-2B-4T.i2_s.gguf"
  var meta = loadGgufMeta(mp, 128000, 128009, 128001)
  meta.eosToken = 128009; meta.eosToken2 = 128001
  let b2u = buildB2U(); var u2b = initTable[string, uint8]()
  for b in 0..255: u2b[b2u[b]] = uint8(b)
  let wBuf = uploadWeights(g, mp, meta.fileSize)
  var layout: BitNetLayoutStruct
  layout.off_embd = meta.dataOffset + meta.tensors["token_embd.weight"].offset
  layout.off_out_norm = meta.dataOffset + meta.tensors["output_norm.weight"].offset
  for l in 0 ..< 30:
    template gO(n: string): uint64 = meta.dataOffset + meta.tensors[n].offset
    template gsO(n: string): uint64 = meta.dataOffset + meta.tensors[n].offset + (meta.tensors[n].elems div 4)
    layout.attn_norm[l] = gO(fmt"blk.{l}.attn_norm.weight"); layout.attn_sub_norm[l] = gO(fmt"blk.{l}.attn_sub_norm.weight")
    layout.attn_q[l] = gO(fmt"blk.{l}.attn_q.weight"); layout.attn_q_sc[l] = gsO(fmt"blk.{l}.attn_q.weight")
    layout.attn_k[l] = gO(fmt"blk.{l}.attn_k.weight"); layout.attn_k_sc[l] = gsO(fmt"blk.{l}.attn_k.weight")
    layout.attn_v[l] = gO(fmt"blk.{l}.attn_v.weight"); layout.attn_v_sc[l] = gsO(fmt"blk.{l}.attn_v.weight")
    layout.attn_out[l] = gO(fmt"blk.{l}.attn_output.weight"); layout.attn_out_sc[l] = gsO(fmt"blk.{l}.attn_output.weight")
    layout.ffn_norm[l] = gO(fmt"blk.{l}.ffn_norm.weight"); layout.ffn_sub_norm[l] = gO(fmt"blk.{l}.ffn_sub_norm.weight")
    layout.ffn_gate[l] = gO(fmt"blk.{l}.ffn_gate.weight"); layout.ffn_gate_sc[l] = gsO(fmt"blk.{l}.ffn_gate.weight")
    layout.ffn_up[l] = gO(fmt"blk.{l}.ffn_up.weight"); layout.ffn_up_sc[l] = gsO(fmt"blk.{l}.ffn_up.weight")
    layout.ffn_down[l] = gO(fmt"blk.{l}.ffn_down.weight"); layout.ffn_down_sc[l] = gsO(fmt"blk.{l}.ffn_down.weight")

  const ARENA_BYTES = (147200 + 30 * 2 * 512 * 640) * 4
  var err: cl_int
  let bufAr = clCreateBuffer(g.ctx, CL_MEM_READ_WRITE, ARENA_BYTES.csize_t, nil, addr err); checkCl(err, "arena")
  let bufSt = clCreateBuffer(g.ctx, CL_MEM_READ_WRITE, sizeof(PersistentStateBN).csize_t, nil, addr err)
  let bufLy = clCreateBuffer(g.ctx, CL_MEM_READ_WRITE, sizeof(BitNetLayoutStruct).csize_t, nil, addr err)
  let bufIO = clCreateBuffer(g.ctx, CL_MEM_READ_WRITE, 4096, nil, addr err)
  checkCl(clEnqueueWriteBuffer(g.hq, bufLy, 1, 0, sizeof(BitNetLayoutStruct).csize_t, addr layout, 0, nil, nil), "w ly")

  let (prog, kPers) = buildProgramKernel(g, "GPU-LLM-011/kernels/f3_persistent_bitnet2b.cl", "persistent_bitnet2b_megakernel")
  let pToks = buildBitNetPromptTokens(prompt, bitnetTpl, meta, b2u)
  validatePromptLimits(pToks.len, maxNew, 512)

  proc execOnce(toks: seq[int32], mn: int32, useEos: bool): tuple[st: PersistentStateBN, gen: seq[int32], ms: float64] =
    validatePromptLimits(toks.len, mn, 512)
    var pt = toks
    checkCl(clEnqueueWriteBuffer(g.hq, bufIO, 1, 0, (pt.len*4).csize_t, addr pt[0], 0, nil, nil), "w pt")
    var st = PersistentStateBN(current_token: pt[0], token_position: 0, max_tokens: min(int32(pt.len)-1+mn, 512'i32), eos_token: if useEos: 128009'i32 else: -1'i32, eos_token2: if useEos: 128001'i32 else: -1'i32, prompt_len: int32(pt.len))
    checkCl(clEnqueueWriteBuffer(g.hq, bufSt, 1, 0, sizeof(st).csize_t, addr st, 0, nil, nil), "w st")
    checkCl(clSetKernelArg(kPers, 0, 8, addr bufSt), "0"); checkCl(clSetKernelArg(kPers, 1, 8, addr bufAr), "1")
    checkCl(clSetKernelArg(kPers, 2, 8, addr wBuf), "2"); checkCl(clSetKernelArg(kPers, 3, 8, addr bufLy), "3"); checkCl(clSetKernelArg(kPers, 4, 8, addr bufIO), "4")
    var gw: csize_t = (wgs * 128).csize_t; var lw: csize_t = 128
    checkCl(clFinish(g.hq), "sync")
    let t0 = getMonoTime()
    checkCl(clEnqueueNDRangeKernel(g.hq, kPers, 1, nil, addr gw, addr lw, 0, nil, nil), "exec")
    checkCl(clFinish(g.hq), "fin")
    let t1 = getMonoTime()
    checkCl(clEnqueueReadBuffer(g.hq, bufSt, 1, 0, sizeof(st).csize_t, addr st, 0, nil, nil), "r st")
    var ot = newSeq[int32](st.generated_count)
    if st.generated_count > 0: checkCl(clEnqueueReadBuffer(g.hq, bufIO, 1, 512*4, (st.generated_count*4).csize_t, addr ot[0], 0, nil, nil), "r tok")
    return (st, ot, float64((t1 - t0).inMicroseconds) / 1000.0)

  if bench:
    discard execOnce(@[128000'i32], 2, false)
    let b32 = execOnce(@[128000'i32], 32, false); let b64 = execOnce(@[128000'i32], 64, false)
    echo fmt"[BitNet-b1.58-2B I2_S | Persistent WGs={wgs} | 1 CPU Launch] 32-tok: {b32.ms:.2f} ms ({32000.0/b32.ms:.1f} tok/s) | 64-tok: {b64.ms:.2f} ms ({64000.0/b64.ms:.1f} tok/s)"
  let r = execOnce(pToks, maxNew, true)
  let txt = decodeTokens(r.gen, meta, u2b, false)
  echo fmt"[BitNet-b1.58-2B Persistent | 1 CPU Launch | WGs={wgs}] Prompt={pToks.len} Gen={r.gen.len} ({r.st.token_position} steps in {r.ms:.2f} ms = {float64(r.st.token_position)*1000.0/r.ms:.1f} step/s)"
  echo "Resposta: ", txt
  discard clReleaseKernel(kPers); discard clReleaseProgram(prog)
  discard clReleaseMemObject(bufIO); discard clReleaseMemObject(bufLy); discard clReleaseMemObject(bufSt); discard clReleaseMemObject(bufAr); discard clReleaseMemObject(wBuf)

proc runFalcon3(g: GpuCtx, mode: ExecMode, prompt: string, maxNew, wgs: int32, bench: bool) =
  let mp = "models/falcon3-7b-instruct.i2_s.gguf"
  let meta = loadGgufMeta(mp, 11, 11, -1)
  let b2u = buildB2U(); var u2b = initTable[string, uint8]()
  for b in 0..255: u2b[b2u[b]] = uint8(b)
  let wBuf = uploadWeights(g, mp, meta.fileSize)
  var layout: Falcon3LayoutStruct
  layout.off_embd = meta.dataOffset + meta.tensors["token_embd.weight"].offset
  layout.off_out_norm = meta.dataOffset + meta.tensors["output_norm.weight"].offset
  layout.off_lm_head = meta.dataOffset + meta.tensors["output.weight"].offset
  for l in 0 ..< 28:
    template gO(n: string): uint64 = meta.dataOffset + meta.tensors[n].offset
    template gsO(n: string): uint64 = meta.dataOffset + meta.tensors[n].offset + (meta.tensors[n].elems div 4)
    layout.attn_norm[l] = gO(fmt"blk.{l}.attn_norm.weight")
    layout.attn_q[l] = gO(fmt"blk.{l}.attn_q.weight"); layout.attn_q_sc[l] = gsO(fmt"blk.{l}.attn_q.weight")
    layout.attn_k[l] = gO(fmt"blk.{l}.attn_k.weight"); layout.attn_k_sc[l] = gsO(fmt"blk.{l}.attn_k.weight")
    layout.attn_v[l] = gO(fmt"blk.{l}.attn_v.weight"); layout.attn_v_sc[l] = gsO(fmt"blk.{l}.attn_v.weight")
    layout.attn_out[l] = gO(fmt"blk.{l}.attn_output.weight"); layout.attn_out_sc[l] = gsO(fmt"blk.{l}.attn_output.weight")
    layout.ffn_norm[l] = gO(fmt"blk.{l}.ffn_norm.weight")
    layout.ffn_gate[l] = gO(fmt"blk.{l}.ffn_gate.weight"); layout.ffn_gate_sc[l] = gsO(fmt"blk.{l}.ffn_gate.weight")
    layout.ffn_up[l] = gO(fmt"blk.{l}.ffn_up.weight"); layout.ffn_up_sc[l] = gsO(fmt"blk.{l}.ffn_up.weight")
    layout.ffn_down[l] = gO(fmt"blk.{l}.ffn_down.weight"); layout.ffn_down_sc[l] = gsO(fmt"blk.{l}.ffn_down.weight")

  const ARENA_BYTES = (174600 + 28 * 2 * 512 * 1024) * 4
  var err: cl_int
  let bufAr = clCreateBuffer(g.ctx, CL_MEM_READ_WRITE, ARENA_BYTES.csize_t, nil, addr err); checkCl(err, "arena")
  let bufLy = clCreateBuffer(g.ctx, CL_MEM_READ_WRITE, sizeof(Falcon3LayoutStruct).csize_t, nil, addr err)
  let bufIO = clCreateBuffer(g.ctx, CL_MEM_READ_WRITE, 4096, nil, addr err)
  checkCl(clEnqueueWriteBuffer(g.hq, bufLy, 1, 0, sizeof(Falcon3LayoutStruct).csize_t, addr layout, 0, nil, nil), "w ly")

  let pToks = bpeEncode(fmt"<|system|>\nYou are a helpful AI assistant. Give clear and concise answers.\n<|user|>\n{prompt}\n<|assistant|>\n", meta, b2u)
  validatePromptLimits(pToks.len, maxNew, 512)

  if mode == emPersistent:
    let (prog, kPers) = buildProgramKernel(g, "GPU-LLM-011/kernels/f3_persistent_falcon3.cl", "persistent_falcon3_megakernel")
    let bufSt = clCreateBuffer(g.ctx, CL_MEM_READ_WRITE, sizeof(PersistentStateF3).csize_t, nil, addr err)
    proc execOnce(toks: seq[int32], mn: int32, useEos: bool): tuple[st: PersistentStateF3, gen: seq[int32], ms: float64] =
      validatePromptLimits(toks.len, mn, 512)
      var pt = toks
      checkCl(clEnqueueWriteBuffer(g.hq, bufIO, 1, 0, (pt.len*4).csize_t, addr pt[0], 0, nil, nil), "w pt")
      var st = PersistentStateF3(current_token: pt[0], token_position: 0, max_tokens: min(int32(pt.len)-1+mn, 512'i32), eos_token: if useEos: 11'i32 else: -1'i32, prompt_len: int32(pt.len))
      checkCl(clEnqueueWriteBuffer(g.hq, bufSt, 1, 0, sizeof(st).csize_t, addr st, 0, nil, nil), "w st")
      checkCl(clSetKernelArg(kPers, 0, 8, addr bufSt), "0"); checkCl(clSetKernelArg(kPers, 1, 8, addr bufAr), "1")
      checkCl(clSetKernelArg(kPers, 2, 8, addr wBuf), "2"); checkCl(clSetKernelArg(kPers, 3, 8, addr bufLy), "3"); checkCl(clSetKernelArg(kPers, 4, 8, addr bufIO), "4")
      var gw: csize_t = (wgs * 128).csize_t; var lw: csize_t = 128
      checkCl(clFinish(g.hq), "sync")
      let t0 = getMonoTime()
      checkCl(clEnqueueNDRangeKernel(g.hq, kPers, 1, nil, addr gw, addr lw, 0, nil, nil), "exec")
      checkCl(clFinish(g.hq), "fin")
      let t1 = getMonoTime()
      checkCl(clEnqueueReadBuffer(g.hq, bufSt, 1, 0, sizeof(st).csize_t, addr st, 0, nil, nil), "r st")
      var ot = newSeq[int32](st.generated_count)
      if st.generated_count > 0: checkCl(clEnqueueReadBuffer(g.hq, bufIO, 1, 512*4, (st.generated_count*4).csize_t, addr ot[0], 0, nil, nil), "r tok")
      return (st, ot, float64((t1 - t0).inMicroseconds) / 1000.0)
    if bench:
      discard execOnce(@[2530'i32], 2, false)
      let b32 = execOnce(@[2530'i32], 32, false); let b64 = execOnce(@[2530'i32], 64, false)
      echo fmt"[Falcon3-7B I2_S | Persistent WGs={wgs} | 1 CPU Launch] 32-tok: {b32.ms:.2f} ms ({32000.0/b32.ms:.1f} tok/s) | 64-tok: {b64.ms:.2f} ms ({64000.0/b64.ms:.1f} tok/s)"
    let r = execOnce(pToks, maxNew, true)
    let txt = decodeTokens(r.gen, meta, u2b, false)
    echo fmt"[Falcon3-7B Persistent | 1 CPU Launch | WGs={wgs}] Prompt={pToks.len} Gen={r.gen.len} ({r.st.token_position} steps in {r.ms:.2f} ms = {float64(r.st.token_position)*1000.0/r.ms:.1f} step/s)"
    echo "Resposta: ", txt
    discard clReleaseMemObject(bufSt); discard clReleaseKernel(kPers); discard clReleaseProgram(prog)
  else:
    let (prog, kCtrl) = buildProgramKernel(g, "GPU-LLM-011/kernels/falcon3_f2_autonomous.cl", "gpu_autonomous_controller_f3")
    let bufSt = clCreateBuffer(g.ctx, CL_MEM_READ_WRITE, sizeof(DseStateF2).csize_t, nil, addr err)
    var pt = pToks
    checkCl(clEnqueueWriteBuffer(g.hq, bufIO, 1, 0, (pt.len*4).csize_t, addr pt[0], 0, nil, nil), "w pt")
    var st = DseStateF2(current_token: pt[0], token_position: 0, max_tokens: min(int32(pt.len)-1+maxNew, 512'i32), eos_token: 11'i32, prompt_len: int32(pt.len))
    checkCl(clEnqueueWriteBuffer(g.hq, bufSt, 1, 0, sizeof(st).csize_t, addr st, 0, nil, nil), "w st")
    checkCl(clSetKernelArg(kCtrl, 0, 8, addr bufSt), "0"); checkCl(clSetKernelArg(kCtrl, 1, 8, addr bufAr), "1")
    checkCl(clSetKernelArg(kCtrl, 2, 8, addr wBuf), "2"); checkCl(clSetKernelArg(kCtrl, 3, 8, addr bufLy), "3"); checkCl(clSetKernelArg(kCtrl, 4, 8, addr bufIO), "4")
    var g1: csize_t = 1; var l1: csize_t = 1
    let t0 = getMonoTime()
    checkCl(clEnqueueNDRangeKernel(g.hq, kCtrl, 1, nil, addr g1, addr l1, 0, nil, nil), "exec")
    checkCl(clFinish(g.hq), "fin")
    let t1 = getMonoTime()
    checkCl(clEnqueueReadBuffer(g.hq, bufSt, 1, 0, sizeof(st).csize_t, addr st, 0, nil, nil), "r st")
    var ot = newSeq[int32](st.generated_count)
    if st.generated_count > 0: checkCl(clEnqueueReadBuffer(g.hq, bufIO, 1, 512*4, (st.generated_count*4).csize_t, addr ot[0], 0, nil, nil), "r tok")
    let ms = float64((t1 - t0).inMicroseconds) / 1000.0
    let txt = decodeTokens(ot, meta, u2b, false)
    echo fmt"[Falcon3-7B DSE F2 | 1 CPU Launch] Prompt={pt.len} Gen={ot.len} ({st.token_position} steps in {ms:.2f} ms = {float64(st.token_position)*1000.0/ms:.1f} step/s) | DSE={st.dispatches_enqueued}"
    echo "Resposta: ", txt
    discard clReleaseMemObject(bufSt); discard clReleaseKernel(kCtrl); discard clReleaseProgram(prog)
  discard clReleaseMemObject(bufIO); discard clReleaseMemObject(bufLy); discard clReleaseMemObject(bufAr); discard clReleaseMemObject(wBuf)

proc showSiliconAndBitsStudy() =
  let studyPath = "GPU-LLM-011/metrics/rx6600_silicon_bits_study.json"
  if not fileExists(studyPath):
    stderr.writeLine "[FAIL-CLOSED] Artefato nao encontrado: ", studyPath
    quit(1)
  let j = parseJson(readFile(studyPath))
  let devName = j["device"].getStr()
  let matName = j["matrix"].getStr()
  echo "=== RX 6600 (gfx1032) Silicon Audit & 7-Format Bit-Width Study ==="
  echo fmt"  Device: {devName} | Matrix: {matName}"
  echo "  Format           | bpw   | VRAM MB | Silicon us |   BW GB/s |  GW/s | CosineSim"
  for item in j["results"]:
    let fName = item["format"].getStr()
    let bpw = item["bits_per_weight"].getFloat()
    let vramMb = item["vram_mb"].getFloat()
    let silUs = item["silicon_us"].getFloat()
    let bwGbs = item["bandwidth_gbs"].getFloat()
    let gws = item["gweights_per_sec"].getFloat()
    let cosSim = item["cosine_sim"].getFloat()
    echo fmt"  {fName:<16} | {bpw:>5.2f} | {vramMb:>7.2f} | {silUs:>10.1f} | {bwGbs:>9.1f} | {gws:>5.1f} | {cosSim:.6f}"

proc main() =
  var model = mkFalcon3
  var mode = emPersistent
  var prompt = "Explain in two short sentences how a GPU works."
  var maxTokens = 64'i32
  var wgs = -1'i32
  var bench = false
  var studyBits = false
  var bitnetTpl = "user"

  for arg in commandLineParams():
    if arg == "--help" or arg == "-h":
      echo "Uso: gpu_master --model:<tinyllama|bitnet|falcon3> --mode:<persistent|dse> --prompt:\"...\" --max-tokens:64 --wgs:auto --bitnet-tpl:<user|human|llama3|raw> --bench --study-bits"
      quit(0)
    elif arg.startsWith("--model:"):
      let v = arg[8 .. ^1].toLowerAscii()
      case v
      of "tinyllama": model = mkTinyLlama
      of "bitnet": model = mkBitNet
      of "falcon3": model = mkFalcon3
      else: stderr.writeLine "[FAIL-CLOSED] Modelo desconhecido: ", v; quit(1)
    elif arg.startsWith("--mode:"):
      let v = arg[7 .. ^1].toLowerAscii()
      case v
      of "persistent": mode = emPersistent
      of "dse": mode = emDse
      else: stderr.writeLine "[FAIL-CLOSED] Modo desconhecido: ", v; quit(1)
    elif arg.startsWith("--prompt:"): prompt = arg[9 .. ^1]
    elif arg.startsWith("--max-tokens:"): maxTokens = int32(parseInt(arg[13 .. ^1]))
    elif arg.startsWith("--wgs:"): wgs = int32(parseInt(arg[6 .. ^1]))
    elif arg.startsWith("--bitnet-tpl:"): bitnetTpl = arg[13 .. ^1].toLowerAscii()
    elif arg == "--bench": bench = true
    elif arg == "--study-bits": studyBits = true
    else: stderr.writeLine "[FAIL-CLOSED] Flag desconhecida: ", arg; quit(1)

  if studyBits:
    showSiliconAndBitsStudy()
    if not bench: quit(0)

  if wgs <= 0:
    wgs = if model == mkTinyLlama: 56'i32 else: 84'i32

  let g = initRx6600(mode == emDse)
  case model
  of mkTinyLlama: runTinyLlama(g, mode, prompt, maxTokens, wgs, bench)
  of mkBitNet:    runBitNet2B(g, mode, prompt, maxTokens, wgs, bench, bitnetTpl)
  of mkFalcon3:   runFalcon3(g, mode, prompt, maxTokens, wgs, bench)
  if g.dq != nil: discard clReleaseCommandQueue(g.dq)
  discard clReleaseCommandQueue(g.hq)
  discard clReleaseContext(g.ctx)

main()
