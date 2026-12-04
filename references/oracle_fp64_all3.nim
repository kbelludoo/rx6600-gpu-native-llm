import "../GPU-LLM-011/tests/opencl_f_wrapper"
import std/[streams, strformat, os, tables, strutils, math, algorithm, memfiles, cpuinfo]

# External Oracle #2: Independent Pure-CPU IEEE-754 float64 GGUF Reference Evaluator
# Zero OpenCL code shared with GPU kernels; zero Q8_0 activation quantization.
# Tests ALL 3 models (TinyLlama-1.1B Q8_0, BitNet-b1.58-2B I2_S, Falcon3-7B I2_S)
# against RX 6600 F3 Persistent Cooperative Megakernels at pos = 0, 15, and >=140 (>128).
# Pre-registered thresholds (references/ORACLE_THRESHOLDS.md):
#   top-1 match = 100%, top-5 overlap = 5/5, Pearson r >= 0.99999, L_inf < 5e-3.

type
  ModelSpec = object
    name, ggufPath, clPath, clKernel: string
    isQ8, hasSubNorm, useRelu2, tiedLmHead: bool
    dim, hiddenDim, numHeads, numKvHeads, headDim, kvDim, vocabSize, numLayers: int
    offLogits, arenaFloats, wgs: int
    rmsEps, ropeBase: float64
    bosTok: int32

  GgufInfo = object
    tensors: Table[string, tuple[offset, elems: uint64, ttype: uint32]]
    dataOffset, fileSize: uint64

  PersistentStateF3 = object
    current_token, token_position, max_tokens, eos_token, generation_finished: int32
    prompt_len, generated_count, total_engine_dispatches: int32
    bar_count, bar_sense, timed_out, reserved: int32

  PersistentStateBN = object
    current_token, token_position, max_tokens, eos_token, eos_token2: int32
    generation_finished, prompt_len, generated_count, total_engine_dispatches: int32
    bar_count, bar_sense, timed_out: int32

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

proc loadGgufInfo(path: string): GgufInfo =
  var s = openFileStream(path, fmRead)
  doAssert s.readStr(4) == "GGUF"
  discard s.readUint32()
  let nt = s.readUint64(); let nkv = s.readUint64()
  result.tensors = initTable[string, tuple[offset, elems: uint64, ttype: uint32]]()
  for _ in 0 ..< int(nkv):
    discard readStr(s); skipVal(s, s.readUint32())
  for _ in 0 ..< int(nt):
    let nm = readStr(s); let nd = s.readUint32(); var el = 1'u64
    for _ in 0 ..< int(nd): el *= s.readUint64()
    let tt = s.readUint32()
    result.tensors[nm] = (s.readUint64(), el, tt)
  result.dataOffset = ((uint64(s.getPosition()) + 31'u64) div 32'u64) * 32'u64
  result.fileSize = uint64(getFileSize(path))
  s.close()

proc fp16ToF64(h: uint16): float64 {.inline.} =
  let sign = uint32(h and 0x8000'u16) shl 16
  var exp = int32((h and 0x7C00'u16) shr 10)
  var mant = uint32(h and 0x03FF'u16)
  var bits: uint32
  if exp == 0:
    if mant == 0: bits = sign
    else:
      while (mant and 0x0400'u32) == 0:
        mant = mant shl 1; dec exp
      inc exp
      mant = mant and (not 0x0400'u32)
      bits = sign or (uint32(exp + 112) shl 23) or (mant shl 13)
  elif exp == 31:
    bits = sign or 0x7F800000'u32 or (mant shl 13)
  else:
    bits = sign or (uint32(exp + 112) shl 23) or (mant shl 13)
  result = float64(cast[float32](bits))

type
  MatTask = object
    kind: int # 0=Q8_0, 1=I2_S, 2=F16
    wPtr: ptr UncheckedArray[uint8]
    scaleVal: float64
    xFlat: ptr UncheckedArray[float64] # [seqLen * inDim]
    outFlat: ptr UncheckedArray[float64] # [seqLen * outDim]
    seqLen, inDim, rowStart, rowEnd: int

proc matWorker(t: MatTask) {.thread.} =
  let P = t.seqLen
  let K = t.inDim
  let outD = 0 # indexed by outFlat[p * outStride + r], Wait: pass outStride = outDim via caller!
  discard outD

type
  MatJob = object
    kind: int # 0=Q8_0, 1=I2_S, 2=F16
    wPtr: ptr UncheckedArray[uint8]
    scaleVal: float64
    xFlat: ptr UncheckedArray[float64]   # p * K + k
    outFlat: ptr UncheckedArray[float64] # p * outStride + row
    seqLen, inDim, outStride, rowStart, rowEnd: int

proc runMatJob(j: MatJob) {.thread.} =
  let P = j.seqLen
  let K = j.inDim
  let O = j.outStride
  case j.kind
  of 0: # Q8_0: blocks of 32 weights = 34 bytes (2B f16 d, 32 int8 q)
    let blocks = K shr 5
    let rowBytes = blocks * 34
    for r in j.rowStart ..< j.rowEnd:
      let rp = cast[ptr UncheckedArray[uint8]](cast[uint](j.wPtr) + uint(r * rowBytes))
      for p in 0 ..< P: j.outFlat[p * O + r] = 0.0
      for b in 0 ..< blocks:
        let bp = cast[ptr UncheckedArray[uint8]](cast[uint](rp) + uint(b * 34))
        let d = fp16ToF64(uint16(bp[0]) or (uint16(bp[1]) shl 8))
        let xb = b shl 5
        for p in 0 ..< P:
          var bsum = 0.0
          let xp = cast[ptr UncheckedArray[float64]](addr j.xFlat[p * K + xb])
          for i in 0 ..< 32:
            bsum += float64(cast[int8](bp[2 + i])) * xp[i]
          j.outFlat[p * O + r] += d * bsum
  of 1: # I2_S: blocks of 128 weights = 32 bytes, global w_sc
    let blocks = K shr 7
    let rowBytes = blocks * 32
    let sc = j.scaleVal
    for r in j.rowStart ..< j.rowEnd:
      let rp = cast[ptr UncheckedArray[uint8]](cast[uint](j.wPtr) + uint(r * rowBytes))
      for p in 0 ..< P: j.outFlat[p * O + r] = 0.0
      for b in 0 ..< blocks:
        let bp = cast[ptr UncheckedArray[uint8]](cast[uint](rp) + uint(b * 32))
        let xb = b shl 7
        for gp in 0 ..< 32:
          let byteVal = bp[gp]
          let w0 = int((byteVal shr 6) and 3'u8) - 1
          let w1 = int((byteVal shr 4) and 3'u8) - 1
          let w2 = int((byteVal shr 2) and 3'u8) - 1
          let w3 = int(byteVal and 3'u8) - 1
          let i0 = xb + gp
          let i1 = xb + 32 + gp
          let i2 = xb + 64 + gp
          let i3 = xb + 96 + gp
          if P == 1:
            var s = 0.0
            if w0 == 1: s += j.xFlat[i0] elif w0 == -1: s -= j.xFlat[i0]
            if w1 == 1: s += j.xFlat[i1] elif w1 == -1: s -= j.xFlat[i1]
            if w2 == 1: s += j.xFlat[i2] elif w2 == -1: s -= j.xFlat[i2]
            if w3 == 1: s += j.xFlat[i3] elif w3 == -1: s -= j.xFlat[i3]
            j.outFlat[r] += s
          else:
            for p in 0 ..< P:
              let xp = p * K
              var s = 0.0
              if w0 == 1: s += j.xFlat[xp + i0] elif w0 == -1: s -= j.xFlat[xp + i0]
              if w1 == 1: s += j.xFlat[xp + i1] elif w1 == -1: s -= j.xFlat[xp + i1]
              if w2 == 1: s += j.xFlat[xp + i2] elif w2 == -1: s -= j.xFlat[xp + i2]
              if w3 == 1: s += j.xFlat[xp + i3] elif w3 == -1: s -= j.xFlat[xp + i3]
              j.outFlat[p * O + r] += s
      for p in 0 ..< P: j.outFlat[p * O + r] *= sc
  of 2: # F16 row-major [outDim x inDim]
    for r in j.rowStart ..< j.rowEnd:
      let rp = cast[ptr UncheckedArray[uint16]](cast[uint](j.wPtr) + uint(r * K * 2))
      for p in 0 ..< P:
        var s = 0.0
        let xp = cast[ptr UncheckedArray[float64]](addr j.xFlat[p * K])
        for k in 0 ..< K:
          s += fp16ToF64(rp[k]) * xp[k]
        j.outFlat[p * O + r] = s
  else: discard

proc matmulParallel(kind: int, wPtr: pointer, scaleVal: float64,
                    xFlat: var seq[float64], outFlat: var seq[float64],
                    seqLen, inDim, outDim: int) =
  let nThreads = min(max(1, countProcessors()), outDim)
  if nThreads == 1 or (seqLen * outDim < 256):
    runMatJob(MatJob(kind: kind, wPtr: cast[ptr UncheckedArray[uint8]](wPtr), scaleVal: scaleVal,
                     xFlat: cast[ptr UncheckedArray[float64]](addr xFlat[0]),
                     outFlat: cast[ptr UncheckedArray[float64]](addr outFlat[0]),
                     seqLen: seqLen, inDim: inDim, outStride: outDim, rowStart: 0, rowEnd: outDim))
    return
  var ths = newSeq[Thread[MatJob]](nThreads)
  let chunk = (outDim + nThreads - 1) div nThreads
  var active = 0
  for t in 0 ..< nThreads:
    let rs = t * chunk
    let re = min(outDim, rs + chunk)
    if rs >= re: break
    createThread(ths[t], runMatJob, MatJob(
      kind: kind, wPtr: cast[ptr UncheckedArray[uint8]](wPtr), scaleVal: scaleVal,
      xFlat: cast[ptr UncheckedArray[float64]](addr xFlat[0]),
      outFlat: cast[ptr UncheckedArray[float64]](addr outFlat[0]),
      seqLen: seqLen, inDim: inDim, outStride: outDim, rowStart: rs, rowEnd: re))
    active.inc
  for t in 0 ..< active: joinThread(ths[t])

proc rmsNormBatch(xFlat: seq[float64], outFlat: var seq[float64], wPtr: ptr UncheckedArray[float32],
                  seqLen, dim: int, eps: float64) =
  for p in 0 ..< seqLen:
    var sq = 0.0
    let base = p * dim
    for i in 0 ..< dim:
      let v = xFlat[base + i]
      sq += v * v
    let sc = 1.0 / sqrt((sq / float64(dim)) + eps)
    for i in 0 ..< dim:
      outFlat[base + i] = (xFlat[base + i] * sc) * float64(wPtr[i])

proc evalFp64LogitsAtPositions(spec: ModelSpec, gi: GgufInfo, basePtr: uint,
                              seqTokens: seq[int32], queryPositions: seq[int]): seq[seq[float64]] =
  let P = seqTokens.len
  let D = spec.dim
  let H = spec.hiddenDim
  let KV = spec.kvDim
  let NH = spec.numHeads
  let NKV = spec.numKvHeads
  let HD = spec.headDim
  let G = NH div NKV

  template tPtr(name: string): pointer =
    cast[pointer](basePtr + uint(gi.dataOffset + gi.tensors[name].offset))
  template tScale(name: string): float64 =
    float64(cast[ptr float32](basePtr + uint(gi.dataOffset + gi.tensors[name].offset + (gi.tensors[name].elems div 4)))[])

  var x = newSeq[float64](P * D)
  let embPtr = cast[ptr UncheckedArray[uint8]](tPtr("token_embd.weight"))
  for p, tok in seqTokens:
    if spec.isQ8:
      let blocks = D shr 5
      let rowBase = uint(tok) * uint(blocks * 34)
      for d in 0 ..< D:
        let b = d shr 5; let idx = d and 31
        let bp = cast[ptr UncheckedArray[uint8]](cast[uint](embPtr) + rowBase + uint(b * 34))
        let sc = fp16ToF64(uint16(bp[0]) or (uint16(bp[1]) shl 8))
        x[p * D + d] = float64(cast[int8](bp[2 + idx])) * sc
    else:
      let ep = cast[ptr UncheckedArray[uint16]](cast[uint](embPtr) + uint(tok) * uint(D * 2))
      for d in 0 ..< D:
        x[p * D + d] = fp16ToF64(ep[d])

  var nx = newSeq[float64](P * D)
  var q = newSeq[float64](P * D)
  var k = newSeq[float64](P * KV)
  var v = newSeq[float64](P * KV)
  var att = newSeq[float64](P * D)
  var attnOut = newSeq[float64](P * D)
  var gate = newSeq[float64](P * H)
  var up = newSeq[float64](P * H)
  var ffnDown = newSeq[float64](P * D)

  # Precompute RoPE cos/sin table
  var cosTbl = newSeq[float64](P * (HD div 2))
  var sinTbl = newSeq[float64](P * (HD div 2))
  for p in 0 ..< P:
    for pair in 0 ..< (HD div 2):
      let i = pair * 2
      let freq = pow(spec.ropeBase, -float64(i) / float64(HD))
      let th = float64(p) * freq
      cosTbl[p * (HD div 2) + pair] = cos(th)
      sinTbl[p * (HD div 2) + pair] = sin(th)

  let mKind = if spec.isQ8: 0 else: 1
  let attnScale = 1.0 / sqrt(float64(HD))

  for l in 0 ..< spec.numLayers:
    let anW = cast[ptr UncheckedArray[float32]](tPtr(fmt"blk.{l}.attn_norm.weight"))
    rmsNormBatch(x, nx, anW, P, D, spec.rmsEps)

    let scQ = if spec.isQ8: 1.0 else: tScale(fmt"blk.{l}.attn_q.weight")
    let scK = if spec.isQ8: 1.0 else: tScale(fmt"blk.{l}.attn_k.weight")
    let scV = if spec.isQ8: 1.0 else: tScale(fmt"blk.{l}.attn_v.weight")
    matmulParallel(mKind, tPtr(fmt"blk.{l}.attn_q.weight"), scQ, nx, q, P, D, D)
    matmulParallel(mKind, tPtr(fmt"blk.{l}.attn_k.weight"), scK, nx, k, P, D, KV)
    matmulParallel(mKind, tPtr(fmt"blk.{l}.attn_v.weight"), scV, nx, v, P, D, KV)

    # Consecutive RoPE
    for p in 0 ..< P:
      for h in 0 ..< NH:
        let qo = p * D + h * HD
        for pair in 0 ..< (HD div 2):
          let i = pair * 2
          let c = cosTbl[p * (HD div 2) + pair]
          let s = sinTbl[p * (HD div 2) + pair]
          let v0 = q[qo + i]; let v1 = q[qo + i + 1]
          q[qo + i] = v0 * c - v1 * s
          q[qo + i + 1] = v0 * s + v1 * c
      for h in 0 ..< NKV:
        let ko = p * KV + h * HD
        for pair in 0 ..< (HD div 2):
          let i = pair * 2
          let c = cosTbl[p * (HD div 2) + pair]
          let s = sinTbl[p * (HD div 2) + pair]
          let k0 = k[ko + i]; let k1 = k[ko + i + 1]
          k[ko + i] = k0 * c - k1 * s
          k[ko + i + 1] = k0 * s + k1 * c

    # Causal GQA Attention
    for p in 0 ..< P:
      var scores = newSeq[float64](p + 1)
      for hq in 0 ..< NH:
        let hkv = hq div G
        let qOff = p * D + hq * HD
        let kvOff = hkv * HD
        var maxS = -1e30
        for t in 0 .. p:
          var dot = 0.0
          let kOff = t * KV + kvOff
          for i in 0 ..< HD: dot += q[qOff + i] * k[kOff + i]
          scores[t] = dot * attnScale
          if scores[t] > maxS: maxS = scores[t]
        var sumE = 0.0
        for t in 0 .. p:
          scores[t] = exp(scores[t] - maxS)
          sumE += scores[t]
        let invE = 1.0 / sumE
        for i in 0 ..< HD:
          var acc = 0.0
          for t in 0 .. p:
            acc += (scores[t] * invE) * v[t * KV + kvOff + i]
          att[p * D + hq * HD + i] = acc

    if spec.hasSubNorm:
      let asn = cast[ptr UncheckedArray[float32]](tPtr(fmt"blk.{l}.attn_sub_norm.weight"))
      rmsNormBatch(att, att, asn, P, D, spec.rmsEps)

    let scO = if spec.isQ8: 1.0 else: tScale(fmt"blk.{l}.attn_output.weight")
    matmulParallel(mKind, tPtr(fmt"blk.{l}.attn_output.weight"), scO, att, attnOut, P, D, D)
    for i in 0 ..< (P * D): x[i] += attnOut[i]

    let fnW = cast[ptr UncheckedArray[float32]](tPtr(fmt"blk.{l}.ffn_norm.weight"))
    rmsNormBatch(x, nx, fnW, P, D, spec.rmsEps)
    let scG = if spec.isQ8: 1.0 else: tScale(fmt"blk.{l}.ffn_gate.weight")
    let scU = if spec.isQ8: 1.0 else: tScale(fmt"blk.{l}.ffn_up.weight")
    matmulParallel(mKind, tPtr(fmt"blk.{l}.ffn_gate.weight"), scG, nx, gate, P, D, H)
    matmulParallel(mKind, tPtr(fmt"blk.{l}.ffn_up.weight"), scU, nx, up, P, D, H)

    for i in 0 ..< (P * H):
      let g = gate[i]; let u = up[i]
      if spec.useRelu2:
        let r = if g > 0.0: g else: 0.0
        gate[i] = (r * r) * u
      else:
        gate[i] = (g / (1.0 + exp(-g))) * u

    if spec.hasSubNorm:
      let fsn = cast[ptr UncheckedArray[float32]](tPtr(fmt"blk.{l}.ffn_sub_norm.weight"))
      rmsNormBatch(gate, gate, fsn, P, H, spec.rmsEps)

    let scD = if spec.isQ8: 1.0 else: tScale(fmt"blk.{l}.ffn_down.weight")
    matmulParallel(mKind, tPtr(fmt"blk.{l}.ffn_down.weight"), scD, gate, ffnDown, P, H, D)
    for i in 0 ..< (P * D): x[i] += ffnDown[i]

  # Final norm + LM head ONLY at queryPositions!
  let QN = queryPositions.len
  var xQ = newSeq[float64](QN * D)
  for qi, qp in queryPositions:
    for d in 0 ..< D: xQ[qi * D + d] = x[qp * D + d]
  let onW = cast[ptr UncheckedArray[float32]](tPtr("output_norm.weight"))
  var nxQ = newSeq[float64](QN * D)
  rmsNormBatch(xQ, nxQ, onW, QN, D, spec.rmsEps)

  var flatLogits = newSeq[float64](QN * spec.vocabSize)
  let lmKind = if spec.isQ8: 0 else: 2
  let lmName = if spec.tiedLmHead: "token_embd.weight" else: "output.weight"
  matmulParallel(lmKind, tPtr(lmName), 1.0, nxQ, flatLogits, QN, D, spec.vocabSize)

  result = newSeq[seq[float64]](QN)
  for qi in 0 ..< QN:
    result[qi] = flatLogits[qi * spec.vocabSize ..< (qi + 1) * spec.vocabSize]

proc checkCl(err: cl_int, msg: string) =
  if err != CL_SUCCESS:
    stderr.writeLine "[FAIL-CLOSED] ", msg, " err=", err
    quit(1)

proc gpuEvalLogits(spec: ModelSpec, gi: GgufInfo, ctxCl: cl_context, hq: cl_command_queue, dev: cl_device_id,
                   seqTokens: seq[int32]): seq[float32] =
  var err: cl_int
  let wBuf = clCreateBuffer(ctxCl, CL_MEM_READ_WRITE, gi.fileSize.csize_t, nil, addr err); checkCl(err, "wbuf")
  var fs = openFileStream(spec.ggufPath, fmRead)
  var fbuf = newSeq[uint8](64 * 1024 * 1024); var up = 0'u64
  while up < gi.fileSize:
    let br = fs.readData(addr fbuf[0], min(fbuf.len, int(gi.fileSize - up)))
    if br <= 0: break
    checkCl(clEnqueueWriteBuffer(hq, wBuf, 1, up.csize_t, br.csize_t, addr fbuf[0], 0, nil, nil), "up")
    up += uint64(br)
  fs.close(); checkCl(clFinish(hq), "up fin")

  let kSrc = readFile(spec.clPath)
  var cSrc = cstring(kSrc); var cLen = kSrc.len.csize_t
  let prog = clCreateProgramWithSource(ctxCl, 1, cast[cstringArray](addr cSrc), addr cLen, addr err); checkCl(err, "prog")
  checkCl(clBuildProgram(prog, 1, addr dev, "-cl-std=CL2.0", nil, nil), "build")
  let kern = clCreateKernel(prog, cstring(spec.clKernel), addr err); checkCl(err, "kern")

  let bufAr = clCreateBuffer(ctxCl, CL_MEM_READ_WRITE, (spec.arenaFloats * 4).csize_t, nil, addr err); checkCl(err, "arena")
  let bufIO = clCreateBuffer(ctxCl, CL_MEM_READ_WRITE, 4096, nil, addr err); checkCl(err, "io")
  var zeros = newSeq[float32](spec.offLogits + spec.vocabSize + 256)
  checkCl(clEnqueueWriteBuffer(hq, bufAr, 1, 0, (zeros.len * 4).csize_t, addr zeros[0], 0, nil, nil), "clr")
  var pt = seqTokens
  checkCl(clEnqueueWriteBuffer(hq, bufIO, 1, 0, (pt.len * 4).csize_t, addr pt[0], 0, nil, nil), "w pt")

  var bufLy, bufSt: cl_mem
  if spec.name == "TinyLlama-1.1B Q8_0":
    var ly: TinyLayoutStruct
    ly.off_embd = gi.dataOffset + gi.tensors["token_embd.weight"].offset
    ly.off_out_norm = gi.dataOffset + gi.tensors["output_norm.weight"].offset
    ly.off_lm_head = gi.dataOffset + gi.tensors["output.weight"].offset
    for l in 0 ..< 22:
      ly.attn_norm[l] = gi.dataOffset + gi.tensors[fmt"blk.{l}.attn_norm.weight"].offset
      ly.attn_q[l] = gi.dataOffset + gi.tensors[fmt"blk.{l}.attn_q.weight"].offset
      ly.attn_k[l] = gi.dataOffset + gi.tensors[fmt"blk.{l}.attn_k.weight"].offset
      ly.attn_v[l] = gi.dataOffset + gi.tensors[fmt"blk.{l}.attn_v.weight"].offset
      ly.attn_out[l] = gi.dataOffset + gi.tensors[fmt"blk.{l}.attn_output.weight"].offset
      ly.ffn_norm[l] = gi.dataOffset + gi.tensors[fmt"blk.{l}.ffn_norm.weight"].offset
      ly.ffn_gate[l] = gi.dataOffset + gi.tensors[fmt"blk.{l}.ffn_gate.weight"].offset
      ly.ffn_up[l] = gi.dataOffset + gi.tensors[fmt"blk.{l}.ffn_up.weight"].offset
      ly.ffn_down[l] = gi.dataOffset + gi.tensors[fmt"blk.{l}.ffn_down.weight"].offset
    bufLy = clCreateBuffer(ctxCl, CL_MEM_READ_WRITE, sizeof(ly).csize_t, nil, addr err)
    checkCl(clEnqueueWriteBuffer(hq, bufLy, 1, 0, sizeof(ly).csize_t, addr ly, 0, nil, nil), "w ly")
    var st = PersistentStateF3(current_token: pt[0], token_position: 0, max_tokens: int32(pt.len), eos_token: -1, prompt_len: int32(pt.len))
    bufSt = clCreateBuffer(ctxCl, CL_MEM_READ_WRITE, sizeof(st).csize_t, nil, addr err)
    checkCl(clEnqueueWriteBuffer(hq, bufSt, 1, 0, sizeof(st).csize_t, addr st, 0, nil, nil), "w st")
  elif spec.name == "BitNet-b1.58-2B I2_S":
    var ly: BitNetLayoutStruct
    ly.off_embd = gi.dataOffset + gi.tensors["token_embd.weight"].offset
    ly.off_out_norm = gi.dataOffset + gi.tensors["output_norm.weight"].offset
    for l in 0 ..< 30:
      template gO(n: string): uint64 = gi.dataOffset + gi.tensors[n].offset
      template gsO(n: string): uint64 = gi.dataOffset + gi.tensors[n].offset + (gi.tensors[n].elems div 4)
      ly.attn_norm[l] = gO(fmt"blk.{l}.attn_norm.weight"); ly.attn_sub_norm[l] = gO(fmt"blk.{l}.attn_sub_norm.weight")
      ly.attn_q[l] = gO(fmt"blk.{l}.attn_q.weight"); ly.attn_q_sc[l] = gsO(fmt"blk.{l}.attn_q.weight")
      ly.attn_k[l] = gO(fmt"blk.{l}.attn_k.weight"); ly.attn_k_sc[l] = gsO(fmt"blk.{l}.attn_k.weight")
      ly.attn_v[l] = gO(fmt"blk.{l}.attn_v.weight"); ly.attn_v_sc[l] = gsO(fmt"blk.{l}.attn_v.weight")
      ly.attn_out[l] = gO(fmt"blk.{l}.attn_output.weight"); ly.attn_out_sc[l] = gsO(fmt"blk.{l}.attn_output.weight")
      ly.ffn_norm[l] = gO(fmt"blk.{l}.ffn_norm.weight"); ly.ffn_sub_norm[l] = gO(fmt"blk.{l}.ffn_sub_norm.weight")
      ly.ffn_gate[l] = gO(fmt"blk.{l}.ffn_gate.weight"); ly.ffn_gate_sc[l] = gsO(fmt"blk.{l}.ffn_gate.weight")
      ly.ffn_up[l] = gO(fmt"blk.{l}.ffn_up.weight"); ly.ffn_up_sc[l] = gsO(fmt"blk.{l}.ffn_up.weight")
      ly.ffn_down[l] = gO(fmt"blk.{l}.ffn_down.weight"); ly.ffn_down_sc[l] = gsO(fmt"blk.{l}.ffn_down.weight")
    bufLy = clCreateBuffer(ctxCl, CL_MEM_READ_WRITE, sizeof(ly).csize_t, nil, addr err)
    checkCl(clEnqueueWriteBuffer(hq, bufLy, 1, 0, sizeof(ly).csize_t, addr ly, 0, nil, nil), "w ly")
    var st = PersistentStateBN(current_token: pt[0], token_position: 0, max_tokens: int32(pt.len), eos_token: -1, eos_token2: -1, prompt_len: int32(pt.len))
    bufSt = clCreateBuffer(ctxCl, CL_MEM_READ_WRITE, sizeof(st).csize_t, nil, addr err)
    checkCl(clEnqueueWriteBuffer(hq, bufSt, 1, 0, sizeof(st).csize_t, addr st, 0, nil, nil), "w st")
  else:
    var ly: Falcon3LayoutStruct
    ly.off_embd = gi.dataOffset + gi.tensors["token_embd.weight"].offset
    ly.off_out_norm = gi.dataOffset + gi.tensors["output_norm.weight"].offset
    ly.off_lm_head = gi.dataOffset + gi.tensors["output.weight"].offset
    for l in 0 ..< 28:
      template gO(n: string): uint64 = gi.dataOffset + gi.tensors[n].offset
      template gsO(n: string): uint64 = gi.dataOffset + gi.tensors[n].offset + (gi.tensors[n].elems div 4)
      ly.attn_norm[l] = gO(fmt"blk.{l}.attn_norm.weight")
      ly.attn_q[l] = gO(fmt"blk.{l}.attn_q.weight"); ly.attn_q_sc[l] = gsO(fmt"blk.{l}.attn_q.weight")
      ly.attn_k[l] = gO(fmt"blk.{l}.attn_k.weight"); ly.attn_k_sc[l] = gsO(fmt"blk.{l}.attn_k.weight")
      ly.attn_v[l] = gO(fmt"blk.{l}.attn_v.weight"); ly.attn_v_sc[l] = gsO(fmt"blk.{l}.attn_v.weight")
      ly.attn_out[l] = gO(fmt"blk.{l}.attn_output.weight"); ly.attn_out_sc[l] = gsO(fmt"blk.{l}.attn_output.weight")
      ly.ffn_norm[l] = gO(fmt"blk.{l}.ffn_norm.weight")
      ly.ffn_gate[l] = gO(fmt"blk.{l}.ffn_gate.weight"); ly.ffn_gate_sc[l] = gsO(fmt"blk.{l}.ffn_gate.weight")
      ly.ffn_up[l] = gO(fmt"blk.{l}.ffn_up.weight"); ly.ffn_up_sc[l] = gsO(fmt"blk.{l}.ffn_up.weight")
      ly.ffn_down[l] = gO(fmt"blk.{l}.ffn_down.weight"); ly.ffn_down_sc[l] = gsO(fmt"blk.{l}.ffn_down.weight")
    bufLy = clCreateBuffer(ctxCl, CL_MEM_READ_WRITE, sizeof(ly).csize_t, nil, addr err)
    checkCl(clEnqueueWriteBuffer(hq, bufLy, 1, 0, sizeof(ly).csize_t, addr ly, 0, nil, nil), "w ly")
    var st = PersistentStateF3(current_token: pt[0], token_position: 0, max_tokens: int32(pt.len), eos_token: -1, prompt_len: int32(pt.len))
    bufSt = clCreateBuffer(ctxCl, CL_MEM_READ_WRITE, sizeof(st).csize_t, nil, addr err)
    checkCl(clEnqueueWriteBuffer(hq, bufSt, 1, 0, sizeof(st).csize_t, addr st, 0, nil, nil), "w st")

  checkCl(clSetKernelArg(kern, 0, 8, addr bufSt), "0")
  checkCl(clSetKernelArg(kern, 1, 8, addr bufAr), "1")
  checkCl(clSetKernelArg(kern, 2, 8, addr wBuf), "2")
  checkCl(clSetKernelArg(kern, 3, 8, addr bufLy), "3")
  checkCl(clSetKernelArg(kern, 4, 8, addr bufIO), "4")
  var gw: csize_t = (spec.wgs * 128).csize_t; var lw: csize_t = 128
  checkCl(clEnqueueNDRangeKernel(hq, kern, 1, nil, addr gw, addr lw, 0, nil, nil), "exec")
  checkCl(clFinish(hq), "fin")

  result = newSeq[float32](spec.vocabSize)
  checkCl(clEnqueueReadBuffer(hq, bufAr, 1, (spec.offLogits * 4).csize_t, (spec.vocabSize * 4).csize_t, addr result[0], 0, nil, nil), "r logits")

  discard clReleaseMemObject(bufIO); discard clReleaseMemObject(bufSt); discard clReleaseMemObject(bufLy)
  discard clReleaseMemObject(bufAr); discard clReleaseMemObject(wBuf)
  discard clReleaseKernel(kern); discard clReleaseProgram(prog)

proc main() =
  doAssert initOpenCL2()
  var np: cl_uint; checkCl(clGetPlatformIDs(0, nil, addr np), "plat")
  var ps = newSeq[cl_platform_id](np); checkCl(clGetPlatformIDs(np, addr ps[0], nil), "plats")
  var dev: cl_device_id = nil
  for p in ps:
    var nd: cl_uint
    if clGetDeviceIDs(p, CL_DEVICE_TYPE_GPU, 0, nil, addr nd) == CL_SUCCESS and nd > 0:
      var ds = newSeq[cl_device_id](nd); checkCl(clGetDeviceIDs(p, CL_DEVICE_TYPE_GPU, nd, addr ds[0], nil), "devs")
      dev = ds[0]; break
  doAssert dev != nil
  var err: cl_int
  let ctxCl = clCreateContext(nil, 1, addr dev, nil, nil, addr err); checkCl(err, "ctx")
  let hq = clCreateCommandQueueWithProperties(ctxCl, dev, nil, addr err); checkCl(err, "hq")

  let specs = @[
    ModelSpec(name: "TinyLlama-1.1B Q8_0", ggufPath: "models/tinyllama-1.1b-chat-v1.0.Q8_0.gguf",
              clPath: "GPU-LLM-011/kernels/f3_persistent_tinyllama.cl", clKernel: "persistent_tinyllama_megakernel",
              isQ8: true, hasSubNorm: false, useRelu2: false, tiedLmHead: false,
              dim: 2048, hiddenDim: 5632, numHeads: 32, numKvHeads: 4, headDim: 64, kvDim: 256,
              vocabSize: 32000, numLayers: 22, offLogits: 14336, arenaFloats: 64648 + 22*2*512*256, wgs: 56,
              rmsEps: 1e-5, ropeBase: 10000.0, bosTok: 1),
    ModelSpec(name: "BitNet-b1.58-2B I2_S", ggufPath: "models/bitnet-b1.58-2B-4T.i2_s.gguf",
              clPath: "GPU-LLM-011/kernels/f3_persistent_bitnet2b.cl", clKernel: "persistent_bitnet2b_megakernel",
              isQ8: false, hasSubNorm: true, useRelu2: true, tiedLmHead: true,
              dim: 2560, hiddenDim: 6912, numHeads: 20, numKvHeads: 5, headDim: 128, kvDim: 640,
              vocabSize: 128256, numLayers: 30, offLogits: 18432, arenaFloats: 147200 + 30*2*512*640, wgs: 84,
              rmsEps: 1e-5, ropeBase: 500000.0, bosTok: 128000),
    ModelSpec(name: "Falcon3-7B I2_S", ggufPath: "models/falcon3-7b-instruct.i2_s.gguf",
              clPath: "GPU-LLM-011/kernels/f3_persistent_falcon3.cl", clKernel: "persistent_falcon3_megakernel",
              isQ8: false, hasSubNorm: false, useRelu2: false, tiedLmHead: false,
              dim: 3072, hiddenDim: 23040, numHeads: 12, numKvHeads: 4, headDim: 256, kvDim: 1024,
              vocabSize: 131080, numLayers: 28, offLogits: 43008, arenaFloats: 174600 + 28*2*512*1024, wgs: 84,
              rmsEps: 1e-6, ropeBase: 1000042.0, bosTok: 10)
  ]

  var report: seq[string] = @[]
  template log(s: string) =
    echo s
    report.add(s)

  log "=== External Oracle #2: Pure-CPU IEEE-754 Float64 Scalar Reference vs RX 6600 F3 GPU (All 3 Models, pos = 0, 15, 140) ==="
  var allPass = true

  for spec in specs:
    log fmt"\n--- Model: {spec.name} ---"
    let gi = loadGgufInfo(spec.ggufPath)
    var mf = memfiles.open(spec.ggufPath, mode = fmRead)
    let basePtr = cast[uint](mf.mem)

    # Build deterministic 141-token valid sequence inside vocab bounds (exercise pos = 0, 15, 140 > 128!)
    var fullSeq = newSeq[int32](141)
    fullSeq[0] = spec.bosTok
    for i in 1 ..< 141:
      fullSeq[i] = int32(300 + ((i * 137) mod 4000))

    let queryPos = @[0, 15, 140]
    let fp64Logits = evalFp64LogitsAtPositions(spec, gi, basePtr, fullSeq, queryPos)

    for qi, qp in queryPos:
      let prefix = fullSeq[0 .. qp]
      let gpuLogits = gpuEvalLogits(spec, gi, ctxCl, hq, dev, prefix)
      let refL = fp64Logits[qi]

      var gIdx = newSeq[(float64, int)](spec.vocabSize)
      var rIdx = newSeq[(float64, int)](spec.vocabSize)
      var sG, sR, sGG, sRR, sGR, maxDiff = 0.0
      for i in 0 ..< spec.vocabSize:
        let g = float64(gpuLogits[i]); let rf = refL[i]
        gIdx[i] = (g, i); rIdx[i] = (rf, i)
        sG += g; sR += rf; sGG += g*g; sRR += rf*rf; sGR += g*rf
        let d = abs(g - rf)
        if d > maxDiff: maxDiff = d
      gIdx.sort(cmp, SortOrder.Descending); rIdx.sort(cmp, SortOrder.Descending)
      let n = float64(spec.vocabSize)
      let pearsonR = (sGR - sG * sR / n) / (sqrt(sGG - sG * sG / n) * sqrt(sRR - sR * sR / n))
      var top5Ov = 0
      for a in 0 ..< 5:
        for b in 0 ..< 5:
          if gIdx[a][1] == rIdx[b][1]: top5Ov.inc
      let top1Eq = (gIdx[0][1] == rIdx[0][1])
      let passCase = top1Eq and (top5Ov == 5) and (pearsonR >= 0.99999) and (maxDiff < 5e-3)
      if not passCase: allPass = false
      log fmt"  pos={qp} (len={prefix.len}): GPU top1={gIdx[0][1]} ({gIdx[0][0]:.5f}) | FP64 top1={rIdx[0][1]} ({rIdx[0][0]:.5f}) | top1={top1Eq} | top5={top5Ov}/5 | r={pearsonR:.7f} | L_inf={maxDiff:.6e} | PASS={passCase}"
      log fmt"    GPU top5:  [{gIdx[0][1]}, {gIdx[1][1]}, {gIdx[2][1]}, {gIdx[3][1]}, {gIdx[4][1]}]"
      log fmt"    FP64 top5: [{rIdx[0][1]}, {rIdx[1][1]}, {rIdx[2][1]}, {rIdx[3][1]}, {rIdx[4][1]}]"

    mf.close()

  let st = if allPass: "PASS" else: "FAIL (SEE DIVERGENCE ABOVE)"
  log "\nORACLE #2 OVERALL STATUS: " & st
  writeFile("references/oracle_fp64_all3.txt", report.join("\n") & "\n")
  discard clReleaseCommandQueue(hq); discard clReleaseContext(ctxCl)
  if not allPass: quit(1)

main()
