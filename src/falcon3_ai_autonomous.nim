## Unified Falcon3-7B-Instruct (1.58-bit I2_S) GPU-Autonomous Runner for AMD Radeon RX 6600
## Supports:
##   - --mode:autonomous (default): 100% GPU-resident Prefill + Decode + EOS=11 in 1 CPU launch
##   - --mode:turbo: High-throughput GPU-resident zero-sync burst (~42+ tok/s decode on 7B)
##   - --prompt / --raw / --chat / --bench CLI workflows
## Zero external dependencies; compiled with Nim 2.2+ (--mm:orc -d:release).

import "../GPU-LLM-011/tests/opencl_f_wrapper"
import std/[streams, strformat, monotimes, times, os, tables, strutils, parseopt, unicode]

const
  DIM = 3072
  HIDDEN_DIM = 23040
  KV_DIM = 1024
  NUM_LAYERS = 28
  MAX_CONTEXT = 512
  EOS_TOKEN_ID = 11'i32
  OFF_ATT = 11264'i32
  OFF_FFN = 18432'i32
  ARENA_FLOATS = 174088 + NUM_LAYERS * 2 * MAX_CONTEXT * KV_DIM
  DEFAULT_MODEL = "models/falcon3-7b-instruct.i2_s.gguf"
  DEFAULT_KERNEL = "GPU-LLM-011/kernels/falcon3_f2_autonomous.cl"
  DEFAULT_SYSTEM = "You are a helpful AI assistant. Give clear and concise answers."

type
  RunMode* = enum
    rmAutonomous = "autonomous"
    rmTurbo = "turbo"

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

  AutonomousGpuStateF3 = object
    current_token, token_position, max_tokens, eos_token, generation_finished: int32
    prompt_len, generated_count, total_engine_dispatches: int32
    dispatches_attempted, dispatches_enqueued, dispatches_failed: int32
    last_error_code, failed_stage: int32

  TensorMeta = tuple[offset, elems: uint64]

  GenerationResult* = object
    tokens*: seq[int32]
    text*: string
    elapsedMs*: float64
    cpuLaunches*: int
    promptTokens*: int
    totalSteps*: int
    gpuDispatches*: int32
    dispatchesFailed*: int32

  Falcon3Engine* = ref object
    ctx: cl_context
    hq: cl_command_queue
    dq: cl_command_queue
    dev: cl_device_id
    prog: cl_program
    kCtrl, kEmb, kNrm, kQkv, kRop, kAtt, kRes, kSwi, kHed, kArg, kAdv: cl_kernel
    weightsBuf, bufState, bufArena, bufLayout, bufTokIO: cl_mem
    layout: Falcon3LayoutStruct
    tokens*: seq[string]
    tokMap*: Table[string, int32]
    mergeRanks*: Table[string, int]
    b2u: array[256, string]
    u2b: Table[string, uint8]
    modelBytes*: uint64
    deviceName*: string

const HOST_HELPERS_OPENCL = """
kernel __attribute__((reqd_work_group_size(256, 1, 1)))
void op_argmax_host_f3(global AutonomousGpuStateF3* state, global float* arena, global int* tokens_io) {
    int tid = get_local_id(0);
    local float l_max_vals[256];
    local int   l_max_idxs[256];
    global const float* logits = arena + OFF_LOGITS;
    float max_val = -1e30f; int max_idx = 0;
    for (int i = tid; i < VOCAB_SIZE; i += 256) {
        float val = logits[i];
        if (val > max_val) { max_val = val; max_idx = i; }
    }
    l_max_vals[tid] = max_val; l_max_idxs[tid] = max_idx;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s && l_max_vals[tid + s] > l_max_vals[tid]) {
            l_max_vals[tid] = l_max_vals[tid + s]; l_max_idxs[tid] = l_max_idxs[tid + s];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (tid == 0) {
        int next_token = l_max_idxs[0];
        int g_idx = state->generated_count;
        tokens_io[512 + g_idx] = next_token;
        state->generated_count = g_idx + 1;
        state->current_token = next_token;
        state->token_position = state->token_position + 1;
    }
}

kernel __attribute__((reqd_work_group_size(1, 1, 1)))
void op_advance_prefill_f3(global AutonomousGpuStateF3* state, global const int* tokens_io) {
    int next_pos = state->token_position + 1;
    state->token_position = next_pos;
    if (next_pos < state->prompt_len) state->current_token = tokens_io[next_pos];
}
"""

proc checkCl(err: cl_int, ctxMsg: string) {.inline.} =
  if err != CL_SUCCESS:
    raise newException(IOError, "OpenCL failure [" & ctxMsg & "] code=" & $err)

proc resolveAsset(relPath: string): string =
  if fileExists(relPath): return relPath
  let candidate = getAppDir().parentDir() / relPath
  if fileExists(candidate): return candidate
  raise newException(IOError, "Required file not found: " & relPath)

proc readGgufStr(s: Stream): string =
  let n = s.readUint64()
  result = newString(n)
  if n > 0: discard s.readData(addr result[0], int(n))

proc skipGgufVal(s: Stream, vtype: uint32) =
  case vtype
  of 0, 1, 7: discard s.readUint8()
  of 2, 3: discard s.readUint16()
  of 4, 5, 6: discard s.readUint32()
  of 8: discard readGgufStr(s)
  of 9:
    let et = s.readUint32(); let ec = s.readUint64()
    for _ in 0 ..< int(ec): skipGgufVal(s, et)
  of 10, 11, 12: discard s.readUint64()
  else: raise newException(IOError, "Invalid GGUF value type: " & $vtype)

proc buildByteToUnicode(): array[256, string] =
  var nextCp = 256
  for b in 0 .. 255:
    if (b >= 33 and b <= 126) or (b >= 161 and b <= 172) or (b >= 174 and b <= 255):
      result[b] = Rune(b).toUTF8()
    else:
      result[b] = Rune(nextCp).toUTF8()
      nextCp.inc

proc buildUnicodeToByte(b2u: array[256, string]): Table[string, uint8] =
  result = initTable[string, uint8]()
  for b in 0 .. 255: result[b2u[b]] = uint8(b)

proc bpeEncode*(eng: Falcon3Engine, text: string): seq[int32] =
  ## Encodes UTF-8 text into Falcon3 GPT-2 BPE token IDs.
  if text.len == 0: return @[]
  var chunks: seq[string] = @[]
  var cur = ""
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
    else:
      cur.add(ch)
  if cur.len > 0: chunks.add(cur)

  for chunk in chunks:
    if chunk == "\n" and eng.tokMap.hasKey("\n"): result.add(eng.tokMap["\n"]); continue
    if chunk == "\t" and eng.tokMap.hasKey("\t"): result.add(eng.tokMap["\t"]); continue
    var word: seq[string] = @[]
    for b in chunk: word.add(eng.b2u[uint8(b)])
    while word.len >= 2:
      var bestRank = int.high; var bestIdx = -1
      for j in 0 ..< word.len - 1:
        let pair = word[j] & " " & word[j + 1]
        if eng.mergeRanks.hasKey(pair) and eng.mergeRanks[pair] < bestRank:
          bestRank = eng.mergeRanks[pair]; bestIdx = j
      if bestIdx < 0: break
      let merged = word[bestIdx] & word[bestIdx + 1]
      var nextW: seq[string] = @[]
      var k = 0
      while k < word.len:
        if k == bestIdx: nextW.add(merged); k += 2
        else: nextW.add(word[k]); k += 1
      word = nextW
    for sym in word:
      if eng.tokMap.hasKey(sym): result.add(eng.tokMap[sym])

proc decodeTokens*(eng: Falcon3Engine, ids: seq[int32]): string =
  ## Decodes Falcon3 token IDs up to EOS=11 into UTF-8 text.
  for id in ids:
    if id == EOS_TOKEN_ID: break
    if id < 0 or id >= int32(eng.tokens.len): continue
    let s = eng.tokens[id]
    if s == "\n" or s == "\t": result.add(s); continue
    for r in s.runes:
      let rs = r.toUTF8()
      if eng.u2b.hasKey(rs): result.add(char(eng.u2b[rs]))
      else: result.add(rs)

proc buildChatPrompt*(eng: Falcon3Engine, userText, systemText: string): seq[int32] =
  ## Formats a turn using Falcon3-Instruct's official <|system|>/<|user|>/<|assistant|> template.
  var formatted = ""
  if systemText.len > 0:
    formatted &= "<|system|>\n" & systemText & "\n"
  formatted &= "<|user|>\n" & userText & "\n<|assistant|>\n"
  result = eng.bpeEncode(formatted)

proc buildProgramChecked(ctx: cl_context, dev: cl_device_id, src: string): cl_program =
  var err: cl_int
  var pStr = cstring(src); var pLen = src.len.csize_t
  let prog = clCreateProgramWithSource(ctx, 1, cast[cstringArray](addr pStr), addr pLen, addr err)
  checkCl(err, "clCreateProgramWithSource")
  let rc = clBuildProgram(prog, 1, addr dev, "-cl-std=CL2.0", nil, nil)
  if rc != CL_SUCCESS:
    var ls: csize_t = 0
    discard clGetProgramBuildInfo(prog, dev, CL_PROGRAM_BUILD_LOG, 0, nil, addr ls)
    var lb = newString(ls)
    if ls > 0: discard clGetProgramBuildInfo(prog, dev, CL_PROGRAM_BUILD_LOG, ls, addr lb[0], nil)
    raise newException(IOError, fmt"OpenCL build error code={rc}:\n{lb}")
  result = prog

proc loadFalcon3Gguf(eng: Falcon3Engine, modelPath: string) =
  var s = openFileStream(modelPath, fmRead)
  if s.isNil: raise newException(IOError, "Cannot open model file: " & modelPath)
  defer: s.close()

  let magic = s.readStr(4)
  if magic != "GGUF": raise newException(IOError, "Invalid GGUF magic: " & magic)
  discard s.readUint32()
  let nTensors = s.readUint64()
  let nKv = s.readUint64()

  eng.tokens = @[]
  eng.tokMap = initTable[string, int32]()
  eng.mergeRanks = initTable[string, int]()
  for _ in 0 ..< int(nKv):
    let k = readGgufStr(s)
    let vt = s.readUint32()
    if k == "tokenizer.ggml.tokens":
      discard s.readUint32(); let ec = s.readUint64()
      for idx in 0 ..< int(ec):
        let tv = readGgufStr(s); eng.tokens.add(tv); eng.tokMap[tv] = int32(idx)
    elif k == "tokenizer.ggml.merges":
      discard s.readUint32(); let ec = s.readUint64()
      for idx in 0 ..< int(ec): eng.mergeRanks[readGgufStr(s)] = idx
    else:
      skipGgufVal(s, vt)

  var tensors = initTable[string, TensorMeta]()
  for _ in 0 ..< int(nTensors):
    let name = readGgufStr(s)
    let nd = s.readUint32()
    var elems = 1'u64
    for _ in 0 ..< int(nd): elems *= s.readUint64()
    discard s.readUint32()
    let off = s.readUint64()
    tensors[name] = (off, elems)

  let dataOff = ((uint64(s.getPosition()) + 31'u64) div 32'u64) * 32'u64
  eng.modelBytes = uint64(getFileSize(modelPath))

  template g(n: string): uint64 =
    if not tensors.hasKey(n): raise newException(KeyError, "Missing GGUF tensor: " & n)
    dataOff + tensors[n].offset
  template gs(n: string): uint64 =
    if not tensors.hasKey(n): raise newException(KeyError, "Missing GGUF tensor: " & n)
    dataOff + tensors[n].offset + (tensors[n].elems div 4)

  eng.layout.off_embd = g("token_embd.weight")
  eng.layout.off_out_norm = g("output_norm.weight")
  eng.layout.off_lm_head = g("output.weight")
  for l in 0 ..< NUM_LAYERS:
    eng.layout.attn_norm[l] = g(fmt"blk.{l}.attn_norm.weight")
    eng.layout.attn_q[l] = g(fmt"blk.{l}.attn_q.weight"); eng.layout.attn_q_sc[l] = gs(fmt"blk.{l}.attn_q.weight")
    eng.layout.attn_k[l] = g(fmt"blk.{l}.attn_k.weight"); eng.layout.attn_k_sc[l] = gs(fmt"blk.{l}.attn_k.weight")
    eng.layout.attn_v[l] = g(fmt"blk.{l}.attn_v.weight"); eng.layout.attn_v_sc[l] = gs(fmt"blk.{l}.attn_v.weight")
    eng.layout.attn_out[l] = g(fmt"blk.{l}.attn_output.weight"); eng.layout.attn_out_sc[l] = gs(fmt"blk.{l}.attn_output.weight")
    eng.layout.ffn_norm[l] = g(fmt"blk.{l}.ffn_norm.weight")
    eng.layout.ffn_gate[l] = g(fmt"blk.{l}.ffn_gate.weight"); eng.layout.ffn_gate_sc[l] = gs(fmt"blk.{l}.ffn_gate.weight")
    eng.layout.ffn_up[l] = g(fmt"blk.{l}.ffn_up.weight"); eng.layout.ffn_up_sc[l] = gs(fmt"blk.{l}.ffn_up.weight")
    eng.layout.ffn_down[l] = g(fmt"blk.{l}.ffn_down.weight"); eng.layout.ffn_down_sc[l] = gs(fmt"blk.{l}.ffn_down.weight")

proc uploadWeightsToVram(hq: cl_command_queue, ctx: cl_context, modelPath: string, fileSize: uint64): cl_mem =
  var err: cl_int
  result = clCreateBuffer(ctx, CL_MEM_READ_WRITE, csize_t(fileSize), nil, addr err)
  checkCl(err, "alloc Falcon3 weightsBuf")
  var fs = openFileStream(modelPath, fmRead)
  defer: fs.close()
  const CHUNK = 64 * 1024 * 1024
  var cbuf = newSeq[uint8](CHUNK)
  var up = 0'u64
  while up < fileSize:
    let br = fs.readData(addr cbuf[0], min(CHUNK, int(fileSize - up)))
    if br <= 0: break
    checkCl(clEnqueueWriteBuffer(hq, result, 1, csize_t(up), csize_t(br), addr cbuf[0], 0, nil, nil), "upload chunk")
    up += uint64(br)
  checkCl(clFinish(hq), "finish upload")

proc initFalcon3Engine*(modelPath = DEFAULT_MODEL, kernelPath = DEFAULT_KERNEL): Falcon3Engine =
  ## Initializes OpenCL 2.0 runtime, streams Falcon3-7B I2_S weights to VRAM, and compiles F2 kernels.
  if not initOpenCL2():
    raise newException(IOError, "Failed to load OpenCL 2.0 runtime (OpenCL.dll)")

  let resolvedModel = resolveAsset(modelPath)
  let resolvedKernel = resolveAsset(kernelPath)

  var eng = Falcon3Engine()
  eng.b2u = buildByteToUnicode()
  eng.u2b = buildUnicodeToByte(eng.b2u)
  loadFalcon3Gguf(eng, resolvedModel)

  var np: cl_uint = 0
  checkCl(clGetPlatformIDs(0, nil, addr np), "plat count")
  var ps = newSeq[cl_platform_id](np)
  checkCl(clGetPlatformIDs(np, addr ps[0], nil), "plat list")
  var foundDev = false
  for p in ps:
    var nd: cl_uint = 0
    if clGetDeviceIDs(p, CL_DEVICE_TYPE_GPU, 0, nil, addr nd) == CL_SUCCESS and nd > 0:
      var ds = newSeq[cl_device_id](nd)
      checkCl(clGetDeviceIDs(p, CL_DEVICE_TYPE_GPU, nd, addr ds[0], nil), "dev list")
      eng.dev = ds[0]; foundDev = true; break
  if not foundDev: raise newException(IOError, "No OpenCL GPU device found")

  var nameLen: csize_t = 0
  discard clGetDeviceInfo(eng.dev, CL_DEVICE_NAME, 0, nil, addr nameLen)
  var nameBuf = newString(nameLen)
  if nameLen > 0:
    discard clGetDeviceInfo(eng.dev, CL_DEVICE_NAME, nameLen, addr nameBuf[0], nil)
    eng.deviceName = nameBuf.strip(chars = {'\0', ' ', '\r', '\n'})

  var err: cl_int
  eng.ctx = clCreateContext(nil, 1, addr eng.dev, nil, nil, addr err); checkCl(err, "ctx")
  eng.hq = clCreateCommandQueue(eng.ctx, eng.dev, 0, addr err); checkCl(err, "hq")
  var qp: array[5, cl_queue_properties] = [
    CL_QUEUE_PROPERTIES.cl_queue_properties,
    (CL_QUEUE_ON_DEVICE or CL_QUEUE_ON_DEVICE_DEFAULT or CL_QUEUE_OUT_OF_ORDER_EXEC_MODE_ENABLE).cl_queue_properties,
    CL_QUEUE_SIZE.cl_queue_properties, 8388608.cl_queue_properties, 0.cl_queue_properties
  ]
  eng.dq = clCreateCommandQueueWithProperties(eng.ctx, eng.dev, addr qp[0], addr err); checkCl(err, "dq")

  eng.weightsBuf = uploadWeightsToVram(eng.hq, eng.ctx, resolvedModel, eng.modelBytes)
  let src = readFile(resolvedKernel) & "\n" & HOST_HELPERS_OPENCL
  eng.prog = buildProgramChecked(eng.ctx, eng.dev, src)

  template mk(name: string): cl_kernel =
    let k = clCreateKernel(eng.prog, name.cstring, addr err)
    checkCl(err, "kernel " & name)
    k

  eng.kCtrl = mk("gpu_autonomous_controller_f3")
  eng.kEmb  = mk("op_embed_f16_f3")
  eng.kNrm  = mk("op_rmsnorm_f3")
  eng.kQkv  = mk("op_qkv_f3")
  eng.kRop  = mk("op_rope_f3")
  eng.kAtt  = mk("op_attn_f3")
  eng.kRes  = mk("op_matmul_res_f3")
  eng.kSwi  = mk("op_ffn_swiglu_f3")
  eng.kHed  = mk("op_lm_head_f16_f3")
  eng.kArg  = mk("op_argmax_host_f3")
  eng.kAdv  = mk("op_advance_prefill_f3")

  eng.bufState  = clCreateBuffer(eng.ctx, CL_MEM_READ_WRITE, sizeof(AutonomousGpuStateF3).csize_t, nil, addr err); checkCl(err, "bufState")
  eng.bufArena  = clCreateBuffer(eng.ctx, CL_MEM_READ_WRITE, (ARENA_FLOATS * 4).csize_t, nil, addr err); checkCl(err, "bufArena")
  eng.bufLayout = clCreateBuffer(eng.ctx, CL_MEM_READ_WRITE, sizeof(Falcon3LayoutStruct).csize_t, nil, addr err); checkCl(err, "bufLayout")
  eng.bufTokIO  = clCreateBuffer(eng.ctx, CL_MEM_READ_WRITE, (1024 * 4).csize_t, nil, addr err); checkCl(err, "bufTokIO")
  checkCl(clEnqueueWriteBuffer(eng.hq, eng.bufLayout, 1, 0, sizeof(Falcon3LayoutStruct).csize_t, addr eng.layout, 0, nil, nil), "write layout")
  result = eng

proc runAutonomous*(eng: Falcon3Engine, promptToks: seq[int32], maxNew: int32): GenerationResult =
  ## Runs full prompt prefill + autoregressive decode + EOS=11 halt on GPU in 1 CPU launch.
  if promptToks.len == 0 or promptToks.len >= MAX_CONTEXT:
    raise newException(ValueError, fmt"Prompt token count must be in 1..{MAX_CONTEXT - 1}, got {promptToks.len}")

  var pToks = promptToks
  let maxAllowed = min(int32(pToks.len) - 1 + maxNew, int32(MAX_CONTEXT))
  checkCl(clEnqueueWriteBuffer(eng.hq, eng.bufTokIO, 1, 0, (pToks.len * 4).csize_t, addr pToks[0], 0, nil, nil), "write prompt")
  var st = AutonomousGpuStateF3(
    current_token: pToks[0], token_position: 0, max_tokens: maxAllowed,
    eos_token: EOS_TOKEN_ID, generation_finished: 0, prompt_len: int32(pToks.len), generated_count: 0
  )
  checkCl(clEnqueueWriteBuffer(eng.hq, eng.bufState, 1, 0, sizeof(AutonomousGpuStateF3).csize_t, addr st, 0, nil, nil), "write state")
  checkCl(clSetKernelArg(eng.kCtrl, 0, 8, addr eng.bufState), "a0")
  checkCl(clSetKernelArg(eng.kCtrl, 1, 8, addr eng.bufArena), "a1")
  checkCl(clSetKernelArg(eng.kCtrl, 2, 8, addr eng.weightsBuf), "a2")
  checkCl(clSetKernelArg(eng.kCtrl, 3, 8, addr eng.bufLayout), "a3")
  checkCl(clSetKernelArg(eng.kCtrl, 4, 8, addr eng.bufTokIO), "a4")

  var g: csize_t = 1; var l: csize_t = 1; var ev: cl_event
  let t0 = getMonoTime()
  checkCl(clEnqueueNDRangeKernel(eng.hq, eng.kCtrl, 1, nil, addr g, addr l, 0, nil, addr ev), "launch f3")
  checkCl(clFinish(eng.hq), "finish f3")
  let t1 = getMonoTime()

  var evSt: cl_int = -1
  checkCl(clGetEventInfo(ev, CL_EVENT_COMMAND_EXECUTION_STATUS, 4, addr evSt, nil), "ev status")
  discard clReleaseEvent(ev)
  if evSt != CL_COMPLETE:
    raise newException(IOError, fmt"Autonomous kernel status={evSt}")

  checkCl(clEnqueueReadBuffer(eng.hq, eng.bufState, 1, 0, sizeof(AutonomousGpuStateF3).csize_t, addr st, 0, nil, nil), "read state")
  if st.dispatches_failed != 0:
    raise newException(IOError, fmt"GPU dispatch failed count={st.dispatches_failed} stage={st.failed_stage} err={st.last_error_code}")

  var genToks = newSeq[int32](st.generated_count)
  if st.generated_count > 0:
    checkCl(clEnqueueReadBuffer(eng.hq, eng.bufTokIO, 1, (512 * 4).csize_t, (st.generated_count * 4).csize_t, addr genToks[0], 0, nil, nil), "read gen")

  result = GenerationResult(
    tokens: genToks,
    text: eng.decodeTokens(genToks),
    elapsedMs: float64((t1 - t0).inMicroseconds) / 1000.0,
    cpuLaunches: 1,
    promptTokens: pToks.len,
    totalSteps: int(st.token_position),
    gpuDispatches: st.dispatches_enqueued,
    dispatchesFailed: st.dispatches_failed
  )

proc enqueueTurboStep(eng: Falcon3Engine, withLmHead: bool, launches: var int) =
  var gEmb: csize_t = DIM.csize_t; var l64: csize_t = 64
  var gQkv: csize_t = 40960; var l128: csize_t = 128; var gRop: csize_t = 32; var l32: csize_t = 32
  var gAtt: csize_t = 384; var gRes: csize_t = 24576; var gSwi: csize_t = 368640
  var g256: csize_t = 256; var gHed: csize_t = 1048704; var g1: csize_t = 1
  var d3072 = DIM.int32; var d23040 = HIDDEN_DIM.int32; var oAtt = OFF_ATT; var oFfn = OFF_FFN

  checkCl(clSetKernelArg(eng.kEmb, 0, 8, addr eng.bufState), "e0")
  checkCl(clSetKernelArg(eng.kEmb, 1, 8, addr eng.bufArena), "e1")
  checkCl(clSetKernelArg(eng.kEmb, 2, 8, addr eng.weightsBuf), "e2")
  checkCl(clSetKernelArg(eng.kEmb, 3, 8, addr eng.layout.off_embd), "e3")
  checkCl(clEnqueueNDRangeKernel(eng.hq, eng.kEmb, 1, nil, addr gEmb, addr l64, 0, nil, nil), "enq emb")
  launches.inc

  for l in 0 ..< NUM_LAYERS:
    var lv = l.int32
    checkCl(clSetKernelArg(eng.kNrm, 0, 8, addr eng.bufArena), "n0")
    checkCl(clSetKernelArg(eng.kNrm, 1, 8, addr eng.weightsBuf), "n1")
    checkCl(clSetKernelArg(eng.kNrm, 2, 8, addr eng.layout.attn_norm[l]), "n2")
    checkCl(clEnqueueNDRangeKernel(eng.hq, eng.kNrm, 1, nil, addr g256, addr g256, 0, nil, nil), "enq n1")

    checkCl(clSetKernelArg(eng.kQkv, 0, 8, addr eng.bufArena), "q0")
    checkCl(clSetKernelArg(eng.kQkv, 1, 8, addr eng.weightsBuf), "q1")
    checkCl(clSetKernelArg(eng.kQkv, 2, 8, addr eng.bufLayout), "q2")
    checkCl(clSetKernelArg(eng.kQkv, 3, 4, addr lv), "q3")
    checkCl(clEnqueueNDRangeKernel(eng.hq, eng.kQkv, 1, nil, addr gQkv, addr l128, 0, nil, nil), "enq qkv")

    checkCl(clSetKernelArg(eng.kRop, 0, 8, addr eng.bufState), "r0")
    checkCl(clSetKernelArg(eng.kRop, 1, 8, addr eng.bufArena), "r1")
    checkCl(clSetKernelArg(eng.kRop, 2, 4, addr lv), "r2")
    checkCl(clEnqueueNDRangeKernel(eng.hq, eng.kRop, 1, nil, addr gRop, addr l32, 0, nil, nil), "enq rop")

    checkCl(clSetKernelArg(eng.kAtt, 0, 8, addr eng.bufState), "a0")
    checkCl(clSetKernelArg(eng.kAtt, 1, 8, addr eng.bufArena), "a1")
    checkCl(clSetKernelArg(eng.kAtt, 2, 4, addr lv), "a2")
    checkCl(clEnqueueNDRangeKernel(eng.hq, eng.kAtt, 1, nil, addr gAtt, addr l32, 0, nil, nil), "enq att")

    checkCl(clSetKernelArg(eng.kRes, 0, 8, addr eng.bufArena), "ao0")
    checkCl(clSetKernelArg(eng.kRes, 1, 4, addr oAtt), "ao1")
    checkCl(clSetKernelArg(eng.kRes, 2, 8, addr eng.weightsBuf), "ao2")
    checkCl(clSetKernelArg(eng.kRes, 3, 8, addr eng.layout.attn_out[l]), "ao3")
    checkCl(clSetKernelArg(eng.kRes, 4, 8, addr eng.layout.attn_out_sc[l]), "ao4")
    checkCl(clSetKernelArg(eng.kRes, 5, 4, addr d3072), "ao5")
    checkCl(clEnqueueNDRangeKernel(eng.hq, eng.kRes, 1, nil, addr gRes, addr l128, 0, nil, nil), "enq ao")

    checkCl(clSetKernelArg(eng.kNrm, 0, 8, addr eng.bufArena), "n20")
    checkCl(clSetKernelArg(eng.kNrm, 1, 8, addr eng.weightsBuf), "n21")
    checkCl(clSetKernelArg(eng.kNrm, 2, 8, addr eng.layout.ffn_norm[l]), "n22")
    checkCl(clEnqueueNDRangeKernel(eng.hq, eng.kNrm, 1, nil, addr g256, addr g256, 0, nil, nil), "enq n2")

    checkCl(clSetKernelArg(eng.kSwi, 0, 8, addr eng.bufArena), "s0")
    checkCl(clSetKernelArg(eng.kSwi, 1, 8, addr eng.weightsBuf), "s1")
    checkCl(clSetKernelArg(eng.kSwi, 2, 8, addr eng.bufLayout), "s2")
    checkCl(clSetKernelArg(eng.kSwi, 3, 4, addr lv), "s3")
    checkCl(clEnqueueNDRangeKernel(eng.hq, eng.kSwi, 1, nil, addr gSwi, addr l128, 0, nil, nil), "enq swi")

    checkCl(clSetKernelArg(eng.kRes, 0, 8, addr eng.bufArena), "fd0")
    checkCl(clSetKernelArg(eng.kRes, 1, 4, addr oFfn), "fd1")
    checkCl(clSetKernelArg(eng.kRes, 2, 8, addr eng.weightsBuf), "fd2")
    checkCl(clSetKernelArg(eng.kRes, 3, 8, addr eng.layout.ffn_down[l]), "fd3")
    checkCl(clSetKernelArg(eng.kRes, 4, 8, addr eng.layout.ffn_down_sc[l]), "fd4")
    checkCl(clSetKernelArg(eng.kRes, 5, 4, addr d23040), "fd5")
    checkCl(clEnqueueNDRangeKernel(eng.hq, eng.kRes, 1, nil, addr gRes, addr l128, 0, nil, nil), "enq fd")
    launches += 8

  if withLmHead:
    checkCl(clSetKernelArg(eng.kNrm, 0, 8, addr eng.bufArena), "no0")
    checkCl(clSetKernelArg(eng.kNrm, 1, 8, addr eng.weightsBuf), "no1")
    checkCl(clSetKernelArg(eng.kNrm, 2, 8, addr eng.layout.off_out_norm), "no2")
    checkCl(clEnqueueNDRangeKernel(eng.hq, eng.kNrm, 1, nil, addr g256, addr g256, 0, nil, nil), "enq nout")

    checkCl(clSetKernelArg(eng.kHed, 0, 8, addr eng.bufArena), "h0")
    checkCl(clSetKernelArg(eng.kHed, 1, 8, addr eng.weightsBuf), "h1")
    checkCl(clSetKernelArg(eng.kHed, 2, 8, addr eng.layout.off_lm_head), "h2")
    checkCl(clEnqueueNDRangeKernel(eng.hq, eng.kHed, 1, nil, addr gHed, addr l128, 0, nil, nil), "enq hed")

    checkCl(clSetKernelArg(eng.kArg, 0, 8, addr eng.bufState), "ag0")
    checkCl(clSetKernelArg(eng.kArg, 1, 8, addr eng.bufArena), "ag1")
    checkCl(clSetKernelArg(eng.kArg, 2, 8, addr eng.bufTokIO), "ag2")
    checkCl(clEnqueueNDRangeKernel(eng.hq, eng.kArg, 1, nil, addr g256, addr g256, 0, nil, nil), "enq arg")
    launches += 3
  else:
    checkCl(clSetKernelArg(eng.kAdv, 0, 8, addr eng.bufState), "ap0")
    checkCl(clSetKernelArg(eng.kAdv, 1, 8, addr eng.bufTokIO), "ap1")
    checkCl(clEnqueueNDRangeKernel(eng.hq, eng.kAdv, 1, nil, addr g1, addr g1, 0, nil, nil), "enq adv")
    launches.inc

proc runTurbo*(eng: Falcon3Engine, promptToks: seq[int32], maxNew: int32, stopOnEos = true): GenerationResult =
  ## Runs prefill + decode in GPU-resident host-burst mode (~42 tok/s sustained on 7B).
  if promptToks.len == 0 or promptToks.len >= MAX_CONTEXT:
    raise newException(ValueError, fmt"Prompt token count must be in 1..{MAX_CONTEXT - 1}, got {promptToks.len}")

  var pToks = promptToks
  let maxStepsGen = min(int(maxNew), MAX_CONTEXT - pToks.len + 1)
  checkCl(clEnqueueWriteBuffer(eng.hq, eng.bufTokIO, 1, 0, (pToks.len * 4).csize_t, addr pToks[0], 0, nil, nil), "w prompt turbo")
  var st = AutonomousGpuStateF3(
    current_token: pToks[0], token_position: 0,
    max_tokens: int32(pToks.len - 1 + maxStepsGen), eos_token: EOS_TOKEN_ID, prompt_len: int32(pToks.len)
  )
  checkCl(clEnqueueWriteBuffer(eng.hq, eng.bufState, 1, 0, sizeof(AutonomousGpuStateF3).csize_t, addr st, 0, nil, nil), "w state turbo")
  checkCl(clFinish(eng.hq), "sync pre-turbo")

  var launches = 0
  let t0 = getMonoTime()
  for _ in 0 ..< (pToks.len - 1):
    enqueueTurboStep(eng, withLmHead = false, launches)

  var collected: seq[int32] = @[]
  if not stopOnEos:
    for _ in 0 ..< maxStepsGen: enqueueTurboStep(eng, withLmHead = true, launches)
    checkCl(clFinish(eng.hq), "finish turbo burst")
    collected = newSeq[int32](maxStepsGen)
    checkCl(clEnqueueReadBuffer(eng.hq, eng.bufTokIO, 1, (512 * 4).csize_t, (maxStepsGen * 4).csize_t, addr collected[0], 0, nil, nil), "r turbo")
  else:
    const CHUNK_TOKS = 8
    var doneCount = 0
    while doneCount < maxStepsGen:
      let batch = min(CHUNK_TOKS, maxStepsGen - doneCount)
      for _ in 0 ..< batch: enqueueTurboStep(eng, withLmHead = true, launches)
      checkCl(clFinish(eng.hq), "finish turbo chunk")
      var chunk = newSeq[int32](batch)
      checkCl(clEnqueueReadBuffer(eng.hq, eng.bufTokIO, 1, ((512 + doneCount) * 4).csize_t, (batch * 4).csize_t, addr chunk[0], 0, nil, nil), "r chunk")
      var hitEos = false
      for tok in chunk:
        collected.add(tok)
        if tok == EOS_TOKEN_ID: hitEos = true; break
      doneCount += batch
      if hitEos: break

  let t1 = getMonoTime()
  result = GenerationResult(
    tokens: collected,
    text: eng.decodeTokens(collected),
    elapsedMs: float64((t1 - t0).inMicroseconds) / 1000.0,
    cpuLaunches: launches,
    promptTokens: pToks.len,
    totalSteps: (pToks.len - 1) + collected.len
  )

proc printResult(label: string, r: GenerationResult) =
  let tpsStep = float64(r.totalSteps) * 1000.0 / max(r.elapsedMs, 1e-6)
  let tpsGen  = float64(r.tokens.len) * 1000.0 / max(r.elapsedMs, 1e-6)
  echo fmt"[{label}] cpu_launches={r.cpuLaunches} prompt={r.promptTokens} gen={r.tokens.len} steps={r.totalSteps} time={r.elapsedMs:.2f} ms ({tpsStep:.1f} step/s, {tpsGen:.1f} gen tok/s)"
  echo "  Resposta: ", r.text

proc runBench*(eng: Falcon3Engine) =
  echo fmt"=== Benchmark Falcon3-7B I2_S ({eng.deviceName}) ==="
  discard eng.runTurbo(@[2530'i32], 2, stopOnEos = false)

  let chatToks = eng.buildChatPrompt("What is the capital of France? Answer in one short sentence.", DEFAULT_SYSTEM)
  printResult("Autonomous Chat E2E (1 CPU Launch)", eng.runAutonomous(chatToks, 32))
  printResult("Turbo Chat E2E (8-tok burst)", eng.runTurbo(chatToks, 32, stopOnEos = true))

  let r32 = eng.runTurbo(@[2530'i32], 32, stopOnEos = false)
  let r64 = eng.runTurbo(@[2530'i32], 64, stopOnEos = false)
  echo fmt"[Turbo Zero-Sync Burst 32 tok] {r32.elapsedMs:.2f} ms ({r32.elapsedMs/32.0:.2f} ms/tok = {32000.0/r32.elapsedMs:.1f} tok/s)"
  echo fmt"[Turbo Zero-Sync Burst 64 tok] {r64.elapsedMs:.2f} ms ({r64.elapsedMs/64.0:.2f} ms/tok = {64000.0/r64.elapsedMs:.1f} tok/s)"

proc runChatRepl*(eng: Falcon3Engine, mode: RunMode, systemText: string, maxNew: int32) =
  echo fmt"Falcon3-7B 1.58-bit pronto ({eng.deviceName} | modo={mode} | max-tokens={maxNew}). Digite 'exit' para sair."
  while true:
    stdout.write("\nVoce> "); stdout.flushFile()
    var line: string
    try:
      if not stdin.readLine(line): break
    except EOFError: break
    let q = line.strip()
    if q.len == 0: continue
    if q.toLowerAscii in ["exit", "quit", "/exit", "/quit"]: break
    let toks = eng.buildChatPrompt(q, systemText)
    let res = if mode == rmAutonomous: eng.runAutonomous(toks, maxNew) else: eng.runTurbo(toks, maxNew, true)
    let tps = float64(res.totalSteps) * 1000.0 / max(res.elapsedMs, 1e-6)
    echo fmt"Falcon3-7B ({res.elapsedMs:.1f} ms | {tps:.1f} step/s | CPU launches={res.cpuLaunches})> {res.text}"

when isMainModule:
  var
    mode = rmAutonomous
    promptText = ""
    rawText = ""
    systemText = DEFAULT_SYSTEM
    modelPath = DEFAULT_MODEL
    maxTokens = 128'i32
    doBench = false
    doChat = false

  for kind, key, val in getopt():
    case kind
    of cmdLongOption, cmdShortOption:
      case key
      of "mode":
        case val.toLowerAscii
        of "autonomous", "auto": mode = rmAutonomous
        of "turbo": mode = rmTurbo
        else: echo "[ERRO] Modo invalido: ", val; quit(1)
      of "prompt", "p": promptText = val
      of "raw": rawText = val
      of "system": systemText = val
      of "max-tokens": maxTokens = int32(parseInt(val))
      of "model", "m": modelPath = val
      of "bench": doBench = true
      of "chat": doChat = true
      of "help", "h":
        echo "Uso: falcon3_ai_autonomous [--mode:autonomous|turbo] [--prompt:\"...\"] [--raw:\"...\"] [--max-tokens:N] [--bench] [--chat]"
        quit(0)
      else: echo "[ERRO] Opcao desconhecida: ", key; quit(1)
    of cmdArgument:
      if promptText.len == 0: promptText = key
    of cmdEnd: discard

  if not doBench and not doChat and promptText.len == 0 and rawText.len == 0:
    doBench = true

  let eng = initFalcon3Engine(modelPath)
  echo fmt"[GPU] {eng.deviceName} | Modelo=Falcon3-7B-Instruct I2_S (1.58-bit) | VRAM Weights={eng.modelBytes div (1024*1024)} MB"
  if doBench: eng.runBench()
  if rawText.len > 0:
    let toks = eng.bpeEncode(rawText)
    let res = if mode == rmAutonomous: eng.runAutonomous(toks, maxTokens) else: eng.runTurbo(toks, maxTokens, true)
    printResult(fmt"Raw ({mode})", res)
  if promptText.len > 0:
    let toks = eng.buildChatPrompt(promptText, systemText)
    let res = if mode == rmAutonomous: eng.runAutonomous(toks, maxTokens) else: eng.runTurbo(toks, maxTokens, true)
    printResult(fmt"Chat ({mode})", res)
  if doChat: eng.runChatRepl(mode, systemText, maxTokens)
