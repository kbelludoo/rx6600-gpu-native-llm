## Unified GPU-Autonomous LLM Runner for AMD Radeon RX 6600 (OpenCL C 2.0)
## Supports:
##   - --mode:autonomous (default): 100% GPU-resident Prefill + Decode + EOS in 1 single CPU launch
##   - --mode:turbo: GPU-resident zero-sync burst using vectorized F2 kernels (~106 tok/s)
##   - --prompt / --raw / --chat / --bench CLI workflows
## Zero external dependencies; compiled with Nim 2.2+ (--mm:orc -d:release).

import "../GPU-LLM-011/tests/opencl_f_wrapper"
import gguf_reader
import std/[streams, strformat, monotimes, times, os, tables, strutils, parseopt]

const
  DIM = 2048
  HIDDEN_DIM = 5632
  VOCAB_SIZE = 32000
  NUM_LAYERS = 22
  MAX_CONTEXT = 512
  EOS_TOKEN_ID = 2'i32
  BOS_TOKEN_ID = 1'i32
  OFF_ATT = 6656'i32
  OFF_FFN = 8704'i32
  ARENA_FLOATS = 46336 + NUM_LAYERS * 2 * 4 * MAX_CONTEXT * 64
  DEFAULT_MODEL = "models/tinyllama-1.1b-chat-v1.0.Q8_0.gguf"
  DEFAULT_KERNEL = "GPU-LLM-011/kernels/f2_autonomous_optimized.cl"
  DEFAULT_SYSTEM = "You are a helpful AI assistant. Give clear and concise answers."

type
  RunMode* = enum
    rmAutonomous = "autonomous"
    rmTurbo = "turbo"

  ModelLayoutStruct = object
    off_embd, off_out_norm, off_lm_head: uint64
    attn_norm, attn_q, attn_k, attn_v, attn_out: array[NUM_LAYERS, uint64]
    ffn_norm, ffn_gate, ffn_up, ffn_down: array[NUM_LAYERS, uint64]

  AutonomousGpuStateF2 = object
    current_token, token_position, max_tokens, eos_token, generation_finished: int32
    prompt_len, generated_count, total_engine_dispatches: int32
    dispatches_attempted, dispatches_enqueued, dispatches_failed: int32
    last_error_code, failed_stage: int32

  GenerationResult* = object
    tokens*: seq[int32]
    text*: string
    elapsedMs*: float64
    cpuLaunches*: int
    promptTokens*: int
    totalSteps*: int
    gpuDispatches*: int32
    dispatchesFailed*: int32

  GpuEngine* = ref object
    ctx: cl_context
    hq: cl_command_queue
    dq: cl_command_queue
    dev: cl_device_id
    prog: cl_program
    kCtrlF2, kEmb, kNorm, kQkv, kRope, kAttn, kRes, kSwi, kNOut, kHead, kArg, kAdvancePrefill: cl_kernel
    weightsBuf, bufState, bufArena, bufLayout, bufTokIO: cl_mem
    layout: ModelLayoutStruct
    modelInfo*: LlamaModelInfo
    tokenMap*: Table[string, int32]
    deviceName*: string

const TURBO_EXTRA_OPENCL = """
kernel __attribute__((reqd_work_group_size(256, 1, 1)))
void op_rmsnorm_sep_f2(global float* arena, global const uchar* weights_vram, ulong weight_off) {
    local float l_sum[256];
    int tid = get_local_id(0);
    global const float* x = arena + OFF_X;
    global float* norm_x  = arena + OFF_NORM;
    float my_sq = 0.0f;
    for (int i = tid; i < DIM; i += 256) { float v = x[i]; my_sq += v * v; }
    l_sum[tid] = my_sq; barrier(CLK_LOCAL_MEM_FENCE);
    for (int s = 128; s > 0; s >>= 1) { if (tid < s) l_sum[tid] += l_sum[tid + s]; barrier(CLK_LOCAL_MEM_FENCE); }
    float scale = rsqrt((l_sum[0] / (float)DIM) + 1e-5f);
    global const float* w = (global const float*)(weights_vram + weight_off);
    for (int i = tid; i < DIM; i += 256) norm_x[i] = (x[i] * scale) * w[i];
}

kernel __attribute__((reqd_work_group_size(128, 1, 1)))
void op_qkv_sep_f2(global float* arena, global const uchar* weights_vram, global const ModelLayoutStruct* layout, int l) {
    local float l_red[256];
    int tid = get_local_id(0);
    int row_pair = tid >> 4; int sub_lane = tid & 15;
    int row0 = (get_group_id(0) * 8 + row_pair) * 2;
    global const float* norm_x = arena + OFF_NORM;
    float sum0 = 0.0f, sum1 = 0.0f;
    if (row0 < 2560) {
        int blocks = DIM >> 5; ulong row_bytes = (ulong)blocks * 34ul;
        global const uchar* rp0; global float* out_ptr; int local_row0;
        if (row0 < 2048) { local_row0 = row0; rp0 = weights_vram + layout->attn_q[l] + (ulong)local_row0 * row_bytes; out_ptr = arena + OFF_Q; }
        else if (row0 < 2304) { local_row0 = row0 - 2048; rp0 = weights_vram + layout->attn_k[l] + (ulong)local_row0 * row_bytes; out_ptr = arena + OFF_K; }
        else { local_row0 = row0 - 2304; rp0 = weights_vram + layout->attn_v[l] + (ulong)local_row0 * row_bytes; out_ptr = arena + OFF_V; }
        global const uchar* rp1 = rp0 + row_bytes;
        int blk_grp = sub_lane >> 1; int sub = sub_lane & 1;
        for (int b = blk_grp; b < blocks; b += 8) {
            int xb = (b << 5) + (sub << 4);
            float4 x0 = vload4(0, norm_x+xb); float4 x1 = vload4(0, norm_x+xb+4);
            float4 x2 = vload4(0, norm_x+xb+8); float4 x3 = vload4(0, norm_x+xb+12);
            global const uchar* bp0 = rp0 + (ulong)b * 34ul;
            float d0 = half_to_float((ushort)bp0[0] | ((ushort)bp0[1] << 8));
            char16 q0 = vload16(0, (global const char*)(bp0 + 2 + sub * 16));
            sum0 += d0 * ((float)q0.s0*x0.s0+(float)q0.s1*x0.s1+(float)q0.s2*x0.s2+(float)q0.s3*x0.s3+(float)q0.s4*x1.s0+(float)q0.s5*x1.s1+(float)q0.s6*x1.s2+(float)q0.s7*x1.s3+(float)q0.s8*x2.s0+(float)q0.s9*x2.s1+(float)q0.sa*x2.s2+(float)q0.sb*x2.s3+(float)q0.sc*x3.s0+(float)q0.sd*x3.s1+(float)q0.se*x3.s2+(float)q0.sf*x3.s3);
            global const uchar* bp1 = rp1 + (ulong)b * 34ul;
            float d1 = half_to_float((ushort)bp1[0] | ((ushort)bp1[1] << 8));
            char16 q1 = vload16(0, (global const char*)(bp1 + 2 + sub * 16));
            sum1 += d1 * ((float)q1.s0*x0.s0+(float)q1.s1*x0.s1+(float)q1.s2*x0.s2+(float)q1.s3*x0.s3+(float)q1.s4*x1.s0+(float)q1.s5*x1.s1+(float)q1.s6*x1.s2+(float)q1.s7*x1.s3+(float)q1.s8*x2.s0+(float)q1.s9*x2.s1+(float)q1.sa*x2.s2+(float)q1.sb*x2.s3+(float)q1.sc*x3.s0+(float)q1.sd*x3.s1+(float)q1.se*x3.s2+(float)q1.sf*x3.s3);
        }
        l_red[tid] = sum0; l_red[128 + tid] = sum1; barrier(CLK_LOCAL_MEM_FENCE);
        if (sub_lane < 8) { l_red[tid] += l_red[tid + 8]; l_red[128 + tid] += l_red[128 + tid + 8]; } barrier(CLK_LOCAL_MEM_FENCE);
        if (sub_lane < 4) { l_red[tid] += l_red[tid + 4]; l_red[128 + tid] += l_red[128 + tid + 4]; } barrier(CLK_LOCAL_MEM_FENCE);
        if (sub_lane < 2) { l_red[tid] += l_red[tid + 2]; l_red[128 + tid] += l_red[128 + tid + 2]; } barrier(CLK_LOCAL_MEM_FENCE);
        if (sub_lane == 0) { out_ptr[local_row0] = l_red[tid] + l_red[tid + 1]; out_ptr[local_row0 + 1] = l_red[128 + tid] + l_red[128 + tid + 1]; }
    } else { l_red[tid] = 0.0f; l_red[128+tid] = 0.0f; barrier(CLK_LOCAL_MEM_FENCE); barrier(CLK_LOCAL_MEM_FENCE); barrier(CLK_LOCAL_MEM_FENCE); barrier(CLK_LOCAL_MEM_FENCE); }
}

kernel __attribute__((reqd_work_group_size(128, 1, 1)))
void op_ffn_swiglu_sep_f2(global float* arena, global const uchar* weights_vram, global const ModelLayoutStruct* layout, int l) {
    local float l_red[256];
    int tid = get_local_id(0);
    int row = get_group_id(0) * 8 + (tid >> 4);
    int sub_lane = tid & 15;
    global const float* norm_x = arena + OFF_NORM;
    global float* ffn_act = arena + OFF_FFN;
    float sg = 0.0f, su = 0.0f;
    if (row < HIDDEN_DIM) {
        int blocks = DIM >> 5; ulong rb = (ulong)blocks * 34ul;
        global const uchar* rpg = weights_vram + layout->ffn_gate[l] + (ulong)row * rb;
        global const uchar* rpu = weights_vram + layout->ffn_up[l]   + (ulong)row * rb;
        int bg = sub_lane >> 1; int sub = sub_lane & 1;
        for (int b = bg; b < blocks; b += 8) {
            int xb = (b << 5) + (sub << 4);
            float4 x0 = vload4(0, norm_x+xb); float4 x1 = vload4(0, norm_x+xb+4);
            float4 x2 = vload4(0, norm_x+xb+8); float4 x3 = vload4(0, norm_x+xb+12);
            global const uchar* bpg = rpg + (ulong)b * 34ul;
            float dg = half_to_float((ushort)bpg[0] | ((ushort)bpg[1] << 8));
            char16 qg = vload16(0, (global const char*)(bpg + 2 + sub * 16));
            sg += dg * ((float)qg.s0*x0.s0+(float)qg.s1*x0.s1+(float)qg.s2*x0.s2+(float)qg.s3*x0.s3+(float)qg.s4*x1.s0+(float)qg.s5*x1.s1+(float)qg.s6*x1.s2+(float)qg.s7*x1.s3+(float)qg.s8*x2.s0+(float)qg.s9*x2.s1+(float)qg.sa*x2.s2+(float)qg.sb*x2.s3+(float)qg.sc*x3.s0+(float)qg.sd*x3.s1+(float)qg.se*x3.s2+(float)qg.sf*x3.s3);
            global const uchar* bpu = rpu + (ulong)b * 34ul;
            float du = half_to_float((ushort)bpu[0] | ((ushort)bpu[1] << 8));
            char16 qu = vload16(0, (global const char*)(bpu + 2 + sub * 16));
            su += du * ((float)qu.s0*x0.s0+(float)qu.s1*x0.s1+(float)qu.s2*x0.s2+(float)qu.s3*x0.s3+(float)qu.s4*x1.s0+(float)qu.s5*x1.s1+(float)qu.s6*x1.s2+(float)qu.s7*x1.s3+(float)qu.s8*x2.s0+(float)qu.s9*x2.s1+(float)qu.sa*x2.s2+(float)qu.sb*x2.s3+(float)qu.sc*x3.s0+(float)qu.sd*x3.s1+(float)qu.se*x3.s2+(float)qu.sf*x3.s3);
        }
    }
    l_red[tid] = sg; l_red[128 + tid] = su; barrier(CLK_LOCAL_MEM_FENCE);
    if (sub_lane < 8) { l_red[tid] += l_red[tid + 8]; l_red[128 + tid] += l_red[128 + tid + 8]; } barrier(CLK_LOCAL_MEM_FENCE);
    if (sub_lane < 4) { l_red[tid] += l_red[tid + 4]; l_red[128 + tid] += l_red[128 + tid + 4]; } barrier(CLK_LOCAL_MEM_FENCE);
    if (sub_lane < 2) { l_red[tid] += l_red[tid + 2]; l_red[128 + tid] += l_red[128 + tid + 2]; } barrier(CLK_LOCAL_MEM_FENCE);
    if (sub_lane == 0 && row < HIDDEN_DIM) { float g = l_red[tid]+l_red[tid+1]; float u = l_red[128+tid]+l_red[128+tid+1]; ffn_act[row] = (g / (1.0f + native_exp(-g))) * u; }
}

kernel __attribute__((reqd_work_group_size(256, 1, 1)))
void op_argmax_host_f2(global AutonomousGpuStateF2* state, global float* arena, global int* tokens_io) {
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
void op_advance_prefill_f2(global AutonomousGpuStateF2* state, global const int* tokens_io) {
    int next_pos = state->token_position + 1;
    state->token_position = next_pos;
    if (next_pos < state->prompt_len) {
        state->current_token = tokens_io[next_pos];
    }
}
"""

proc checkCl(err: cl_int, ctxMsg: string) {.inline.} =
  if err != CL_SUCCESS:
    raise newException(IOError, "OpenCL failure [" & ctxMsg & "] code=" & $err)

proc resolveAsset(relPath: string): string =
  ## Resolves an asset path from CWD or relative to the executable directory.
  if fileExists(relPath): return relPath
  let candidate = getAppDir().parentDir() / relPath
  if fileExists(candidate): return candidate
  raise newException(IOError, "Required file not found: " & relPath)

proc buildProgramChecked(ctx: cl_context, dev: cl_device_id, src: string): cl_program =
  ## Compiles OpenCL C 2.0 source and surfaces driver diagnostics on failure.
  var err: cl_int
  var pStr = cstring(src)
  var pLen = src.len.csize_t
  let prog = clCreateProgramWithSource(ctx, 1, cast[cstringArray](addr pStr), addr pLen, addr err)
  checkCl(err, "clCreateProgramWithSource")
  let rc = clBuildProgram(prog, 1, addr dev, "-cl-std=CL2.0", nil, nil)
  if rc != CL_SUCCESS:
    var logSize: csize_t = 0
    discard clGetProgramBuildInfo(prog, dev, CL_PROGRAM_BUILD_LOG, 0, nil, addr logSize)
    var logBuf = newString(logSize)
    if logSize > 0:
      discard clGetProgramBuildInfo(prog, dev, CL_PROGRAM_BUILD_LOG, logSize, addr logBuf[0], nil)
    raise newException(IOError, fmt"OpenCL build error code={rc}:\n{logBuf}")
  result = prog

proc cleanToken*(s: string): string =
  ## Converts SentencePiece underscore markers and <0xXX> byte tokens to UTF-8 text.
  result = s.replace("\xE2\x96\x81", " ")
  if result.startsWith("<0x") and result.endsWith(">"):
    try:
      result = $chr(parseHexInt(result[3 .. ^2]))
    except CatchableError:
      discard

proc tokenize*(text: string, tokenMap: Table[string, int32]): seq[int32] =
  ## Greedy SentencePiece longest-match tokenizer with <0xXX> byte fallback.
  if text.len == 0: return @[]
  var formatted = text.replace(" ", "\xE2\x96\x81")
  if not formatted.startsWith("\xE2\x96\x81"):
    formatted = "\xE2\x96\x81" & formatted
  var i = 0
  while i < formatted.len:
    var matched = false
    for l in countdown(min(formatted.len - i, 32), 1):
      let sub = formatted[i ..< i + l]
      if tokenMap.hasKey(sub):
        result.add(tokenMap[sub])
        i += l
        matched = true
        break
    if not matched:
      let b = uint8(formatted[i])
      let hexTok = fmt"<0x{b:02X}>"
      result.add(if tokenMap.hasKey(hexTok): tokenMap[hexTok] else: 0'i32)
      i += 1

proc detokenize*(toks: seq[int32], vocab: seq[string]): string =
  ## Decodes generated token IDs up to EOS into UTF-8 text.
  for id in toks:
    if id == EOS_TOKEN_ID: break
    if id >= 0 and id < int32(vocab.len):
      result &= cleanToken(vocab[id])

proc buildChatPromptTokens*(userText, systemText: string, tokenMap: Table[string, int32]): seq[int32] =
  ## Encodes a user turn using TinyLlama's official <|system|>/<|user|>/<|assistant|> template.
  result = @[BOS_TOKEN_ID]
  result.add(tokenize("<|system|>\n" & systemText, tokenMap))
  result.add(EOS_TOKEN_ID)
  result.add(tokenize("\n<|user|>\n" & userText, tokenMap))
  result.add(EOS_TOKEN_ID)
  result.add(tokenize("\n<|assistant|>\n", tokenMap))

proc loadLayout(modelInfo: LlamaModelInfo): ModelLayoutStruct =
  ## Extracts byte offsets for all 22 TinyLlama transformer layers.
  template reqOff(name: string): uint64 =
    if not modelInfo.tensors.hasKey(name):
      raise newException(KeyError, "Missing GGUF tensor: " & name)
    modelInfo.dataOffset + modelInfo.tensors[name].offset

  result.off_embd = reqOff("token_embd.weight")
  result.off_out_norm = reqOff("output_norm.weight")
  result.off_lm_head = reqOff("output.weight")
  for l in 0 ..< NUM_LAYERS:
    result.attn_norm[l] = reqOff(fmt"blk.{l}.attn_norm.weight")
    result.attn_q[l]    = reqOff(fmt"blk.{l}.attn_q.weight")
    result.attn_k[l]    = reqOff(fmt"blk.{l}.attn_k.weight")
    result.attn_v[l]    = reqOff(fmt"blk.{l}.attn_v.weight")
    result.attn_out[l]  = reqOff(fmt"blk.{l}.attn_output.weight")
    result.ffn_norm[l]  = reqOff(fmt"blk.{l}.ffn_norm.weight")
    result.ffn_gate[l]  = reqOff(fmt"blk.{l}.ffn_gate.weight")
    result.ffn_up[l]    = reqOff(fmt"blk.{l}.ffn_up.weight")
    result.ffn_down[l]  = reqOff(fmt"blk.{l}.ffn_down.weight")

proc uploadWeightsToVram(hq: cl_command_queue, ctx: cl_context, modelPath: string, fileSize: uint64): cl_mem =
  ## Streams the Q8_0 GGUF weights file directly into GPU VRAM in 64 MB chunks.
  var err: cl_int
  result = clCreateBuffer(ctx, CL_MEM_READ_WRITE, csize_t(fileSize), nil, addr err)
  checkCl(err, "create weightsBuf")
  var fs = openFileStream(modelPath, fmRead)
  if fs.isNil:
    raise newException(IOError, "Cannot open model file: " & modelPath)
  defer: fs.close()
  const CHUNK = 64 * 1024 * 1024
  var chunkBuf = newSeq[uint8](CHUNK)
  var uploaded = 0'u64
  while uploaded < fileSize:
    let toRead = min(CHUNK, int(fileSize - uploaded))
    let got = fs.readData(addr chunkBuf[0], toRead)
    if got <= 0: break
    checkCl(clEnqueueWriteBuffer(hq, result, 1, csize_t(uploaded), csize_t(got), addr chunkBuf[0], 0, nil, nil), "upload weights")
    uploaded += uint64(got)
  checkCl(clFinish(hq), "finish weight upload")

proc initGpuEngine*(modelPath = DEFAULT_MODEL, kernelPath = DEFAULT_KERNEL): GpuEngine =
  ## Initializes OpenCL 2.0 context, device-side queue, VRAM weights, and F2 kernels.
  if not initOpenCL2():
    raise newException(IOError, "Failed to load OpenCL 2.0 runtime (OpenCL.dll)")

  let resolvedModel = resolveAsset(modelPath)
  let resolvedKernel = resolveAsset(kernelPath)

  var eng = GpuEngine()
  eng.modelInfo = inspectLlamaGguf(resolvedModel)
  eng.tokenMap = initTable[string, int32]()
  for idx, tok in eng.modelInfo.tokens:
    eng.tokenMap[tok] = int32(idx)

  var np: cl_uint = 0
  checkCl(clGetPlatformIDs(0, nil, addr np), "clGetPlatformIDs count")
  if np == 0: raise newException(IOError, "No OpenCL platforms found")
  var ps = newSeq[cl_platform_id](np)
  checkCl(clGetPlatformIDs(np, addr ps[0], nil), "clGetPlatformIDs")

  var foundDev = false
  for p in ps:
    var nd: cl_uint = 0
    if clGetDeviceIDs(p, CL_DEVICE_TYPE_GPU, 0, nil, addr nd) == CL_SUCCESS and nd > 0:
      var ds = newSeq[cl_device_id](nd)
      checkCl(clGetDeviceIDs(p, CL_DEVICE_TYPE_GPU, nd, addr ds[0], nil), "clGetDeviceIDs")
      eng.dev = ds[0]
      foundDev = true
      break
  if not foundDev:
    raise newException(IOError, "No OpenCL GPU device found")

  var devNameLen: csize_t = 0
  discard clGetDeviceInfo(eng.dev, CL_DEVICE_NAME, 0, nil, addr devNameLen)
  var nameBuf = newString(devNameLen)
  if devNameLen > 0:
    discard clGetDeviceInfo(eng.dev, CL_DEVICE_NAME, devNameLen, addr nameBuf[0], nil)
    eng.deviceName = nameBuf.strip(chars = {'\0', ' ', '\r', '\n'})

  var err: cl_int
  eng.ctx = clCreateContext(nil, 1, addr eng.dev, nil, nil, addr err)
  checkCl(err, "clCreateContext")
  eng.hq = clCreateCommandQueue(eng.ctx, eng.dev, 0, addr err)
  checkCl(err, "clCreateCommandQueue(host)")

  var qp: array[5, cl_queue_properties] = [
    CL_QUEUE_PROPERTIES.cl_queue_properties,
    (CL_QUEUE_ON_DEVICE or CL_QUEUE_ON_DEVICE_DEFAULT or CL_QUEUE_OUT_OF_ORDER_EXEC_MODE_ENABLE).cl_queue_properties,
    CL_QUEUE_SIZE.cl_queue_properties, 8388608.cl_queue_properties,
    0.cl_queue_properties
  ]
  eng.dq = clCreateCommandQueueWithProperties(eng.ctx, eng.dev, addr qp[0], addr err)
  checkCl(err, "clCreateCommandQueueWithProperties(on-device)")

  eng.layout = loadLayout(eng.modelInfo)
  eng.weightsBuf = uploadWeightsToVram(eng.hq, eng.ctx, resolvedModel, eng.modelInfo.fileSize)

  let src = readFile(resolvedKernel) & "\n" & TURBO_EXTRA_OPENCL
  eng.prog = buildProgramChecked(eng.ctx, eng.dev, src)

  template mkKernel(name: string): cl_kernel =
    let k = clCreateKernel(eng.prog, name.cstring, addr err)
    checkCl(err, "clCreateKernel " & name)
    k

  eng.kCtrlF2         = mkKernel("gpu_autonomous_controller_f2")
  eng.kEmb            = mkKernel("op_embed_f2")
  eng.kNorm           = mkKernel("op_rmsnorm_sep_f2")
  eng.kQkv            = mkKernel("op_qkv_sep_f2")
  eng.kRope           = mkKernel("op_rope_f2")
  eng.kAttn           = mkKernel("op_attn_f2")
  eng.kRes            = mkKernel("op_matmul_res_f2")
  eng.kSwi            = mkKernel("op_ffn_swiglu_sep_f2")
  eng.kNOut           = mkKernel("op_rmsnorm_out_f2")
  eng.kHead           = mkKernel("op_lm_head_f2")
  eng.kArg            = mkKernel("op_argmax_host_f2")
  eng.kAdvancePrefill = mkKernel("op_advance_prefill_f2")

  eng.bufState  = clCreateBuffer(eng.ctx, CL_MEM_READ_WRITE, sizeof(AutonomousGpuStateF2).csize_t, nil, addr err); checkCl(err, "bufState")
  eng.bufArena  = clCreateBuffer(eng.ctx, CL_MEM_READ_WRITE, (ARENA_FLOATS * 4).csize_t, nil, addr err); checkCl(err, "bufArena")
  eng.bufLayout = clCreateBuffer(eng.ctx, CL_MEM_READ_WRITE, sizeof(ModelLayoutStruct).csize_t, nil, addr err); checkCl(err, "bufLayout")
  eng.bufTokIO  = clCreateBuffer(eng.ctx, CL_MEM_READ_WRITE, (1024 * 4).csize_t, nil, addr err); checkCl(err, "bufTokIO")
  checkCl(clEnqueueWriteBuffer(eng.hq, eng.bufLayout, 1, 0, sizeof(ModelLayoutStruct).csize_t, addr eng.layout, 0, nil, nil), "write layout")
  result = eng

proc runAutonomous*(eng: GpuEngine, promptToks: seq[int32], maxNew: int32): GenerationResult =
  ## Runs prompt prefill + autoregressive decoding + EOS halt on the GPU in 1 single CPU launch.
  if promptToks.len == 0 or promptToks.len >= MAX_CONTEXT:
    raise newException(ValueError, fmt"Prompt token count must be in 1..{MAX_CONTEXT - 1}, got {promptToks.len}")

  var pToks = promptToks
  let maxAllowed = min(int32(pToks.len) - 1 + maxNew, int32(MAX_CONTEXT))
  checkCl(clEnqueueWriteBuffer(eng.hq, eng.bufTokIO, 1, 0, (pToks.len * 4).csize_t, addr pToks[0], 0, nil, nil), "write prompt")

  var st = AutonomousGpuStateF2(
    current_token: pToks[0],
    token_position: 0,
    max_tokens: maxAllowed,
    eos_token: EOS_TOKEN_ID,
    generation_finished: 0,
    prompt_len: int32(pToks.len),
    generated_count: 0
  )
  checkCl(clEnqueueWriteBuffer(eng.hq, eng.bufState, 1, 0, sizeof(AutonomousGpuStateF2).csize_t, addr st, 0, nil, nil), "write state")
  checkCl(clSetKernelArg(eng.kCtrlF2, 0, 8, addr eng.bufState), "arg0")
  checkCl(clSetKernelArg(eng.kCtrlF2, 1, 8, addr eng.bufArena), "arg1")
  checkCl(clSetKernelArg(eng.kCtrlF2, 2, 8, addr eng.weightsBuf), "arg2")
  checkCl(clSetKernelArg(eng.kCtrlF2, 3, 8, addr eng.bufLayout), "arg3")
  checkCl(clSetKernelArg(eng.kCtrlF2, 4, 8, addr eng.bufTokIO), "arg4")

  var g: csize_t = 1
  var l: csize_t = 1
  var ev: cl_event
  let t0 = getMonoTime()
  checkCl(clEnqueueNDRangeKernel(eng.hq, eng.kCtrlF2, 1, nil, addr g, addr l, 0, nil, addr ev), "launch autonomous")
  checkCl(clFinish(eng.hq), "finish autonomous")
  let t1 = getMonoTime()

  var evSt: cl_int = -1
  checkCl(clGetEventInfo(ev, CL_EVENT_COMMAND_EXECUTION_STATUS, 4, addr evSt, nil), "event status")
  discard clReleaseEvent(ev)
  if evSt != CL_COMPLETE:
    raise newException(IOError, fmt"Autonomous kernel event ended abnormally: status={evSt}")

  checkCl(clEnqueueReadBuffer(eng.hq, eng.bufState, 1, 0, sizeof(AutonomousGpuStateF2).csize_t, addr st, 0, nil, nil), "read state")
  if st.dispatches_failed != 0:
    raise newException(IOError, fmt"GPU dispatch failed count={st.dispatches_failed} stage={st.failed_stage} err={st.last_error_code}")

  var genToks = newSeq[int32](st.generated_count)
  if st.generated_count > 0:
    checkCl(clEnqueueReadBuffer(eng.hq, eng.bufTokIO, 1, (512 * 4).csize_t, (st.generated_count * 4).csize_t, addr genToks[0], 0, nil, nil), "read gen tokens")

  result = GenerationResult(
    tokens: genToks,
    text: detokenize(genToks, eng.modelInfo.tokens),
    elapsedMs: float64((t1 - t0).inMicroseconds) / 1000.0,
    cpuLaunches: 1,
    promptTokens: pToks.len,
    totalSteps: int(st.token_position),
    gpuDispatches: st.dispatches_enqueued,
    dispatchesFailed: st.dispatches_failed
  )

proc enqueueTurboStep(eng: GpuEngine, withLmHead: bool, launches: var int) =
  ## Enqueues one forward step through the optimized F2 kernels without host synchronization.
  var gEmb: csize_t = 2048; var lEmb: csize_t = 64
  var gQkv: csize_t = 20480; var l128: csize_t = 128
  var gRope: csize_t = 32; var l32: csize_t = 32
  var gAttn: csize_t = 1024; var gRes: csize_t = 16384; var gSwi: csize_t = 90112
  var g256: csize_t = 256; var gHead: csize_t = 256000
  var d2048 = 2048'i32; var d5632 = 5632'i32
  var oAtt = OFF_ATT; var oFfn = OFF_FFN

  checkCl(clSetKernelArg(eng.kEmb, 0, 8, addr eng.bufState), "emb0")
  checkCl(clSetKernelArg(eng.kEmb, 1, 8, addr eng.bufArena), "emb1")
  checkCl(clSetKernelArg(eng.kEmb, 2, 8, addr eng.weightsBuf), "emb2")
  checkCl(clSetKernelArg(eng.kEmb, 3, 8, addr eng.layout.off_embd), "emb3")
  checkCl(clEnqueueNDRangeKernel(eng.hq, eng.kEmb, 1, nil, addr gEmb, addr lEmb, 0, nil, nil), "enq emb")
  launches.inc

  for l in 0 ..< NUM_LAYERS:
    var lv = l.int32
    checkCl(clSetKernelArg(eng.kNorm, 0, 8, addr eng.bufArena), "n0")
    checkCl(clSetKernelArg(eng.kNorm, 1, 8, addr eng.weightsBuf), "n1")
    checkCl(clSetKernelArg(eng.kNorm, 2, 8, addr eng.layout.attn_norm[l]), "n2")
    checkCl(clEnqueueNDRangeKernel(eng.hq, eng.kNorm, 1, nil, addr g256, addr g256, 0, nil, nil), "enq norm1")

    checkCl(clSetKernelArg(eng.kQkv, 0, 8, addr eng.bufArena), "q0")
    checkCl(clSetKernelArg(eng.kQkv, 1, 8, addr eng.weightsBuf), "q1")
    checkCl(clSetKernelArg(eng.kQkv, 2, 8, addr eng.bufLayout), "q2")
    checkCl(clSetKernelArg(eng.kQkv, 3, 4, addr lv), "q3")
    checkCl(clEnqueueNDRangeKernel(eng.hq, eng.kQkv, 1, nil, addr gQkv, addr l128, 0, nil, nil), "enq qkv")

    checkCl(clSetKernelArg(eng.kRope, 0, 8, addr eng.bufState), "r0")
    checkCl(clSetKernelArg(eng.kRope, 1, 8, addr eng.bufArena), "r1")
    checkCl(clSetKernelArg(eng.kRope, 2, 4, addr lv), "r2")
    checkCl(clEnqueueNDRangeKernel(eng.hq, eng.kRope, 1, nil, addr gRope, addr l32, 0, nil, nil), "enq rope")

    checkCl(clSetKernelArg(eng.kAttn, 0, 8, addr eng.bufState), "a0")
    checkCl(clSetKernelArg(eng.kAttn, 1, 8, addr eng.bufArena), "a1")
    checkCl(clSetKernelArg(eng.kAttn, 2, 4, addr lv), "a2")
    checkCl(clEnqueueNDRangeKernel(eng.hq, eng.kAttn, 1, nil, addr gAttn, addr l32, 0, nil, nil), "enq attn")

    checkCl(clSetKernelArg(eng.kRes, 0, 8, addr eng.bufArena), "o0")
    checkCl(clSetKernelArg(eng.kRes, 1, 4, addr oAtt), "o1")
    checkCl(clSetKernelArg(eng.kRes, 2, 8, addr eng.weightsBuf), "o2")
    checkCl(clSetKernelArg(eng.kRes, 3, 8, addr eng.layout.attn_out[l]), "o3")
    checkCl(clSetKernelArg(eng.kRes, 4, 4, addr d2048), "o4")
    checkCl(clEnqueueNDRangeKernel(eng.hq, eng.kRes, 1, nil, addr gRes, addr l128, 0, nil, nil), "enq attn_out")

    checkCl(clSetKernelArg(eng.kNorm, 0, 8, addr eng.bufArena), "n20")
    checkCl(clSetKernelArg(eng.kNorm, 1, 8, addr eng.weightsBuf), "n21")
    checkCl(clSetKernelArg(eng.kNorm, 2, 8, addr eng.layout.ffn_norm[l]), "n22")
    checkCl(clEnqueueNDRangeKernel(eng.hq, eng.kNorm, 1, nil, addr g256, addr g256, 0, nil, nil), "enq norm2")

    checkCl(clSetKernelArg(eng.kSwi, 0, 8, addr eng.bufArena), "s0")
    checkCl(clSetKernelArg(eng.kSwi, 1, 8, addr eng.weightsBuf), "s1")
    checkCl(clSetKernelArg(eng.kSwi, 2, 8, addr eng.bufLayout), "s2")
    checkCl(clSetKernelArg(eng.kSwi, 3, 4, addr lv), "s3")
    checkCl(clEnqueueNDRangeKernel(eng.hq, eng.kSwi, 1, nil, addr gSwi, addr l128, 0, nil, nil), "enq swi")

    checkCl(clSetKernelArg(eng.kRes, 0, 8, addr eng.bufArena), "d0")
    checkCl(clSetKernelArg(eng.kRes, 1, 4, addr oFfn), "d1")
    checkCl(clSetKernelArg(eng.kRes, 2, 8, addr eng.weightsBuf), "d2")
    checkCl(clSetKernelArg(eng.kRes, 3, 8, addr eng.layout.ffn_down[l]), "d3")
    checkCl(clSetKernelArg(eng.kRes, 4, 4, addr d5632), "d4")
    checkCl(clEnqueueNDRangeKernel(eng.hq, eng.kRes, 1, nil, addr gRes, addr l128, 0, nil, nil), "enq down")
    launches += 8

  if withLmHead:
    checkCl(clSetKernelArg(eng.kNOut, 0, 8, addr eng.bufArena), "no0")
    checkCl(clSetKernelArg(eng.kNOut, 1, 8, addr eng.weightsBuf), "no1")
    checkCl(clSetKernelArg(eng.kNOut, 2, 8, addr eng.layout.off_out_norm), "no2")
    checkCl(clEnqueueNDRangeKernel(eng.hq, eng.kNOut, 1, nil, addr g256, addr g256, 0, nil, nil), "enq nout")

    checkCl(clSetKernelArg(eng.kHead, 0, 8, addr eng.bufArena), "h0")
    checkCl(clSetKernelArg(eng.kHead, 1, 8, addr eng.weightsBuf), "h1")
    checkCl(clSetKernelArg(eng.kHead, 2, 8, addr eng.layout.off_lm_head), "h2")
    checkCl(clEnqueueNDRangeKernel(eng.hq, eng.kHead, 1, nil, addr gHead, addr l128, 0, nil, nil), "enq head")

    checkCl(clSetKernelArg(eng.kArg, 0, 8, addr eng.bufState), "ag0")
    checkCl(clSetKernelArg(eng.kArg, 1, 8, addr eng.bufArena), "ag1")
    checkCl(clSetKernelArg(eng.kArg, 2, 8, addr eng.bufTokIO), "ag2")
    checkCl(clEnqueueNDRangeKernel(eng.hq, eng.kArg, 1, nil, addr g256, addr g256, 0, nil, nil), "enq arg")
    launches += 3
  else:
    var g1: csize_t = 1; var l1: csize_t = 1
    checkCl(clSetKernelArg(eng.kAdvancePrefill, 0, 8, addr eng.bufState), "ap0")
    checkCl(clSetKernelArg(eng.kAdvancePrefill, 1, 8, addr eng.bufTokIO), "ap1")
    checkCl(clEnqueueNDRangeKernel(eng.hq, eng.kAdvancePrefill, 1, nil, addr g1, addr l1, 0, nil, nil), "enq adv")
    launches.inc

proc runTurbo*(eng: GpuEngine, promptToks: seq[int32], maxNew: int32, stopOnEos = true): GenerationResult =
  ## Executes prefill + decode in GPU-resident host-burst mode (~106 tok/s), checking EOS in small chunks when enabled.
  if promptToks.len == 0 or promptToks.len >= MAX_CONTEXT:
    raise newException(ValueError, fmt"Prompt token count must be in 1..{MAX_CONTEXT - 1}, got {promptToks.len}")

  var pToks = promptToks
  let maxStepsGen = min(int(maxNew), MAX_CONTEXT - pToks.len + 1)
  checkCl(clEnqueueWriteBuffer(eng.hq, eng.bufTokIO, 1, 0, (pToks.len * 4).csize_t, addr pToks[0], 0, nil, nil), "write prompt turbo")
  var st = AutonomousGpuStateF2(
    current_token: pToks[0],
    token_position: 0,
    max_tokens: int32(pToks.len - 1 + maxStepsGen),
    eos_token: EOS_TOKEN_ID,
    prompt_len: int32(pToks.len)
  )
  checkCl(clEnqueueWriteBuffer(eng.hq, eng.bufState, 1, 0, sizeof(AutonomousGpuStateF2).csize_t, addr st, 0, nil, nil), "write state turbo")
  checkCl(clFinish(eng.hq), "sync pre-turbo")

  var launches = 0
  let t0 = getMonoTime()

  # Prefill phase: skip LM Head and ArgMax for the first promptLen - 1 tokens.
  for _ in 0 ..< (pToks.len - 1):
    enqueueTurboStep(eng, withLmHead = false, launches)

  var collected: seq[int32] = @[]
  if not stopOnEos:
    for _ in 0 ..< maxStepsGen:
      enqueueTurboStep(eng, withLmHead = true, launches)
    checkCl(clFinish(eng.hq), "finish turbo burst")
    collected = newSeq[int32](maxStepsGen)
    checkCl(clEnqueueReadBuffer(eng.hq, eng.bufTokIO, 1, (512 * 4).csize_t, (maxStepsGen * 4).csize_t, addr collected[0], 0, nil, nil), "read turbo")
  else:
    const CHUNK_TOKS = 8
    var doneCount = 0
    while doneCount < maxStepsGen:
      let batch = min(CHUNK_TOKS, maxStepsGen - doneCount)
      for _ in 0 ..< batch:
        enqueueTurboStep(eng, withLmHead = true, launches)
      checkCl(clFinish(eng.hq), "finish turbo chunk")
      var chunk = newSeq[int32](batch)
      checkCl(clEnqueueReadBuffer(eng.hq, eng.bufTokIO, 1, ((512 + doneCount) * 4).csize_t, (batch * 4).csize_t, addr chunk[0], 0, nil, nil), "read turbo chunk")
      var hitEos = false
      for tok in chunk:
        collected.add(tok)
        if tok == EOS_TOKEN_ID:
          hitEos = true
          break
      doneCount += batch
      if hitEos: break

  let t1 = getMonoTime()
  result = GenerationResult(
    tokens: collected,
    text: detokenize(collected, eng.modelInfo.tokens),
    elapsedMs: float64((t1 - t0).inMicroseconds) / 1000.0,
    cpuLaunches: launches,
    promptTokens: pToks.len,
    totalSteps: (pToks.len - 1) + collected.len,
    gpuDispatches: 0,
    dispatchesFailed: 0
  )

proc printResult(label: string, r: GenerationResult, showTokens = false) =
  let tpsTotal = float64(r.totalSteps) * 1000.0 / max(r.elapsedMs, 1e-6)
  let tpsGen   = float64(r.tokens.len) * 1000.0 / max(r.elapsedMs, 1e-6)
  echo fmt"[{label}] cpu_launches={r.cpuLaunches} prompt={r.promptTokens} gen={r.tokens.len} steps={r.totalSteps} time={r.elapsedMs:.2f} ms ({tpsTotal:.1f} step/s, {tpsGen:.1f} gen tok/s)"
  if showTokens:
    echo "  Token IDs: ", r.tokens
  echo "  Resposta : ", r.text

proc runBench*(eng: GpuEngine) =
  ## Benchmarks Autonomous (1 CPU launch) and Turbo (zero-sync burst) modes end-to-end.
  echo fmt"=== Benchmark GPU ({eng.deviceName}) ==="
  discard eng.runTurbo(@[BOS_TOKEN_ID], 2, stopOnEos = false)

  let rAutoEos = eng.runAutonomous(@[BOS_TOKEN_ID], 32)
  printResult("Autonomous BOS->EOS (1 CPU Launch)", rAutoEos, showTokens = true)

  let pChat = buildChatPromptTokens("What is the capital of France? Answer in one short sentence.", DEFAULT_SYSTEM, eng.tokenMap)
  let rAutoChat = eng.runAutonomous(pChat, 64)
  printResult("Autonomous Chat E2E (1 CPU Launch)", rAutoChat)

  let rTurboChat = eng.runTurbo(pChat, 64, stopOnEos = true)
  printResult("Turbo Chat E2E (8-tok burst)", rTurboChat)

  let rTurbo32 = eng.runTurbo(@[BOS_TOKEN_ID], 32, stopOnEos = false)
  let rTurbo64 = eng.runTurbo(@[BOS_TOKEN_ID], 64, stopOnEos = false)
  echo fmt"[Turbo Zero-Sync Burst 32 tok] {rTurbo32.elapsedMs:.2f} ms ({rTurbo32.elapsedMs/32.0:.2f} ms/tok = {32000.0/rTurbo32.elapsedMs:.1f} tok/s)"
  echo fmt"[Turbo Zero-Sync Burst 64 tok] {rTurbo64.elapsedMs:.2f} ms ({rTurbo64.elapsedMs/64.0:.2f} ms/tok = {64000.0/rTurbo64.elapsedMs:.1f} tok/s)"

proc runChatRepl*(eng: GpuEngine, mode: RunMode, systemPrompt: string, maxNew: int32) =
  ## Interactive CLI chat loop executing each turn entirely on the GPU.
  echo fmt"Chat GPU pronto ({eng.deviceName} | modo={mode} | max-tokens={maxNew}). Digite 'exit' ou 'quit' para sair."
  while true:
    stdout.write("\nVoce> ")
    stdout.flushFile()
    var line: string
    try:
      if not stdin.readLine(line): break
    except EOFError:
      break
    let q = line.strip()
    if q.len == 0: continue
    if q.toLowerAscii in ["exit", "quit", "/exit", "/quit"]: break
    let toks = buildChatPromptTokens(q, systemPrompt, eng.tokenMap)
    let res =
      if mode == rmAutonomous: eng.runAutonomous(toks, maxNew)
      else: eng.runTurbo(toks, maxNew, stopOnEos = true)
    let tps = float64(res.totalSteps) * 1000.0 / max(res.elapsedMs, 1e-6)
    echo fmt"IA ({res.elapsedMs:.1f} ms | {tps:.1f} tok/s | CPU launches={res.cpuLaunches})> {res.text}"

proc printUsage() =
  echo """
Uso: gpu_ai_autonomous [opcoes]
  --mode:autonomous|turbo   Modo de execucao (padrao: autonomous = 1 unico CPU launch)
  --prompt:"..."            Executa um prompt usando template de chat TinyLlama
  --raw:"..."               Executa texto bruto sem template de chat
  --system:"..."            System prompt customizado
  --max-tokens:N            Maximo de novos tokens gerados (padrao: 128)
  --model:<caminho>         Caminho do GGUF (padrao: models/tinyllama-1.1b-chat-v1.0.Q8_0.gguf)
  --bench                   Executa benchmark Autonomous vs Turbo
  --chat                    Modo chat interativo no terminal
  --help, -h                Exibe esta ajuda
"""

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
        else:
          echo "[ERRO] Modo invalido: ", val; quit(1)
      of "prompt", "p": promptText = val
      of "raw": rawText = val
      of "system": systemText = val
      of "max-tokens": maxTokens = int32(parseInt(val))
      of "model", "m": modelPath = val
      of "bench": doBench = true
      of "chat": doChat = true
      of "help", "h": printUsage(); quit(0)
      else:
        echo "[ERRO] Opcao desconhecida: ", key; printUsage(); quit(1)
    of cmdArgument:
      if promptText.len == 0: promptText = key
    of cmdEnd: discard

  if not doBench and not doChat and promptText.len == 0 and rawText.len == 0:
    doBench = true

  let eng = initGpuEngine(modelPath)
  echo fmt"[GPU] {eng.deviceName} | Modelo={modelPath} | VRAM Weights={eng.modelInfo.fileSize div (1024*1024)} MB"

  if doBench:
    eng.runBench()
  if rawText.len > 0:
    let toks = @[BOS_TOKEN_ID] & tokenize(rawText, eng.tokenMap)
    let res = if mode == rmAutonomous: eng.runAutonomous(toks, maxTokens) else: eng.runTurbo(toks, maxTokens, true)
    printResult(fmt"Raw ({mode})", res)
  if promptText.len > 0:
    let toks = buildChatPromptTokens(promptText, systemText, eng.tokenMap)
    let res = if mode == rmAutonomous: eng.runAutonomous(toks, maxTokens) else: eng.runTurbo(toks, maxTokens, true)
    printResult(fmt"Chat ({mode})", res)
  if doChat:
    eng.runChatRepl(mode, systemText, maxTokens)
