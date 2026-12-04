// ==============================================================================
// GPU-LLM-011 Fase F3: Persistent Cooperative Megakernel 100% GPU (TinyLlama-1.1B)
// Sincronizacao cooperativa via barreira global atomica + volatile (RDNA2 glc L2 coherent)
// ==============================================================================

#define DIM 2048
#define HIDDEN_DIM 5632
#define NUM_HEADS 32
#define NUM_KV_HEADS 4
#define HEAD_DIM 64
#define KV_DIM 256
#define VOCAB_SIZE 32000
#define MAX_CONTEXT 512
#define NUM_LAYERS 22

#define OFF_X          0
#define OFF_NORM       2048
#define OFF_Q          4096
#define OFF_K          6144
#define OFF_V          6400
#define OFF_ATT        6656
#define OFF_FFN        8704
#define OFF_LOGITS     14336
#define OFF_PART_VAL   46336
#define OFF_PART_IDX   46592
#define OFF_KV         47104

typedef struct {
    ulong off_embd;
    ulong off_out_norm;
    ulong off_lm_head;
    ulong attn_norm[NUM_LAYERS];
    ulong attn_q[NUM_LAYERS];
    ulong attn_k[NUM_LAYERS];
    ulong attn_v[NUM_LAYERS];
    ulong attn_out[NUM_LAYERS];
    ulong ffn_norm[NUM_LAYERS];
    ulong ffn_gate[NUM_LAYERS];
    ulong ffn_up[NUM_LAYERS];
    ulong ffn_down[NUM_LAYERS];
} ModelLayoutStruct;

typedef struct {
    int current_token;
    int token_position;
    int max_tokens;
    int eos_token;
    int generation_finished;
    int prompt_len;
    int generated_count;
    int total_engine_dispatches;
    int bar_count;
    int bar_sense;
    int timed_out;
    int reserved;
} PersistentGpuState;

inline float half_to_float(ushort h) {
    uint sign = ((uint)h & 0x8000u) << 16;
    uint exp  = ((uint)h & 0x7C00u) >> 10;
    uint mant = ((uint)h & 0x03FFu);
    if (exp == 0) {
        if (mant == 0) return as_float(sign);
        while ((mant & 0x0400u) == 0) { mant <<= 1; exp--; }
        exp++;
        mant &= ~0x0400u;
    } else if (exp == 31) {
        return as_float(sign | 0x7F800000u | (mant << 13));
    }
    exp = exp + (127 - 15);
    return as_float(sign | (exp << 23) | (mant << 13));
}

inline bool coop_barrier(
    global PersistentGpuState* state,
    int* local_sense,
    int num_wgs
) {
    barrier(CLK_LOCAL_MEM_FENCE);
    atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_seq_cst, memory_scope_device);
    if (get_local_id(0) == 0) {
        *local_sense = 1 - *local_sense;
        int target = *local_sense;
        global atomic_int* cnt = (global atomic_int*)(&state->bar_count);
        global atomic_int* sen = (global atomic_int*)(&state->bar_sense);
        global atomic_int* tout = (global atomic_int*)(&state->timed_out);
        int arrived = atomic_fetch_add_explicit(cnt, 1, memory_order_seq_cst, memory_scope_device);
        if (arrived == num_wgs - 1) {
            atomic_store_explicit(cnt, 0, memory_order_seq_cst, memory_scope_device);
            atomic_store_explicit(sen, target, memory_order_seq_cst, memory_scope_device);
        } else {
            int spins = 0;
            while (atomic_load_explicit(sen, memory_order_seq_cst, memory_scope_device) != target) {
                spins++;
                if (spins > 1000000) {
                    atomic_store_explicit(tout, get_group_id(0) + 1, memory_order_relaxed, memory_scope_device);
                    break;
                }
            }
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_seq_cst, memory_scope_device);
    return state->timed_out == 0;
}

inline void rmsnorm_coop_wg0(
    global float* arena,
    global const uchar* weights_vram,
    ulong weight_off,
    int wid,
    int tid,
    local float* l_red
) {
    if (wid == 0) {
        global const float* x = arena + OFF_X;
        global float* nx = arena + OFF_NORM;
        float sq = 0.0f;
        for (int i = tid; i < DIM; i += 128) {
            float v = x[i];
            sq += v * v;
        }
        l_red[tid] = sq;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int s = 64; s > 0; s >>= 1) {
            if (tid < s) l_red[tid] += l_red[tid + s];
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        float scale = rsqrt((l_red[0] / (float)DIM) + 1e-5f);
        global const float* w = (global const float*)(weights_vram + weight_off);
        for (int i = tid; i < DIM; i += 128) {
            nx[i] = (x[i] * scale) * w[i];
        }
    }
}

kernel __attribute__((reqd_work_group_size(128, 1, 1)))
void persistent_tinyllama_megakernel(
    global PersistentGpuState* state,
    global float* arena,
    global const uchar* weights_vram,
    global const ModelLayoutStruct* layout,
    global int* tokens_io
) {
    local float l_red[256];
    local float l_scores[MAX_CONTEXT];
    local float l_att_max;
    local float l_att_sum;
    local float l_mv[128];
    local int   l_mi[128];

    int wid = get_group_id(0);
    int num_wgs = get_num_groups(0);
    int tid = get_local_id(0);
    int local_sense = 0;

    int row_pair = tid >> 4;
    int sub_lane = tid & 15;
    int pair_stride = num_wgs * 8;
    int global_pair_base = wid * 8 + row_pair;

    while (true) {
        int cur_tok = state->current_token;
        int pos = state->token_position;
        int prompt_len = state->prompt_len;
        int max_tokens = state->max_tokens;
        int eos_tok = state->eos_token;

        if (state->generation_finished != 0 || pos >= max_tokens) break;
        if (wid == 0 && tid == 0) state->total_engine_dispatches++;

        // 1. Embedding Q8_0
        {
            const ulong block_base = layout->off_embd + (ulong)cur_tok * 64ul * 34ul;
            int gtid = wid * 128 + tid;
            int stride = num_wgs * 128;
            for (int d = gtid; d < DIM; d += stride) {
                int b = d >> 5;
                int idx = d & 31;
                global const uchar* bp = weights_vram + block_base + (ulong)b * 34ul;
                float scale = half_to_float((ushort)bp[0] | ((ushort)bp[1] << 8));
                char q = (char)bp[2 + idx];
                arena[OFF_X + d] = (float)q * scale;
            }
        }
        if (!coop_barrier(state, &local_sense, num_wgs)) return;

        // 2. 22 Transformer layers
        for (int l = 0; l < NUM_LAYERS; l++) {
            rmsnorm_coop_wg0(arena, weights_vram, layout->attn_norm[l], wid, tid, l_red);
            if (!coop_barrier(state, &local_sense, num_wgs)) return;

            // QKV MatMul
            {
                global float* nx = arena + OFF_NORM;
                const int blocks = DIM >> 5;
                const ulong row_bytes = (ulong)blocks * 34ul;
                int blk_grp = sub_lane >> 1;
                int sub = sub_lane & 1;

                for (int pair_idx = global_pair_base; pair_idx < 1280; pair_idx += pair_stride) {
                    int row0 = pair_idx * 2;
                    global const uchar* rp0;
                    global float* out_ptr;
                    int local_row0;
                    if (row0 < 2048) {
                        local_row0 = row0; rp0 = weights_vram + layout->attn_q[l] + (ulong)local_row0 * row_bytes; out_ptr = arena + OFF_Q;
                    } else if (row0 < 2304) {
                        local_row0 = row0 - 2048; rp0 = weights_vram + layout->attn_k[l] + (ulong)local_row0 * row_bytes; out_ptr = arena + OFF_K;
                    } else {
                        local_row0 = row0 - 2304; rp0 = weights_vram + layout->attn_v[l] + (ulong)local_row0 * row_bytes; out_ptr = arena + OFF_V;
                    }
                    global const uchar* rp1 = rp0 + row_bytes;
                    float sum0 = 0.0f, sum1 = 0.0f;
                    for (int b = blk_grp; b < blocks; b += 8) {
                        int xb = (b << 5) + (sub << 4);
                        float4 x0v = vload4(0, nx + xb);
                        float4 x1v = vload4(0, nx + xb + 4);
                        float4 x2v = vload4(0, nx + xb + 8);
                        float4 x3v = vload4(0, nx + xb + 12);
                        float x0=x0v.s0,x1=x0v.s1,x2=x0v.s2,x3=x0v.s3,x4=x1v.s0,x5=x1v.s1,x6=x1v.s2,x7=x1v.s3;
                        float x8=x2v.s0,x9=x2v.s1,x10=x2v.s2,x11=x2v.s3,x12=x3v.s0,x13=x3v.s1,x14=x3v.s2,x15=x3v.s3;

                        global const uchar* bp0 = rp0 + (ulong)b * 34ul;
                        float d0 = half_to_float((ushort)bp0[0] | ((ushort)bp0[1] << 8));
                        char16 q0 = vload16(0, (global const char*)(bp0 + 2 + sub * 16));
                        sum0 += d0 * ((float)q0.s0*x0  + (float)q0.s1*x1  + (float)q0.s2*x2  + (float)q0.s3*x3
                                    + (float)q0.s4*x4  + (float)q0.s5*x5  + (float)q0.s6*x6  + (float)q0.s7*x7
                                    + (float)q0.s8*x8  + (float)q0.s9*x9  + (float)q0.sa*x10 + (float)q0.sb*x11
                                    + (float)q0.sc*x12 + (float)q0.sd*x13 + (float)q0.se*x14 + (float)q0.sf*x15);

                        global const uchar* bp1 = rp1 + (ulong)b * 34ul;
                        float d1 = half_to_float((ushort)bp1[0] | ((ushort)bp1[1] << 8));
                        char16 q1 = vload16(0, (global const char*)(bp1 + 2 + sub * 16));
                        sum1 += d1 * ((float)q1.s0*x0  + (float)q1.s1*x1  + (float)q1.s2*x2  + (float)q1.s3*x3
                                    + (float)q1.s4*x4  + (float)q1.s5*x5  + (float)q1.s6*x6  + (float)q1.s7*x7
                                    + (float)q1.s8*x8  + (float)q1.s9*x9  + (float)q1.sa*x10 + (float)q1.sb*x11
                                    + (float)q1.sc*x12 + (float)q1.sd*x13 + (float)q1.se*x14 + (float)q1.sf*x15);
                    }
                    l_red[tid] = sum0; l_red[128 + tid] = sum1; barrier(CLK_LOCAL_MEM_FENCE);
                    if (sub_lane < 8) { l_red[tid] += l_red[tid + 8]; l_red[128 + tid] += l_red[128 + tid + 8]; } barrier(CLK_LOCAL_MEM_FENCE);
                    if (sub_lane < 4) { l_red[tid] += l_red[tid + 4]; l_red[128 + tid] += l_red[128 + tid + 4]; } barrier(CLK_LOCAL_MEM_FENCE);
                    if (sub_lane < 2) { l_red[tid] += l_red[tid + 2]; l_red[128 + tid] += l_red[128 + tid + 2]; } barrier(CLK_LOCAL_MEM_FENCE);
                    if (sub_lane == 0) { out_ptr[local_row0] = l_red[tid]+l_red[tid+1]; out_ptr[local_row0+1] = l_red[128+tid]+l_red[128+tid+1]; }
                    barrier(CLK_LOCAL_MEM_FENCE);
                }
            }
            if (!coop_barrier(state, &local_sense, num_wgs)) return;

            // RoPE + KV Cache write
            if (wid == 0 && tid < NUM_HEADS) {
                int h = tid;
                global float* q = arena + OFF_Q;
                global float* k = arena + OFF_K;
                global float* v = arena + OFF_V;
                global float* kv = arena + OFF_KV;
                int q_off = h * HEAD_DIM;
                for (int i = 0; i < HEAD_DIM; i += 2) {
                    float freq = native_powr(10000.0f, -(float)i / (float)HEAD_DIM);
                    float th = (float)pos * freq;
                    float c = cos(th); float s = sin(th);
                    float v0 = q[q_off + i]; float v1 = q[q_off + i + 1];
                    q[q_off + i] = v0 * c - v1 * s; q[q_off + i + 1] = v0 * s + v1 * c;
                }
                if (h < NUM_KV_HEADS) {
                    int k_off = h * HEAD_DIM;
                    for (int i = 0; i < HEAD_DIM; i += 2) {
                        float freq = native_powr(10000.0f, -(float)i / (float)HEAD_DIM);
                        float th = (float)pos * freq;
                        float c = cos(th); float s = sin(th);
                        float k0 = k[k_off + i]; float k1 = k[k_off + i + 1];
                        k[k_off + i] = k0 * c - k1 * s; k[k_off + i + 1] = k0 * s + k1 * c;
                    }
                    ulong kv_dim = (ulong)(NUM_KV_HEADS * HEAD_DIM);
                    ulong lk = (ulong)l * 2ul * (ulong)MAX_CONTEXT * kv_dim;
                    ulong lv = lk + (ulong)MAX_CONTEXT * kv_dim;
                    ulong kd = lk + (ulong)pos * kv_dim + (ulong)k_off;
                    ulong vd = lv + (ulong)pos * kv_dim + (ulong)k_off;
                    for (int i = 0; i < HEAD_DIM; i++) { kv[kd + (ulong)i] = k[k_off + i]; kv[vd + (ulong)i] = v[k_off + i]; }
                }
            }
            if (!coop_barrier(state, &local_sense, num_wgs)) return;

            // GQA Attention
            for (int hq = wid; hq < NUM_HEADS; hq += num_wgs) {
                int hkv = hq / 8, q_off = hq * HEAD_DIM, kv_head_off = hkv * HEAD_DIM;
                ulong kv_dim = (ulong)(NUM_KV_HEADS * HEAD_DIM);
                ulong lk = (ulong)l * 2ul * (ulong)MAX_CONTEXT * kv_dim;
                ulong lv = lk + (ulong)MAX_CONTEXT * kv_dim;
                global float* q = arena + OFF_Q;
                global float* kv = arena + OFF_KV;
                global float* att_out = arena + OFF_ATT;

                int np = pos + 1;
                if (np > MAX_CONTEXT) np = MAX_CONTEXT;
                for (int p = tid; p < np; p += 128) {
                    ulong pk = lk + (ulong)p * kv_dim + (ulong)kv_head_off;
                    float dot = 0.0f;
                    for (int i = 0; i < HEAD_DIM; i++) dot += q[q_off + i] * kv[pk + (ulong)i];
                    l_scores[p] = dot * 0.125f;
                }
                barrier(CLK_LOCAL_MEM_FENCE);
                float lm = -1e9f; for (int p = tid; p < np; p += 128) if (l_scores[p] > lm) lm = l_scores[p];
                l_red[tid] = lm; barrier(CLK_LOCAL_MEM_FENCE);
                for (int s = 64; s > 0; s >>= 1) { if (tid < s && l_red[tid + s] > l_red[tid]) l_red[tid] = l_red[tid + s]; barrier(CLK_LOCAL_MEM_FENCE); }
                if (tid == 0) l_att_max = l_red[0]; barrier(CLK_LOCAL_MEM_FENCE);
                float ls = 0.0f; for (int p = tid; p < np; p += 128) { float e = native_exp(l_scores[p] - l_att_max); l_scores[p] = e; ls += e; }
                l_red[tid] = ls; barrier(CLK_LOCAL_MEM_FENCE);
                for (int s = 64; s > 0; s >>= 1) { if (tid < s) l_red[tid] += l_red[tid + s]; barrier(CLK_LOCAL_MEM_FENCE); }
                if (tid == 0) l_att_sum = l_red[0]; barrier(CLK_LOCAL_MEM_FENCE);
                float inv = 1.0f / (l_att_sum + 1e-6f);
                for (int p = tid; p < np; p += 128) l_scores[p] *= inv;
                barrier(CLK_LOCAL_MEM_FENCE);
                if (tid < HEAD_DIM) {
                    float acc = 0.0f;
                    for (int p = 0; p < np; p++) acc += l_scores[p] * kv[lv + (ulong)p * kv_dim + (ulong)kv_head_off + (ulong)tid];
                    att_out[q_off + tid] = acc;
                }
                barrier(CLK_LOCAL_MEM_FENCE);
            }
            if (!coop_barrier(state, &local_sense, num_wgs)) return;

            // Attn Out + Residual
            {
                global float* x_buf = arena + OFF_X;
                global float* in_buf = arena + OFF_ATT;
                const int blocks = DIM >> 5;
                const ulong row_bytes = (ulong)blocks * 34ul;
                int blk_grp = sub_lane >> 1, sub = sub_lane & 1;

                for (int pair_idx = global_pair_base; pair_idx < 1024; pair_idx += pair_stride) {
                    int row0 = pair_idx * 2;
                    global const uchar* rp0 = weights_vram + layout->attn_out[l] + (ulong)row0 * row_bytes;
                    global const uchar* rp1 = rp0 + row_bytes;
                    float sum0 = 0.0f, sum1 = 0.0f;
                    for (int b = blk_grp; b < blocks; b += 8) {
                        int xb = (b << 5) + (sub << 4);
                        float4 x0v = vload4(0, in_buf + xb);
                        float4 x1v = vload4(0, in_buf + xb + 4);
                        float4 x2v = vload4(0, in_buf + xb + 8);
                        float4 x3v = vload4(0, in_buf + xb + 12);
                        float x0=x0v.s0,x1=x0v.s1,x2=x0v.s2,x3=x0v.s3,x4=x1v.s0,x5=x1v.s1,x6=x1v.s2,x7=x1v.s3;
                        float x8=x2v.s0,x9=x2v.s1,x10=x2v.s2,x11=x2v.s3,x12=x3v.s0,x13=x3v.s1,x14=x3v.s2,x15=x3v.s3;

                        global const uchar* bp0 = rp0 + (ulong)b * 34ul;
                        float d0 = half_to_float((ushort)bp0[0] | ((ushort)bp0[1] << 8));
                        char16 q0 = vload16(0, (global const char*)(bp0 + 2 + sub * 16));
                        sum0 += d0 * ((float)q0.s0*x0+(float)q0.s1*x1+(float)q0.s2*x2+(float)q0.s3*x3+(float)q0.s4*x4+(float)q0.s5*x5+(float)q0.s6*x6+(float)q0.s7*x7
                                    + (float)q0.s8*x8+(float)q0.s9*x9+(float)q0.sa*x10+(float)q0.sb*x11+(float)q0.sc*x12+(float)q0.sd*x13+(float)q0.se*x14+(float)q0.sf*x15);

                        global const uchar* bp1 = rp1 + (ulong)b * 34ul;
                        float d1 = half_to_float((ushort)bp1[0] | ((ushort)bp1[1] << 8));
                        char16 q1 = vload16(0, (global const char*)(bp1 + 2 + sub * 16));
                        sum1 += d1 * ((float)q1.s0*x0+(float)q1.s1*x1+(float)q1.s2*x2+(float)q1.s3*x3+(float)q1.s4*x4+(float)q1.s5*x5+(float)q1.s6*x6+(float)q1.s7*x7
                                    + (float)q1.s8*x8+(float)q1.s9*x9+(float)q1.sa*x10+(float)q1.sb*x11+(float)q1.sc*x12+(float)q1.sd*x13+(float)q1.se*x14+(float)q1.sf*x15);
                    }
                    l_red[tid] = sum0; l_red[128 + tid] = sum1; barrier(CLK_LOCAL_MEM_FENCE);
                    if (sub_lane < 8) { l_red[tid] += l_red[tid + 8]; l_red[128 + tid] += l_red[128 + tid + 8]; } barrier(CLK_LOCAL_MEM_FENCE);
                    if (sub_lane < 4) { l_red[tid] += l_red[tid + 4]; l_red[128 + tid] += l_red[128 + tid + 4]; } barrier(CLK_LOCAL_MEM_FENCE);
                    if (sub_lane < 2) { l_red[tid] += l_red[tid + 2]; l_red[128 + tid] += l_red[128 + tid + 2]; } barrier(CLK_LOCAL_MEM_FENCE);
                    if (sub_lane == 0) { x_buf[row0] += l_red[tid]+l_red[tid+1]; x_buf[row0+1] += l_red[128+tid]+l_red[128+tid+1]; }
                    barrier(CLK_LOCAL_MEM_FENCE);
                }
            }
            if (!coop_barrier(state, &local_sense, num_wgs)) return;

            rmsnorm_coop_wg0(arena, weights_vram, layout->ffn_norm[l], wid, tid, l_red);
            if (!coop_barrier(state, &local_sense, num_wgs)) return;

            // Fused Gate + Up + SwiGLU
            {
                global float* nx = arena + OFF_NORM;
                global float* ffn_act = arena + OFF_FFN;
                const int blocks = DIM >> 5;
                const ulong rb = (ulong)blocks * 34ul;
                int bg = sub_lane >> 1, sub = sub_lane & 1;
                int row_stride = num_wgs * 8;
                int row_start = wid * 8 + row_pair;

                for (int row = row_start; row < HIDDEN_DIM; row += row_stride) {
                    global const uchar* rpg = weights_vram + layout->ffn_gate[l] + (ulong)row * rb;
                    global const uchar* rpu = weights_vram + layout->ffn_up[l]   + (ulong)row * rb;
                    float sg = 0.0f, su = 0.0f;
                    for (int b = bg; b < blocks; b += 8) {
                        int xb = (b << 5) + (sub << 4);
                        float4 x0v = vload4(0, nx + xb);
                        float4 x1v = vload4(0, nx + xb + 4);
                        float4 x2v = vload4(0, nx + xb + 8);
                        float4 x3v = vload4(0, nx + xb + 12);
                        float x0=x0v.s0,x1=x0v.s1,x2=x0v.s2,x3=x0v.s3,x4=x1v.s0,x5=x1v.s1,x6=x1v.s2,x7=x1v.s3;
                        float x8=x2v.s0,x9=x2v.s1,x10=x2v.s2,x11=x2v.s3,x12=x3v.s0,x13=x3v.s1,x14=x3v.s2,x15=x3v.s3;

                        global const uchar* bpg = rpg + (ulong)b * 34ul;
                        float dg = half_to_float((ushort)bpg[0] | ((ushort)bpg[1] << 8));
                        char16 qg = vload16(0, (global const char*)(bpg + 2 + sub * 16));
                        sg += dg * ((float)qg.s0*x0+(float)qg.s1*x1+(float)qg.s2*x2+(float)qg.s3*x3+(float)qg.s4*x4+(float)qg.s5*x5+(float)qg.s6*x6+(float)qg.s7*x7
                                  + (float)qg.s8*x8+(float)qg.s9*x9+(float)qg.sa*x10+(float)qg.sb*x11+(float)qg.sc*x12+(float)qg.sd*x13+(float)qg.se*x14+(float)qg.sf*x15);

                        global const uchar* bpu = rpu + (ulong)b * 34ul;
                        float du = half_to_float((ushort)bpu[0] | ((ushort)bpu[1] << 8));
                        char16 qu = vload16(0, (global const char*)(bpu + 2 + sub * 16));
                        su += du * ((float)qu.s0*x0+(float)qu.s1*x1+(float)qu.s2*x2+(float)qu.s3*x3+(float)qu.s4*x4+(float)qu.s5*x5+(float)qu.s6*x6+(float)qu.s7*x7
                                  + (float)qu.s8*x8+(float)qu.s9*x9+(float)qu.sa*x10+(float)qu.sb*x11+(float)qu.sc*x12+(float)qu.sd*x13+(float)qu.se*x14+(float)qu.sf*x15);
                    }
                    l_red[tid] = sg; l_red[128 + tid] = su; barrier(CLK_LOCAL_MEM_FENCE);
                    if (sub_lane < 8) { l_red[tid] += l_red[tid + 8]; l_red[128 + tid] += l_red[128 + tid + 8]; } barrier(CLK_LOCAL_MEM_FENCE);
                    if (sub_lane < 4) { l_red[tid] += l_red[tid + 4]; l_red[128 + tid] += l_red[128 + tid + 4]; } barrier(CLK_LOCAL_MEM_FENCE);
                    if (sub_lane < 2) { l_red[tid] += l_red[tid + 2]; l_red[128 + tid] += l_red[128 + tid + 2]; } barrier(CLK_LOCAL_MEM_FENCE);
                    if (sub_lane == 0) {
                        float g = l_red[tid] + l_red[tid + 1];
                        float u = l_red[128 + tid] + l_red[128 + tid + 1];
                        ffn_act[row] = (g / (1.0f + native_exp(-g))) * u;
                    }
                    barrier(CLK_LOCAL_MEM_FENCE);
                }
            }
            if (!coop_barrier(state, &local_sense, num_wgs)) return;

            // FFN Down + Residual
            {
                global float* x_buf = arena + OFF_X;
                global float* in_buf = arena + OFF_FFN;
                const int blocks = HIDDEN_DIM >> 5;
                const ulong row_bytes = (ulong)blocks * 34ul;
                int blk_grp = sub_lane >> 1, sub = sub_lane & 1;

                for (int pair_idx = global_pair_base; pair_idx < 1024; pair_idx += pair_stride) {
                    int row0 = pair_idx * 2;
                    global const uchar* rp0 = weights_vram + layout->ffn_down[l] + (ulong)row0 * row_bytes;
                    global const uchar* rp1 = rp0 + row_bytes;
                    float sum0 = 0.0f, sum1 = 0.0f;
                    for (int b = blk_grp; b < blocks; b += 8) {
                        int xb = (b << 5) + (sub << 4);
                        float4 x0v = vload4(0, in_buf + xb);
                        float4 x1v = vload4(0, in_buf + xb + 4);
                        float4 x2v = vload4(0, in_buf + xb + 8);
                        float4 x3v = vload4(0, in_buf + xb + 12);
                        float x0=x0v.s0,x1=x0v.s1,x2=x0v.s2,x3=x0v.s3,x4=x1v.s0,x5=x1v.s1,x6=x1v.s2,x7=x1v.s3;
                        float x8=x2v.s0,x9=x2v.s1,x10=x2v.s2,x11=x2v.s3,x12=x3v.s0,x13=x3v.s1,x14=x3v.s2,x15=x3v.s3;

                        global const uchar* bp0 = rp0 + (ulong)b * 34ul;
                        float d0 = half_to_float((ushort)bp0[0] | ((ushort)bp0[1] << 8));
                        char16 q0 = vload16(0, (global const char*)(bp0 + 2 + sub * 16));
                        sum0 += d0 * ((float)q0.s0*x0+(float)q0.s1*x1+(float)q0.s2*x2+(float)q0.s3*x3+(float)q0.s4*x4+(float)q0.s5*x5+(float)q0.s6*x6+(float)q0.s7*x7
                                    + (float)q0.s8*x8+(float)q0.s9*x9+(float)q0.sa*x10+(float)q0.sb*x11+(float)q0.sc*x12+(float)q0.sd*x13+(float)q0.se*x14+(float)q0.sf*x15);

                        global const uchar* bp1 = rp1 + (ulong)b * 34ul;
                        float d1 = half_to_float((ushort)bp1[0] | ((ushort)bp1[1] << 8));
                        char16 q1 = vload16(0, (global const char*)(bp1 + 2 + sub * 16));
                        sum1 += d1 * ((float)q1.s0*x0+(float)q1.s1*x1+(float)q1.s2*x2+(float)q1.s3*x3+(float)q1.s4*x4+(float)q1.s5*x5+(float)q1.s6*x6+(float)q1.s7*x7
                                    + (float)q1.s8*x8+(float)q1.s9*x9+(float)q1.sa*x10+(float)q1.sb*x11+(float)q1.sc*x12+(float)q1.sd*x13+(float)q1.se*x14+(float)q1.sf*x15);
                    }
                    l_red[tid] = sum0; l_red[128 + tid] = sum1; barrier(CLK_LOCAL_MEM_FENCE);
                    if (sub_lane < 8) { l_red[tid] += l_red[tid + 8]; l_red[128 + tid] += l_red[128 + tid + 8]; } barrier(CLK_LOCAL_MEM_FENCE);
                    if (sub_lane < 4) { l_red[tid] += l_red[tid + 4]; l_red[128 + tid] += l_red[128 + tid + 4]; } barrier(CLK_LOCAL_MEM_FENCE);
                    if (sub_lane < 2) { l_red[tid] += l_red[tid + 2]; l_red[128 + tid] += l_red[128 + tid + 2]; } barrier(CLK_LOCAL_MEM_FENCE);
                    if (sub_lane == 0) { x_buf[row0] += l_red[tid]+l_red[tid+1]; x_buf[row0+1] += l_red[128+tid]+l_red[128+tid+1]; }
                    barrier(CLK_LOCAL_MEM_FENCE);
                }
            }
            if (!coop_barrier(state, &local_sense, num_wgs)) return;
        }

        if (pos + 1 < prompt_len) {
            if (wid == 0 && tid == 0) {
                int next_pos = pos + 1;
                state->token_position = next_pos;
                state->current_token = tokens_io[next_pos];
                if (next_pos >= max_tokens) state->generation_finished = 1;
            }
            if (!coop_barrier(state, &local_sense, num_wgs)) return;
            continue;
        }

        rmsnorm_coop_wg0(arena, weights_vram, layout->off_out_norm, wid, tid, l_red);
        if (!coop_barrier(state, &local_sense, num_wgs)) return;

        // LM Head Q8_0
        {
            global float* nx = arena + OFF_NORM;
            global float* logits = arena + OFF_LOGITS;
            const int blocks = DIM >> 5;
            const ulong row_bytes = (ulong)blocks * 34ul;
            int blk_grp = sub_lane >> 1, sub = sub_lane & 1;

            for (int pair_idx = global_pair_base; pair_idx < (VOCAB_SIZE / 2); pair_idx += pair_stride) {
                int row0 = pair_idx * 2;
                global const uchar* rp0 = weights_vram + layout->off_lm_head + (ulong)row0 * row_bytes;
                global const uchar* rp1 = rp0 + row_bytes;
                float sum0 = 0.0f, sum1 = 0.0f;
                for (int b = blk_grp; b < blocks; b += 8) {
                    int xb = (b << 5) + (sub << 4);
                    float4 x0v = vload4(0, nx + xb);
                    float4 x1v = vload4(0, nx + xb + 4);
                    float4 x2v = vload4(0, nx + xb + 8);
                    float4 x3v = vload4(0, nx + xb + 12);
                    float x0=x0v.s0,x1=x0v.s1,x2=x0v.s2,x3=x0v.s3,x4=x1v.s0,x5=x1v.s1,x6=x1v.s2,x7=x1v.s3;
                    float x8=x2v.s0,x9=x2v.s1,x10=x2v.s2,x11=x2v.s3,x12=x3v.s0,x13=x3v.s1,x14=x3v.s2,x15=x3v.s3;

                    global const uchar* bp0 = rp0 + (ulong)b * 34ul;
                    float d0 = half_to_float((ushort)bp0[0] | ((ushort)bp0[1] << 8));
                    char16 q0 = vload16(0, (global const char*)(bp0 + 2 + sub * 16));
                    sum0 += d0 * ((float)q0.s0*x0+(float)q0.s1*x1+(float)q0.s2*x2+(float)q0.s3*x3+(float)q0.s4*x4+(float)q0.s5*x5+(float)q0.s6*x6+(float)q0.s7*x7
                                + (float)q0.s8*x8+(float)q0.s9*x9+(float)q0.sa*x10+(float)q0.sb*x11+(float)q0.sc*x12+(float)q0.sd*x13+(float)q0.se*x14+(float)q0.sf*x15);

                    global const uchar* bp1 = rp1 + (ulong)b * 34ul;
                    float d1 = half_to_float((ushort)bp1[0] | ((ushort)bp1[1] << 8));
                    char16 q1 = vload16(0, (global const char*)(bp1 + 2 + sub * 16));
                    sum1 += d1 * ((float)q1.s0*x0+(float)q1.s1*x1+(float)q1.s2*x2+(float)q1.s3*x3+(float)q1.s4*x4+(float)q1.s5*x5+(float)q1.s6*x6+(float)q1.s7*x7
                                + (float)q1.s8*x8+(float)q1.s9*x9+(float)q1.sa*x10+(float)q1.sb*x11+(float)q1.sc*x12+(float)q1.sd*x13+(float)q1.se*x14+(float)q1.sf*x15);
                }
                l_red[tid] = sum0; l_red[128 + tid] = sum1; barrier(CLK_LOCAL_MEM_FENCE);
                if (sub_lane < 8) { l_red[tid] += l_red[tid + 8]; l_red[128 + tid] += l_red[128 + tid + 8]; } barrier(CLK_LOCAL_MEM_FENCE);
                if (sub_lane < 4) { l_red[tid] += l_red[tid + 4]; l_red[128 + tid] += l_red[128 + tid + 4]; } barrier(CLK_LOCAL_MEM_FENCE);
                if (sub_lane < 2) { l_red[tid] += l_red[tid + 2]; l_red[128 + tid] += l_red[128 + tid + 2]; } barrier(CLK_LOCAL_MEM_FENCE);
                if (sub_lane == 0) { logits[row0] = l_red[tid]+l_red[tid+1]; logits[row0+1] = l_red[128+tid]+l_red[128+tid+1]; }
                barrier(CLK_LOCAL_MEM_FENCE);
            }
        }
        if (!coop_barrier(state, &local_sense, num_wgs)) return;

        // Cooperative ArgMax
        {
            global float* logits = arena + OFF_LOGITS;
            float mv = -1e30f; int mi = 0;
            int gtid = wid * 128 + tid, stride = num_wgs * 128;
            for (int i = gtid; i < VOCAB_SIZE; i += stride) { float v = logits[i]; if (v > mv) { mv = v; mi = i; } }
            l_mv[tid] = mv; l_mi[tid] = mi; barrier(CLK_LOCAL_MEM_FENCE);
            for (int s = 64; s > 0; s >>= 1) {
                if (tid < s && l_mv[tid + s] > l_mv[tid]) { l_mv[tid] = l_mv[tid + s]; l_mi[tid] = l_mi[tid + s]; }
                barrier(CLK_LOCAL_MEM_FENCE);
            }
            if (tid == 0) {
                arena[OFF_PART_VAL + wid] = l_mv[0];
                ((global int*)arena)[OFF_PART_IDX + wid] = l_mi[0];
            }
        }
        if (!coop_barrier(state, &local_sense, num_wgs)) return;

        if (wid == 0) {
            float mv = -1e30f; int mi = 0;
            for (int w = tid; w < num_wgs; w += 128) {
                float v = arena[OFF_PART_VAL + w];
                if (v > mv) { mv = v; mi = ((global int*)arena)[OFF_PART_IDX + w]; }
            }
            l_mv[tid] = mv; l_mi[tid] = mi; barrier(CLK_LOCAL_MEM_FENCE);
            for (int s = 64; s > 0; s >>= 1) {
                if (tid < s && l_mv[tid + s] > l_mv[tid]) { l_mv[tid] = l_mv[tid + s]; l_mi[tid] = l_mi[tid + s]; }
                barrier(CLK_LOCAL_MEM_FENCE);
            }
            if (tid == 0) {
                int next_tok = l_mi[0];
                int g_idx = state->generated_count;
                tokens_io[512 + g_idx] = next_tok;
                state->generated_count = g_idx + 1;
                state->current_token = next_tok;
                state->token_position = pos + 1;
                if (next_tok == eos_tok || (pos + 1) >= max_tokens) state->generation_finished = 1;
            }
        }
        if (!coop_barrier(state, &local_sense, num_wgs)) return;
    }
}
