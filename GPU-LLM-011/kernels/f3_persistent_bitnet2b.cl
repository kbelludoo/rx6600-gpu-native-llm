// ==============================================================================
// GPU-LLM-011 Fase F3: Persistent Cooperative Megakernel 100% GPU (BitNet-b1.58-2B-4T I2_S)
// Executa TODO o pipeline (Embed F16 -> 30 Camadas I2_S com sub_norm + ReLU^2 -> Tied LM Head F16 -> ArgMax)
// em 1 UNICO lancamento de CPU (0 enqueue_kernel, barreira cooperativa OpenCL 2.0 + vload4/vload8).
// Tambem inclui kernels referencia/Turbo para paridade matematica estrita (< 1e-4 L_inf).
// ==============================================================================

#define DIM 2560
#define HIDDEN_DIM 6912
#define NUM_HEADS 20
#define NUM_KV_HEADS 5
#define HEAD_DIM 128
#define KV_DIM 640
#define VOCAB_SIZE 128256
#define MAX_CONTEXT 512
#define NUM_LAYERS 30
#define RMS_EPS 1e-5f
#define ROPE_BASE 500000.0f

#define OFF_X         0
#define OFF_NORM      2560
#define OFF_Q         5120
#define OFF_K         7680
#define OFF_V         8320
#define OFF_ATT       8960
#define OFF_FFN       11520
#define OFF_LOGITS    18432
#define OFF_PART_VAL  146688
#define OFF_PART_IDX  146944
#define OFF_KV        147200

typedef struct {
    ulong off_embd;
    ulong off_out_norm;
    ulong attn_norm[NUM_LAYERS];
    ulong attn_sub_norm[NUM_LAYERS];
    ulong attn_q[NUM_LAYERS];
    ulong attn_q_sc[NUM_LAYERS];
    ulong attn_k[NUM_LAYERS];
    ulong attn_k_sc[NUM_LAYERS];
    ulong attn_v[NUM_LAYERS];
    ulong attn_v_sc[NUM_LAYERS];
    ulong attn_out[NUM_LAYERS];
    ulong attn_out_sc[NUM_LAYERS];
    ulong ffn_norm[NUM_LAYERS];
    ulong ffn_sub_norm[NUM_LAYERS];
    ulong ffn_gate[NUM_LAYERS];
    ulong ffn_gate_sc[NUM_LAYERS];
    ulong ffn_up[NUM_LAYERS];
    ulong ffn_up_sc[NUM_LAYERS];
    ulong ffn_down[NUM_LAYERS];
    ulong ffn_down_sc[NUM_LAYERS];
} BitNet2BLayoutStruct;

typedef struct {
    int current_token;
    int token_position;
    int max_tokens;
    int eos_token;
    int eos_token2;
    int generation_finished;
    int prompt_len;
    int generated_count;
    int total_engine_dispatches;
    int bar_count;
    int bar_sense;
    int timed_out;
} PersistentGpuStateBN;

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
    global PersistentGpuStateBN* state,
    int* local_sense,
    int num_wgs
) {
    barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);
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
                if (spins > 2000000) {
                    atomic_store_explicit(tout, get_group_id(0) + 1, memory_order_relaxed, memory_scope_device);
                    break;
                }
            }
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);
    atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_seq_cst, memory_scope_device);
    return atomic_load_explicit((global atomic_int*)&state->timed_out, memory_order_seq_cst, memory_scope_device) == 0;
}

inline void rmsnorm_coop_wg0_vec(
    global float* arena,
    int in_off,
    int out_off,
    global const uchar* weights_vram,
    ulong weight_off,
    int len,
    int wid,
    int tid,
    local float* l_red
) {
    if (wid == 0) {
        global const float* x = arena + in_off;
        global float* nx = arena + out_off;
        float sq = 0.0f;
        for (int i = tid; i < len; i += 128) {
            float v = x[i];
            sq += v * v;
        }
        l_red[tid] = sq;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int s = 64; s > 0; s >>= 1) {
            if (tid < s) l_red[tid] += l_red[tid + s];
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        float scale = rsqrt((l_red[0] / (float)len) + RMS_EPS);
        global const float* w = (global const float*)(weights_vram + weight_off);
        for (int i = tid; i < len; i += 128) {
            nx[i] = (x[i] * scale) * w[i];
        }
    }
}

kernel __attribute__((reqd_work_group_size(128, 1, 1)))
void persistent_bitnet2b_megakernel(
    global PersistentGpuStateBN* state,
    global float* arena,
    global const uchar* weights_vram,
    global const BitNet2BLayoutStruct* layout,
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
    int lane = tid & 15;
    int pair_stride = num_wgs * 8;
    int global_pair_base = wid * 8 + row_pair;

    while (true) {
        int cur_tok = atomic_load_explicit((global atomic_int*)&state->current_token, memory_order_seq_cst, memory_scope_device);
        int pos = atomic_load_explicit((global atomic_int*)&state->token_position, memory_order_seq_cst, memory_scope_device);
        int prompt_len = state->prompt_len;
        int max_tokens = state->max_tokens;
        int eos1 = state->eos_token;
        int eos2 = state->eos_token2;

        if (atomic_load_explicit((global atomic_int*)&state->generation_finished, memory_order_seq_cst, memory_scope_device) != 0 || pos >= max_tokens) break;
        if (wid == 0 && tid == 0) state->total_engine_dispatches++;

        // 1. Embedding F16 across all WGs
        {
            int gtid = wid * 128 + tid;
            int stride = num_wgs * 128;
            for (int d = gtid; d < DIM; d += stride) {
                ulong byte_off = layout->off_embd + ((ulong)cur_tok * (ulong)DIM + (ulong)d) * 2ul;
                arena[OFF_X + d] = half_to_float(*(global const ushort*)(weights_vram + byte_off));
            }
        }
        if (!coop_barrier(state, &local_sense, num_wgs)) return;

        // 2. 30 BitNet b1.58 Transformer layers
        for (int l = 0; l < NUM_LAYERS; l++) {
            rmsnorm_coop_wg0_vec(arena, OFF_X, OFF_NORM, weights_vram, layout->attn_norm[l], DIM, wid, tid, l_red);
            if (!coop_barrier(state, &local_sense, num_wgs)) return;

            // QKV I2_S MatMul (2560 + 640 + 640 = 3840 rows = 1920 pairs, mult of 8)
            {
                global const float* nx = arena + OFF_NORM;
                const int blocks = DIM >> 7; // 20
                const ulong row_bytes = (ulong)blocks * 32ul;
                int sub_b = lane >> 3, gp0 = (lane & 7) << 2;

                for (int pair_idx = global_pair_base; pair_idx < 1920; pair_idx += pair_stride) {
                    int row0 = pair_idx * 2;
                    global const uchar* rp0; global float* out_ptr; int local_row0; float w_sc;
                    if (row0 < 2560) {
                        local_row0 = row0; rp0 = weights_vram + layout->attn_q[l] + (ulong)local_row0 * row_bytes;
                        w_sc = *(global const float*)(weights_vram + layout->attn_q_sc[l]); out_ptr = arena + OFF_Q;
                    } else if (row0 < 3200) {
                        local_row0 = row0 - 2560; rp0 = weights_vram + layout->attn_k[l] + (ulong)local_row0 * row_bytes;
                        w_sc = *(global const float*)(weights_vram + layout->attn_k_sc[l]); out_ptr = arena + OFF_K;
                    } else {
                        local_row0 = row0 - 3200; rp0 = weights_vram + layout->attn_v[l] + (ulong)local_row0 * row_bytes;
                        w_sc = *(global const float*)(weights_vram + layout->attn_v_sc[l]); out_ptr = arena + OFF_V;
                    }
                    global const uchar* rp1 = rp0 + row_bytes;
                    float sum0 = 0.0f, sum1 = 0.0f;
                    for (int b = sub_b; b < blocks; b += 2) {
                        int xb = b << 7;
                        float4 x0 = vload4(0, nx + xb + gp0);
                        float4 x1 = vload4(0, nx + xb + 32 + gp0);
                        float4 x2 = vload4(0, nx + xb + 64 + gp0);
                        float4 x3 = vload4(0, nx + xb + 96 + gp0);

                        uint w0 = *(global const uint*)(rp0 + (ulong)b * 32ul + (ulong)gp0);
                        uchar b00=(uchar)w0, b01=(uchar)(w0>>8), b02=(uchar)(w0>>16), b03=(uchar)(w0>>24);
                        sum0 += ((float)((b00>>6)&3)-1.f)*x0.s0 + ((float)((b00>>4)&3)-1.f)*x1.s0 + ((float)((b00>>2)&3)-1.f)*x2.s0 + ((float)(b00&3)-1.f)*x3.s0
                              + ((float)((b01>>6)&3)-1.f)*x0.s1 + ((float)((b01>>4)&3)-1.f)*x1.s1 + ((float)((b01>>2)&3)-1.f)*x2.s1 + ((float)(b01&3)-1.f)*x3.s1
                              + ((float)((b02>>6)&3)-1.f)*x0.s2 + ((float)((b02>>4)&3)-1.f)*x1.s2 + ((float)((b02>>2)&3)-1.f)*x2.s2 + ((float)(b02&3)-1.f)*x3.s2
                              + ((float)((b03>>6)&3)-1.f)*x0.s3 + ((float)((b03>>4)&3)-1.f)*x1.s3 + ((float)((b03>>2)&3)-1.f)*x2.s3 + ((float)(b03&3)-1.f)*x3.s3;

                        uint w1 = *(global const uint*)(rp1 + (ulong)b * 32ul + (ulong)gp0);
                        uchar b10=(uchar)w1, b11=(uchar)(w1>>8), b12=(uchar)(w1>>16), b13=(uchar)(w1>>24);
                        sum1 += ((float)((b10>>6)&3)-1.f)*x0.s0 + ((float)((b10>>4)&3)-1.f)*x1.s0 + ((float)((b10>>2)&3)-1.f)*x2.s0 + ((float)(b10&3)-1.f)*x3.s0
                              + ((float)((b11>>6)&3)-1.f)*x0.s1 + ((float)((b11>>4)&3)-1.f)*x1.s1 + ((float)((b11>>2)&3)-1.f)*x2.s1 + ((float)(b11&3)-1.f)*x3.s1
                              + ((float)((b12>>6)&3)-1.f)*x0.s2 + ((float)((b12>>4)&3)-1.f)*x1.s2 + ((float)((b12>>2)&3)-1.f)*x2.s2 + ((float)(b12&3)-1.f)*x3.s2
                              + ((float)((b13>>6)&3)-1.f)*x0.s3 + ((float)((b13>>4)&3)-1.f)*x1.s3 + ((float)((b13>>2)&3)-1.f)*x2.s3 + ((float)(b13&3)-1.f)*x3.s3;
                    }
                    l_red[tid] = sum0; l_red[128 + tid] = sum1; barrier(CLK_LOCAL_MEM_FENCE);
                    if (lane < 8) { l_red[tid] += l_red[tid + 8]; l_red[128 + tid] += l_red[128 + tid + 8]; } barrier(CLK_LOCAL_MEM_FENCE);
                    if (lane < 4) { l_red[tid] += l_red[tid + 4]; l_red[128 + tid] += l_red[128 + tid + 4]; } barrier(CLK_LOCAL_MEM_FENCE);
                    if (lane < 2) { l_red[tid] += l_red[tid + 2]; l_red[128 + tid] += l_red[128 + tid + 2]; } barrier(CLK_LOCAL_MEM_FENCE);
                    if (lane == 0) {
                        out_ptr[local_row0]     = (l_red[tid] + l_red[tid + 1]) * w_sc;
                        out_ptr[local_row0 + 1] = (l_red[128 + tid] + l_red[128 + tid + 1]) * w_sc;
                    }
                    barrier(CLK_LOCAL_MEM_FENCE);
                }
            }
            if (!coop_barrier(state, &local_sense, num_wgs)) return;

            // Consecutive RoPE + KV Cache (WG 0, threads 0..19)
            if (wid == 0 && tid < NUM_HEADS) {
                int h = tid;
                global float* q = arena + OFF_Q; global float* k = arena + OFF_K;
                global const float* v = arena + OFF_V; global float* kv = arena + OFF_KV;
                int q_off = h * HEAD_DIM;
                for (int i = 0; i < HEAD_DIM; i += 2) {
                    float th = (float)pos * native_powr(ROPE_BASE, -(float)i / (float)HEAD_DIM);
                    float c = cos(th); float s = sin(th);
                    float v0 = q[q_off + i]; float v1 = q[q_off + i + 1];
                    q[q_off + i] = v0 * c - v1 * s; q[q_off + i + 1] = v0 * s + v1 * c;
                }
                if (h < NUM_KV_HEADS) {
                    int k_off = h * HEAD_DIM;
                    for (int i = 0; i < HEAD_DIM; i += 2) {
                        float th = (float)pos * native_powr(ROPE_BASE, -(float)i / (float)HEAD_DIM);
                        float c = cos(th); float s = sin(th);
                        float k0 = k[k_off + i]; float k1 = k[k_off + i + 1];
                        k[k_off + i] = k0 * c - k1 * s; k[k_off + i + 1] = k0 * s + k1 * c;
                    }
                    ulong lk = (ulong)l * 2ul * (ulong)MAX_CONTEXT * (ulong)KV_DIM;
                    ulong lv = lk + ((ulong)MAX_CONTEXT * (ulong)KV_DIM);
                    ulong kd = lk + ((ulong)pos * (ulong)KV_DIM) + (ulong)k_off;
                    ulong vd = lv + ((ulong)pos * (ulong)KV_DIM) + (ulong)k_off;
                    for (int i = 0; i < HEAD_DIM; i++) { kv[kd + (ulong)i] = k[k_off + i]; kv[vd + (ulong)i] = v[k_off + i]; }
                }
            }
            if (!coop_barrier(state, &local_sense, num_wgs)) return;

            // GQA Attention (20 Q / 5 KV heads across WGs)
            for (int hq = wid; hq < NUM_HEADS; hq += num_wgs) {
                int hkv = hq >> 2, q_off = hq * HEAD_DIM, kv_off = hkv * HEAD_DIM;
                ulong lk = (ulong)l * 2ul * (ulong)MAX_CONTEXT * (ulong)KV_DIM;
                ulong lv = lk + ((ulong)MAX_CONTEXT * (ulong)KV_DIM);
                global const float* q = arena + OFF_Q; global const float* kv = arena + OFF_KV;
                global float* att = arena + OFF_ATT;
                int np = pos + 1;
                if (np > MAX_CONTEXT) np = MAX_CONTEXT;

                for (int p = tid; p < np; p += 128) {
                    ulong pk = lk + ((ulong)p * (ulong)KV_DIM) + (ulong)kv_off;
                    float dot = 0.0f;
                    for (int i = 0; i < HEAD_DIM; i++) dot += q[q_off + i] * kv[pk + (ulong)i];
                    l_scores[p] = dot * 0.088388347648f; // 1 / sqrt(128)
                }
                barrier(CLK_LOCAL_MEM_FENCE);
                float lm = -1e9f; for (int p = tid; p < np; p += 128) if (l_scores[p] > lm) lm = l_scores[p];
                l_red[tid] = lm; barrier(CLK_LOCAL_MEM_FENCE);
                for (int s = 64; s > 0; s >>= 1) { if (tid < s && l_red[tid+s] > l_red[tid]) l_red[tid] = l_red[tid+s]; barrier(CLK_LOCAL_MEM_FENCE); }
                if (tid == 0) l_att_max = l_red[0]; barrier(CLK_LOCAL_MEM_FENCE);
                float ls = 0.0f; for (int p = tid; p < np; p += 128) { float e = native_exp(l_scores[p] - l_att_max); l_scores[p] = e; ls += e; }
                l_red[tid] = ls; barrier(CLK_LOCAL_MEM_FENCE);
                for (int s = 64; s > 0; s >>= 1) { if (tid < s) l_red[tid] += l_red[tid+s]; barrier(CLK_LOCAL_MEM_FENCE); }
                if (tid == 0) l_att_sum = l_red[0]; barrier(CLK_LOCAL_MEM_FENCE);
                float inv = 1.0f / (l_att_sum + 1e-6f);
                for (int p = tid; p < np; p += 128) l_scores[p] *= inv;
                barrier(CLK_LOCAL_MEM_FENCE);

                float acc = 0.0f;
                for (int p = 0; p < np; p++) acc += l_scores[p] * kv[lv + ((ulong)p * (ulong)KV_DIM) + (ulong)kv_off + (ulong)tid];
                att[q_off + tid] = acc;
                barrier(CLK_LOCAL_MEM_FENCE);
            }
            if (!coop_barrier(state, &local_sense, num_wgs)) return;

            // BitNet SubNorm on Attention Output (inplace OFF_ATT -> OFF_ATT)
            rmsnorm_coop_wg0_vec(arena, OFF_ATT, OFF_ATT, weights_vram, layout->attn_sub_norm[l], DIM, wid, tid, l_red);
            if (!coop_barrier(state, &local_sense, num_wgs)) return;

            // Attn Out + Residual (2560 rows = 1280 pairs, mult of 8)
            {
                global float* x_buf = arena + OFF_X;
                global const float* in_buf = arena + OFF_ATT;
                const int blocks = DIM >> 7;
                const ulong row_bytes = (ulong)blocks * 32ul;
                int sub_b = lane >> 3, gp0 = (lane & 7) << 2;
                float w_sc = *(global const float*)(weights_vram + layout->attn_out_sc[l]);

                for (int pair_idx = global_pair_base; pair_idx < 1280; pair_idx += pair_stride) {
                    int row0 = pair_idx * 2;
                    global const uchar* rp0 = weights_vram + layout->attn_out[l] + (ulong)row0 * row_bytes;
                    global const uchar* rp1 = rp0 + row_bytes;
                    float sum0 = 0.0f, sum1 = 0.0f;
                    for (int b = sub_b; b < blocks; b += 2) {
                        int xb = b << 7;
                        float4 x0 = vload4(0, in_buf + xb + gp0);
                        float4 x1 = vload4(0, in_buf + xb + 32 + gp0);
                        float4 x2 = vload4(0, in_buf + xb + 64 + gp0);
                        float4 x3 = vload4(0, in_buf + xb + 96 + gp0);

                        uint w0 = *(global const uint*)(rp0 + (ulong)b * 32ul + (ulong)gp0);
                        uchar b00=(uchar)w0, b01=(uchar)(w0>>8), b02=(uchar)(w0>>16), b03=(uchar)(w0>>24);
                        sum0 += ((float)((b00>>6)&3)-1.f)*x0.s0 + ((float)((b00>>4)&3)-1.f)*x1.s0 + ((float)((b00>>2)&3)-1.f)*x2.s0 + ((float)(b00&3)-1.f)*x3.s0
                              + ((float)((b01>>6)&3)-1.f)*x0.s1 + ((float)((b01>>4)&3)-1.f)*x1.s1 + ((float)((b01>>2)&3)-1.f)*x2.s1 + ((float)(b01&3)-1.f)*x3.s1
                              + ((float)((b02>>6)&3)-1.f)*x0.s2 + ((float)((b02>>4)&3)-1.f)*x1.s2 + ((float)((b02>>2)&3)-1.f)*x2.s2 + ((float)(b02&3)-1.f)*x3.s2
                              + ((float)((b03>>6)&3)-1.f)*x0.s3 + ((float)((b03>>4)&3)-1.f)*x1.s3 + ((float)((b03>>2)&3)-1.f)*x2.s3 + ((float)(b03&3)-1.f)*x3.s3;

                        uint w1 = *(global const uint*)(rp1 + (ulong)b * 32ul + (ulong)gp0);
                        uchar b10=(uchar)w1, b11=(uchar)(w1>>8), b12=(uchar)(w1>>16), b13=(uchar)(w1>>24);
                        sum1 += ((float)((b10>>6)&3)-1.f)*x0.s0 + ((float)((b10>>4)&3)-1.f)*x1.s0 + ((float)((b10>>2)&3)-1.f)*x2.s0 + ((float)(b10&3)-1.f)*x3.s0
                              + ((float)((b11>>6)&3)-1.f)*x0.s1 + ((float)((b11>>4)&3)-1.f)*x1.s1 + ((float)((b11>>2)&3)-1.f)*x2.s1 + ((float)(b11&3)-1.f)*x3.s1
                              + ((float)((b12>>6)&3)-1.f)*x0.s2 + ((float)((b12>>4)&3)-1.f)*x1.s2 + ((float)((b12>>2)&3)-1.f)*x2.s2 + ((float)(b12&3)-1.f)*x3.s2
                              + ((float)((b13>>6)&3)-1.f)*x0.s3 + ((float)((b13>>4)&3)-1.f)*x1.s3 + ((float)((b13>>2)&3)-1.f)*x2.s3 + ((float)(b13&3)-1.f)*x3.s3;
                    }
                    l_red[tid] = sum0; l_red[128 + tid] = sum1; barrier(CLK_LOCAL_MEM_FENCE);
                    if (lane < 8) { l_red[tid] += l_red[tid + 8]; l_red[128 + tid] += l_red[128 + tid + 8]; } barrier(CLK_LOCAL_MEM_FENCE);
                    if (lane < 4) { l_red[tid] += l_red[tid + 4]; l_red[128 + tid] += l_red[128 + tid + 4]; } barrier(CLK_LOCAL_MEM_FENCE);
                    if (lane < 2) { l_red[tid] += l_red[tid + 2]; l_red[128 + tid] += l_red[128 + tid + 2]; } barrier(CLK_LOCAL_MEM_FENCE);
                    if (lane == 0) {
                        x_buf[row0]     += (l_red[tid] + l_red[tid + 1]) * w_sc;
                        x_buf[row0 + 1] += (l_red[128 + tid] + l_red[128 + tid + 1]) * w_sc;
                    }
                    barrier(CLK_LOCAL_MEM_FENCE);
                }
            }
            if (!coop_barrier(state, &local_sense, num_wgs)) return;

            rmsnorm_coop_wg0_vec(arena, OFF_X, OFF_NORM, weights_vram, layout->ffn_norm[l], DIM, wid, tid, l_red);
            if (!coop_barrier(state, &local_sense, num_wgs)) return;

            // Fused Gate + Up + ReLU^2 (6912 rows, mult of 8)
            {
                global const float* nx = arena + OFF_NORM;
                global float* ffn_act = arena + OFF_FFN;
                const int blocks = DIM >> 7;
                const ulong rb = (ulong)blocks * 32ul;
                int sub_b = lane >> 3, gp0 = (lane & 7) << 2;
                int row_stride = num_wgs * 8;
                int row_start = wid * 8 + row_pair;
                float sc_g = *(global const float*)(weights_vram + layout->ffn_gate_sc[l]);
                float sc_u = *(global const float*)(weights_vram + layout->ffn_up_sc[l]);

                for (int row = row_start; row < HIDDEN_DIM; row += row_stride) {
                    global const uchar* rpg = weights_vram + layout->ffn_gate[l] + (ulong)row * rb;
                    global const uchar* rpu = weights_vram + layout->ffn_up[l]   + (ulong)row * rb;
                    float sg = 0.0f, su = 0.0f;
                    for (int b = sub_b; b < blocks; b += 2) {
                        int xb = b << 7;
                        float4 x0 = vload4(0, nx + xb + gp0);
                        float4 x1 = vload4(0, nx + xb + 32 + gp0);
                        float4 x2 = vload4(0, nx + xb + 64 + gp0);
                        float4 x3 = vload4(0, nx + xb + 96 + gp0);

                        uint wg = *(global const uint*)(rpg + (ulong)b * 32ul + (ulong)gp0);
                        uchar g0=(uchar)wg, g1=(uchar)(wg>>8), g2=(uchar)(wg>>16), g3=(uchar)(wg>>24);
                        sg += ((float)((g0>>6)&3)-1.f)*x0.s0 + ((float)((g0>>4)&3)-1.f)*x1.s0 + ((float)((g0>>2)&3)-1.f)*x2.s0 + ((float)(g0&3)-1.f)*x3.s0
                            + ((float)((g1>>6)&3)-1.f)*x0.s1 + ((float)((g1>>4)&3)-1.f)*x1.s1 + ((float)((g1>>2)&3)-1.f)*x2.s1 + ((float)(g1&3)-1.f)*x3.s1
                            + ((float)((g2>>6)&3)-1.f)*x0.s2 + ((float)((g2>>4)&3)-1.f)*x1.s2 + ((float)((g2>>2)&3)-1.f)*x2.s2 + ((float)(g2&3)-1.f)*x3.s2
                            + ((float)((g3>>6)&3)-1.f)*x0.s3 + ((float)((g3>>4)&3)-1.f)*x1.s3 + ((float)((g3>>2)&3)-1.f)*x2.s3 + ((float)(g3&3)-1.f)*x3.s3;

                        uint wu = *(global const uint*)(rpu + (ulong)b * 32ul + (ulong)gp0);
                        uchar u0=(uchar)wu, u1=(uchar)(wu>>8), u2=(uchar)(wu>>16), u3=(uchar)(wu>>24);
                        su += ((float)((u0>>6)&3)-1.f)*x0.s0 + ((float)((u0>>4)&3)-1.f)*x1.s0 + ((float)((u0>>2)&3)-1.f)*x2.s0 + ((float)(u0&3)-1.f)*x3.s0
                            + ((float)((u1>>6)&3)-1.f)*x0.s1 + ((float)((u1>>4)&3)-1.f)*x1.s1 + ((float)((u1>>2)&3)-1.f)*x2.s1 + ((float)(u1&3)-1.f)*x3.s1
                            + ((float)((u2>>6)&3)-1.f)*x0.s2 + ((float)((u2>>4)&3)-1.f)*x1.s2 + ((float)((u2>>2)&3)-1.f)*x2.s2 + ((float)(u2&3)-1.f)*x3.s2
                            + ((float)((u3>>6)&3)-1.f)*x0.s3 + ((float)((u3>>4)&3)-1.f)*x1.s3 + ((float)((u3>>2)&3)-1.f)*x2.s3 + ((float)(u3&3)-1.f)*x3.s3;
                    }
                    l_red[tid] = sg; l_red[128 + tid] = su; barrier(CLK_LOCAL_MEM_FENCE);
                    if (lane < 8) { l_red[tid] += l_red[tid + 8]; l_red[128 + tid] += l_red[128 + tid + 8]; } barrier(CLK_LOCAL_MEM_FENCE);
                    if (lane < 4) { l_red[tid] += l_red[tid + 4]; l_red[128 + tid] += l_red[128 + tid + 4]; } barrier(CLK_LOCAL_MEM_FENCE);
                    if (lane < 2) { l_red[tid] += l_red[tid + 2]; l_red[128 + tid] += l_red[128 + tid + 2]; } barrier(CLK_LOCAL_MEM_FENCE);
                    if (lane == 0) {
                        float g = (l_red[tid] + l_red[tid + 1]) * sc_g;
                        float u = (l_red[128 + tid] + l_red[128 + tid + 1]) * sc_u;
                        float r = fmax(0.0f, g);
                        ffn_act[row] = (r * r) * u;
                    }
                    barrier(CLK_LOCAL_MEM_FENCE);
                }
            }
            if (!coop_barrier(state, &local_sense, num_wgs)) return;

            // BitNet SubNorm on FFN Hidden (inplace OFF_FFN -> OFF_FFN)
            rmsnorm_coop_wg0_vec(arena, OFF_FFN, OFF_FFN, weights_vram, layout->ffn_sub_norm[l], HIDDEN_DIM, wid, tid, l_red);
            if (!coop_barrier(state, &local_sense, num_wgs)) return;

            // FFN Down + Residual (2560 rows = 1280 pairs, 54 blocks)
            {
                global float* x_buf = arena + OFF_X;
                global const float* in_buf = arena + OFF_FFN;
                const int blocks = HIDDEN_DIM >> 7; // 54
                const ulong row_bytes = (ulong)blocks * 32ul;
                int sub_b = lane >> 3, gp0 = (lane & 7) << 2;
                float w_sc = *(global const float*)(weights_vram + layout->ffn_down_sc[l]);

                for (int pair_idx = global_pair_base; pair_idx < 1280; pair_idx += pair_stride) {
                    int row0 = pair_idx * 2;
                    global const uchar* rp0 = weights_vram + layout->ffn_down[l] + (ulong)row0 * row_bytes;
                    global const uchar* rp1 = rp0 + row_bytes;
                    float sum0 = 0.0f, sum1 = 0.0f;
                    for (int b = sub_b; b < blocks; b += 2) {
                        int xb = b << 7;
                        float4 x0 = vload4(0, in_buf + xb + gp0);
                        float4 x1 = vload4(0, in_buf + xb + 32 + gp0);
                        float4 x2 = vload4(0, in_buf + xb + 64 + gp0);
                        float4 x3 = vload4(0, in_buf + xb + 96 + gp0);

                        uint w0 = *(global const uint*)(rp0 + (ulong)b * 32ul + (ulong)gp0);
                        uchar b00=(uchar)w0, b01=(uchar)(w0>>8), b02=(uchar)(w0>>16), b03=(uchar)(w0>>24);
                        sum0 += ((float)((b00>>6)&3)-1.f)*x0.s0 + ((float)((b00>>4)&3)-1.f)*x1.s0 + ((float)((b00>>2)&3)-1.f)*x2.s0 + ((float)(b00&3)-1.f)*x3.s0
                              + ((float)((b01>>6)&3)-1.f)*x0.s1 + ((float)((b01>>4)&3)-1.f)*x1.s1 + ((float)((b01>>2)&3)-1.f)*x2.s1 + ((float)(b01&3)-1.f)*x3.s1
                              + ((float)((b02>>6)&3)-1.f)*x0.s2 + ((float)((b02>>4)&3)-1.f)*x1.s2 + ((float)((b02>>2)&3)-1.f)*x2.s2 + ((float)(b02&3)-1.f)*x3.s2
                              + ((float)((b03>>6)&3)-1.f)*x0.s3 + ((float)((b03>>4)&3)-1.f)*x1.s3 + ((float)((b03>>2)&3)-1.f)*x2.s3 + ((float)(b03&3)-1.f)*x3.s3;

                        uint w1 = *(global const uint*)(rp1 + (ulong)b * 32ul + (ulong)gp0);
                        uchar b10=(uchar)w1, b11=(uchar)(w1>>8), b12=(uchar)(w1>>16), b13=(uchar)(w1>>24);
                        sum1 += ((float)((b10>>6)&3)-1.f)*x0.s0 + ((float)((b10>>4)&3)-1.f)*x1.s0 + ((float)((b10>>2)&3)-1.f)*x2.s0 + ((float)(b10&3)-1.f)*x3.s0
                              + ((float)((b11>>6)&3)-1.f)*x0.s1 + ((float)((b11>>4)&3)-1.f)*x1.s1 + ((float)((b11>>2)&3)-1.f)*x2.s1 + ((float)(b11&3)-1.f)*x3.s1
                              + ((float)((b12>>6)&3)-1.f)*x0.s2 + ((float)((b12>>4)&3)-1.f)*x1.s2 + ((float)((b12>>2)&3)-1.f)*x2.s2 + ((float)(b12&3)-1.f)*x3.s2
                              + ((float)((b13>>6)&3)-1.f)*x0.s3 + ((float)((b13>>4)&3)-1.f)*x1.s3 + ((float)((b13>>2)&3)-1.f)*x2.s3 + ((float)(b13&3)-1.f)*x3.s3;
                    }
                    l_red[tid] = sum0; l_red[128 + tid] = sum1; barrier(CLK_LOCAL_MEM_FENCE);
                    if (lane < 8) { l_red[tid] += l_red[tid + 8]; l_red[128 + tid] += l_red[128 + tid + 8]; } barrier(CLK_LOCAL_MEM_FENCE);
                    if (lane < 4) { l_red[tid] += l_red[tid + 4]; l_red[128 + tid] += l_red[128 + tid + 4]; } barrier(CLK_LOCAL_MEM_FENCE);
                    if (lane < 2) { l_red[tid] += l_red[tid + 2]; l_red[128 + tid] += l_red[128 + tid + 2]; } barrier(CLK_LOCAL_MEM_FENCE);
                    if (lane == 0) {
                        x_buf[row0]     += (l_red[tid] + l_red[tid + 1]) * w_sc;
                        x_buf[row0 + 1] += (l_red[128 + tid] + l_red[128 + tid + 1]) * w_sc;
                    }
                    barrier(CLK_LOCAL_MEM_FENCE);
                }
            }
            if (!coop_barrier(state, &local_sense, num_wgs)) return;
        }

        if (pos + 1 < prompt_len) {
            if (wid == 0 && tid == 0) {
                int next_pos = pos + 1;
                atomic_store_explicit((global atomic_int*)&state->token_position, next_pos, memory_order_seq_cst, memory_scope_device);
                atomic_store_explicit((global atomic_int*)&state->current_token, tokens_io[next_pos], memory_order_seq_cst, memory_scope_device);
                if (next_pos >= max_tokens) atomic_store_explicit((global atomic_int*)&state->generation_finished, 1, memory_order_seq_cst, memory_scope_device);
            }
            if (!coop_barrier(state, &local_sense, num_wgs)) return;
            continue;
        }

        rmsnorm_coop_wg0_vec(arena, OFF_X, OFF_NORM, weights_vram, layout->off_out_norm, DIM, wid, tid, l_red);
        if (!coop_barrier(state, &local_sense, num_wgs)) return;

        // Tied F16 LM Head (128256 rows = 64128 pairs, padded for uniform barriers)
        {
            global const float* nx = arena + OFF_NORM;
            global float* logits = arena + OFF_LOGITS;
            const int total_pairs = VOCAB_SIZE / 2;
            const int padded_pairs = ((total_pairs + 7) / 8) * 8;
            for (int pair_idx = global_pair_base; pair_idx < padded_pairs; pair_idx += pair_stride) {
                float s0 = 0.0f, s1 = 0.0f;
                bool active_pair = (pair_idx < total_pairs);
                int v0 = pair_idx * 2;
                if (active_pair) {
                    global const ushort* r0 = (global const ushort*)(weights_vram + layout->off_embd + (ulong)v0 * (ulong)DIM * 2ul);
                    global const ushort* r1 = r0 + DIM;
                    for (int i = lane * 8; i < DIM; i += 128) {
                        float8 x0 = vload8(0, nx + i);
                        ushort8 w0 = vload8(0, r0 + i);
                        ushort8 w1 = vload8(0, r1 + i);
                        s0 += half_to_float(w0.s0)*x0.s0 + half_to_float(w0.s1)*x0.s1 + half_to_float(w0.s2)*x0.s2 + half_to_float(w0.s3)*x0.s3
                            + half_to_float(w0.s4)*x0.s4 + half_to_float(w0.s5)*x0.s5 + half_to_float(w0.s6)*x0.s6 + half_to_float(w0.s7)*x0.s7;
                        s1 += half_to_float(w1.s0)*x0.s0 + half_to_float(w1.s1)*x0.s1 + half_to_float(w1.s2)*x0.s2 + half_to_float(w1.s3)*x0.s3
                            + half_to_float(w1.s4)*x0.s4 + half_to_float(w1.s5)*x0.s5 + half_to_float(w1.s6)*x0.s6 + half_to_float(w1.s7)*x0.s7;
                    }
                }
                l_red[tid] = s0; l_red[128 + tid] = s1; barrier(CLK_LOCAL_MEM_FENCE);
                if (lane < 8) { l_red[tid] += l_red[tid + 8]; l_red[128 + tid] += l_red[128 + tid + 8]; } barrier(CLK_LOCAL_MEM_FENCE);
                if (lane < 4) { l_red[tid] += l_red[tid + 4]; l_red[128 + tid] += l_red[128 + tid + 4]; } barrier(CLK_LOCAL_MEM_FENCE);
                if (lane < 2) { l_red[tid] += l_red[tid + 2]; l_red[128 + tid] += l_red[128 + tid + 2]; } barrier(CLK_LOCAL_MEM_FENCE);
                if (lane == 0 && active_pair) {
                    logits[v0]     = l_red[tid] + l_red[tid + 1];
                    logits[v0 + 1] = l_red[128 + tid] + l_red[128 + tid + 1];
                }
                barrier(CLK_LOCAL_MEM_FENCE);
            }
        }
        if (!coop_barrier(state, &local_sense, num_wgs)) return;

        // Cooperative ArgMax
        {
            global const float* logits = arena + OFF_LOGITS;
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

        if (wid == 0 && tid == 0) {
            float mv = -1e30f; int mi = 0;
            for (int w = 0; w < num_wgs; w++) {
                float v = arena[OFF_PART_VAL + w];
                if (v > mv) { mv = v; mi = ((global int*)arena)[OFF_PART_IDX + w]; }
            }
            int next_tok = mi;
            int g_idx = state->generated_count;
            tokens_io[512 + g_idx] = next_tok;
            state->generated_count = g_idx + 1;
            atomic_store_explicit((global atomic_int*)&state->current_token, next_tok, memory_order_seq_cst, memory_scope_device);
            atomic_store_explicit((global atomic_int*)&state->token_position, pos + 1, memory_order_seq_cst, memory_scope_device);
            if (next_tok == eos1 || next_tok == eos2 || (pos + 1) >= max_tokens) {
                atomic_store_explicit((global atomic_int*)&state->generation_finished, 1, memory_order_seq_cst, memory_scope_device);
            }
        }
        if (!coop_barrier(state, &local_sense, num_wgs)) return;
    }
}

// Reference scalar/standalone kernels for strict parity validation
kernel void ref_embed_bn(global float* arena, global const uchar* w, ulong off, int tok) {
    int i = get_global_id(0);
    if (i < DIM) arena[OFF_X + i] = half_to_float(*(global const ushort*)(w + off + ((ulong)tok * DIM + i) * 2ul));
}

kernel void ref_rmsnorm_bn(global float* arena, int in_off, int out_off, global const uchar* wv, ulong w_off, int len) {
    int tid = get_local_id(0);
    local float l[256];
    float sq = 0.0f; for (int i = tid; i < len; i += 256) { float v = arena[in_off + i]; sq += v * v; }
    l[tid] = sq; barrier(CLK_LOCAL_MEM_FENCE);
    for (int s = 128; s > 0; s >>= 1) { if (tid < s) l[tid] += l[tid + s]; barrier(CLK_LOCAL_MEM_FENCE); }
    float sc = rsqrt((l[0] / (float)len) + RMS_EPS);
    global const float* w = (global const float*)(wv + w_off);
    for (int i = tid; i < len; i += 256) arena[out_off + i] = (arena[in_off + i] * sc) * w[i];
}

kernel void ref_matmul_bn(global float* arena, int in_off, int out_off, int add_res, global const uchar* wv, ulong w_off, ulong sc_off, int in_dim, int out_rows) {
    int wid = get_group_id(0), tid = get_local_id(0);
    int row_pair = tid >> 4, lane = tid & 15, row0 = (wid * 8 + row_pair) * 2;
    if (row0 >= out_rows) return;
    int blocks = in_dim >> 7; ulong rb = (ulong)blocks * 32ul;
    int sub_b = lane >> 3, gp0 = (lane & 7) << 2;
    global const float* x = arena + in_off;
    global const uchar* rp0 = wv + w_off + (ulong)row0 * rb; global const uchar* rp1 = rp0 + rb;
    float s0 = 0.0f, s1 = 0.0f;
    for (int b = sub_b; b < blocks; b += 2) {
        int xb = b << 7;
        float4 x0=vload4(0,x+xb+gp0), x1=vload4(0,x+xb+32+gp0), x2=vload4(0,x+xb+64+gp0), x3=vload4(0,x+xb+96+gp0);
        uint w0 = *(global const uint*)(rp0 + (ulong)b * 32ul + (ulong)gp0);
        uchar b00=(uchar)w0,b01=(uchar)(w0>>8),b02=(uchar)(w0>>16),b03=(uchar)(w0>>24);
        s0 += ((float)((b00>>6)&3)-1.f)*x0.s0 + ((float)((b00>>4)&3)-1.f)*x1.s0 + ((float)((b00>>2)&3)-1.f)*x2.s0 + ((float)(b00&3)-1.f)*x3.s0
            + ((float)((b01>>6)&3)-1.f)*x0.s1 + ((float)((b01>>4)&3)-1.f)*x1.s1 + ((float)((b01>>2)&3)-1.f)*x2.s1 + ((float)(b01&3)-1.f)*x3.s1
            + ((float)((b02>>6)&3)-1.f)*x0.s2 + ((float)((b02>>4)&3)-1.f)*x1.s2 + ((float)((b02>>2)&3)-1.f)*x2.s2 + ((float)(b02&3)-1.f)*x3.s2
            + ((float)((b03>>6)&3)-1.f)*x0.s3 + ((float)((b03>>4)&3)-1.f)*x1.s3 + ((float)((b03>>2)&3)-1.f)*x2.s3 + ((float)(b03&3)-1.f)*x3.s3;
        uint w1 = *(global const uint*)(rp1 + (ulong)b * 32ul + (ulong)gp0);
        uchar b10=(uchar)w1,b11=(uchar)(w1>>8),b12=(uchar)(w1>>16),b13=(uchar)(w1>>24);
        s1 += ((float)((b10>>6)&3)-1.f)*x0.s0 + ((float)((b10>>4)&3)-1.f)*x1.s0 + ((float)((b10>>2)&3)-1.f)*x2.s0 + ((float)(b10&3)-1.f)*x3.s0
            + ((float)((b11>>6)&3)-1.f)*x0.s1 + ((float)((b11>>4)&3)-1.f)*x1.s1 + ((float)((b11>>2)&3)-1.f)*x2.s1 + ((float)(b11&3)-1.f)*x3.s1
            + ((float)((b12>>6)&3)-1.f)*x0.s2 + ((float)((b12>>4)&3)-1.f)*x1.s2 + ((float)((b12>>2)&3)-1.f)*x2.s2 + ((float)(b12&3)-1.f)*x3.s2
            + ((float)((b13>>6)&3)-1.f)*x0.s3 + ((float)((b13>>4)&3)-1.f)*x1.s3 + ((float)((b13>>2)&3)-1.f)*x2.s3 + ((float)(b13&3)-1.f)*x3.s3;
    }
    local float lr[256]; lr[tid]=s0; lr[128+tid]=s1; barrier(CLK_LOCAL_MEM_FENCE);
    if (lane<8){lr[tid]+=lr[tid+8];lr[128+tid]+=lr[128+tid+8];} barrier(CLK_LOCAL_MEM_FENCE);
    if (lane<4){lr[tid]+=lr[tid+4];lr[128+tid]+=lr[128+tid+4];} barrier(CLK_LOCAL_MEM_FENCE);
    if (lane<2){lr[tid]+=lr[tid+2];lr[128+tid]+=lr[128+tid+2];} barrier(CLK_LOCAL_MEM_FENCE);
    if (lane==0) {
        float sc = *(global const float*)(wv + sc_off);
        float v0 = (lr[tid]+lr[tid+1])*sc, v1 = (lr[128+tid]+lr[128+tid+1])*sc;
        if (add_res) { arena[out_off+row0]+=v0; arena[out_off+row0+1]+=v1; }
        else { arena[out_off+row0]=v0; arena[out_off+row0+1]=v1; }
    }
}

kernel void ref_rope_kv_bn(global float* arena, int layer, int pos) {
    int h = get_global_id(0); if (h >= NUM_HEADS) return;
    global float* q = arena + OFF_Q; global float* k = arena + OFF_K; global const float* v = arena + OFF_V; global float* kv = arena + OFF_KV;
    int q_off = h * HEAD_DIM;
    for (int i = 0; i < HEAD_DIM; i += 2) {
        float th = (float)pos * native_powr(ROPE_BASE, -(float)i / (float)HEAD_DIM);
        float c = cos(th), s = sin(th), a = q[q_off+i], b = q[q_off+i+1];
        q[q_off+i] = a*c - b*s; q[q_off+i+1] = a*s + b*c;
    }
    if (h < NUM_KV_HEADS) {
        int k_off = h * HEAD_DIM;
        for (int i = 0; i < HEAD_DIM; i += 2) {
            float th = (float)pos * native_powr(ROPE_BASE, -(float)i / (float)HEAD_DIM);
            float c = cos(th), s = sin(th), a = k[k_off+i], b = k[k_off+i+1];
            k[k_off+i] = a*c - b*s; k[k_off+i+1] = a*s + b*c;
        }
        ulong lk = (ulong)layer * 2ul * MAX_CONTEXT * KV_DIM; ulong lv = lk + MAX_CONTEXT * KV_DIM;
        ulong kd = lk + (ulong)pos * KV_DIM + k_off; ulong vd = lv + (ulong)pos * KV_DIM + k_off;
        for (int i = 0; i < HEAD_DIM; i++) { kv[kd+i] = k[k_off+i]; kv[vd+i] = v[k_off+i]; }
    }
}

kernel void ref_gqa_bn(global float* arena, int layer, int pos) {
    int hq = get_group_id(0), tid = get_local_id(0);
    int hkv = hq >> 2, q_off = hq * HEAD_DIM, kv_off = hkv * HEAD_DIM;
    ulong lk = (ulong)layer * 2ul * MAX_CONTEXT * KV_DIM; ulong lv = lk + MAX_CONTEXT * KV_DIM;
    global const float* q = arena + OFF_Q; global const float* kv = arena + OFF_KV; global float* att = arena + OFF_ATT;
    int np = pos + 1;
    local float ls[MAX_CONTEXT]; local float lr[128]; local float lm; local float lsum;
    for (int p = tid; p < np; p += 128) {
        ulong pk = lk + (ulong)p * KV_DIM + kv_off; float dot = 0.0f;
        for (int i = 0; i < HEAD_DIM; i++) dot += q[q_off+i] * kv[pk+i];
        ls[p] = dot * 0.088388347648f;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    float mv = -1e9f; for (int p = tid; p < np; p += 128) if (ls[p] > mv) mv = ls[p];
    lr[tid] = mv; barrier(CLK_LOCAL_MEM_FENCE);
    for (int s = 64; s > 0; s >>= 1) { if (tid < s && lr[tid+s] > lr[tid]) lr[tid] = lr[tid+s]; barrier(CLK_LOCAL_MEM_FENCE); }
    if (tid == 0) lm = lr[0]; barrier(CLK_LOCAL_MEM_FENCE);
    float ss = 0.0f; for (int p = tid; p < np; p += 128) { float e = native_exp(ls[p] - lm); ls[p] = e; ss += e; }
    lr[tid] = ss; barrier(CLK_LOCAL_MEM_FENCE);
    for (int s = 64; s > 0; s >>= 1) { if (tid < s) lr[tid] += lr[tid+s]; barrier(CLK_LOCAL_MEM_FENCE); }
    if (tid == 0) lsum = lr[0]; barrier(CLK_LOCAL_MEM_FENCE);
    float inv = 1.0f / (lsum + 1e-6f);
    for (int p = tid; p < np; p += 128) ls[p] *= inv;
    barrier(CLK_LOCAL_MEM_FENCE);
    float acc = 0.0f; for (int p = 0; p < np; p++) acc += ls[p] * kv[lv + (ulong)p * KV_DIM + kv_off + tid];
    att[q_off + tid] = acc;
}

kernel void ref_ffn_relu2_bn(global float* arena, global const uchar* wv, ulong wg_off, ulong wg_sc, ulong wu_off, ulong wu_sc) {
    int wid = get_group_id(0), tid = get_local_id(0);
    int row_pair = tid >> 4, lane = tid & 15, row = wid * 8 + row_pair;
    if (row >= HIDDEN_DIM) return;
    int blocks = DIM >> 7; ulong rb = (ulong)blocks * 32ul; int sub_b = lane >> 3, gp0 = (lane & 7) << 2;
    global const float* nx = arena + OFF_NORM;
    global const uchar* rpg = wv + wg_off + (ulong)row * rb; global const uchar* rpu = wv + wu_off + (ulong)row * rb;
    float sg = 0.0f, su = 0.0f;
    for (int b = sub_b; b < blocks; b += 2) {
        int xb = b << 7;
        float4 x0=vload4(0,nx+xb+gp0), x1=vload4(0,nx+xb+32+gp0), x2=vload4(0,nx+xb+64+gp0), x3=vload4(0,nx+xb+96+gp0);
        uint wg = *(global const uint*)(rpg + (ulong)b * 32ul + (ulong)gp0);
        uchar g0=(uchar)wg,g1=(uchar)(wg>>8),g2=(uchar)(wg>>16),g3=(uchar)(wg>>24);
        sg += ((float)((g0>>6)&3)-1.f)*x0.s0 + ((float)((g0>>4)&3)-1.f)*x1.s0 + ((float)((g0>>2)&3)-1.f)*x2.s0 + ((float)(g0&3)-1.f)*x3.s0
            + ((float)((g1>>6)&3)-1.f)*x0.s1 + ((float)((g1>>4)&3)-1.f)*x1.s1 + ((float)((g1>>2)&3)-1.f)*x2.s1 + ((float)(g1&3)-1.f)*x3.s1
            + ((float)((g2>>6)&3)-1.f)*x0.s2 + ((float)((g2>>4)&3)-1.f)*x1.s2 + ((float)((g2>>2)&3)-1.f)*x2.s2 + ((float)(g2&3)-1.f)*x3.s2
            + ((float)((g3>>6)&3)-1.f)*x0.s3 + ((float)((g3>>4)&3)-1.f)*x1.s3 + ((float)((g3>>2)&3)-1.f)*x2.s3 + ((float)(g3&3)-1.f)*x3.s3;
        uint wu = *(global const uint*)(rpu + (ulong)b * 32ul + (ulong)gp0);
        uchar u0=(uchar)wu,u1=(uchar)(wu>>8),u2=(uchar)(wu>>16),u3=(uchar)(wu>>24);
        su += ((float)((u0>>6)&3)-1.f)*x0.s0 + ((float)((u0>>4)&3)-1.f)*x1.s0 + ((float)((u0>>2)&3)-1.f)*x2.s0 + ((float)(u0&3)-1.f)*x3.s0
            + ((float)((u1>>6)&3)-1.f)*x0.s1 + ((float)((u1>>4)&3)-1.f)*x1.s1 + ((float)((u1>>2)&3)-1.f)*x2.s1 + ((float)(u1&3)-1.f)*x3.s1
            + ((float)((u2>>6)&3)-1.f)*x0.s2 + ((float)((u2>>4)&3)-1.f)*x1.s2 + ((float)((u2>>2)&3)-1.f)*x2.s2 + ((float)(u2&3)-1.f)*x3.s2
            + ((float)((u3>>6)&3)-1.f)*x0.s3 + ((float)((u3>>4)&3)-1.f)*x1.s3 + ((float)((u3>>2)&3)-1.f)*x2.s3 + ((float)(u3&3)-1.f)*x3.s3;
    }
    local float lr[256]; lr[tid]=sg; lr[128+tid]=su; barrier(CLK_LOCAL_MEM_FENCE);
    if (lane<8){lr[tid]+=lr[tid+8];lr[128+tid]+=lr[128+tid+8];} barrier(CLK_LOCAL_MEM_FENCE);
    if (lane<4){lr[tid]+=lr[tid+4];lr[128+tid]+=lr[128+tid+4];} barrier(CLK_LOCAL_MEM_FENCE);
    if (lane<2){lr[tid]+=lr[tid+2];lr[128+tid]+=lr[128+tid+2];} barrier(CLK_LOCAL_MEM_FENCE);
    if (lane==0) {
        float g = (lr[tid]+lr[tid+1]) * (*(global const float*)(wv + wg_sc));
        float u = (lr[128+tid]+lr[128+tid+1]) * (*(global const float*)(wv + wu_sc));
        float r = fmax(0.0f, g); arena[OFF_FFN + row] = (r * r) * u;
    }
}

kernel void ref_lm_head_bn(global float* arena, global const uchar* wv, ulong off_embd) {
    int wid = get_group_id(0), tid = get_local_id(0);
    int row_pair = tid >> 4, lane = tid & 15, v0 = (wid * 8 + row_pair) * 2;
    global const float* nx = arena + OFF_NORM;
    float s0 = 0.0f, s1 = 0.0f;
    if (v0 < VOCAB_SIZE) {
        global const ushort* r0 = (global const ushort*)(wv + off_embd + (ulong)v0 * DIM * 2ul); global const ushort* r1 = r0 + DIM;
        for (int i = lane * 8; i < DIM; i += 128) {
            float8 x0 = vload8(0, nx + i); ushort8 w0 = vload8(0, r0 + i), w1 = vload8(0, r1 + i);
            s0 += half_to_float(w0.s0)*x0.s0 + half_to_float(w0.s1)*x0.s1 + half_to_float(w0.s2)*x0.s2 + half_to_float(w0.s3)*x0.s3
                + half_to_float(w0.s4)*x0.s4 + half_to_float(w0.s5)*x0.s5 + half_to_float(w0.s6)*x0.s6 + half_to_float(w0.s7)*x0.s7;
            s1 += half_to_float(w1.s0)*x0.s0 + half_to_float(w1.s1)*x0.s1 + half_to_float(w1.s2)*x0.s2 + half_to_float(w1.s3)*x0.s3
                + half_to_float(w1.s4)*x0.s4 + half_to_float(w1.s5)*x0.s5 + half_to_float(w1.s6)*x0.s6 + half_to_float(w1.s7)*x0.s7;
        }
    }
    local float lr[256]; lr[tid]=s0; lr[128+tid]=s1; barrier(CLK_LOCAL_MEM_FENCE);
    if (lane<8){lr[tid]+=lr[tid+8];lr[128+tid]+=lr[128+tid+8];} barrier(CLK_LOCAL_MEM_FENCE);
    if (lane<4){lr[tid]+=lr[tid+4];lr[128+tid]+=lr[128+tid+4];} barrier(CLK_LOCAL_MEM_FENCE);
    if (lane<2){lr[tid]+=lr[tid+2];lr[128+tid]+=lr[128+tid+2];} barrier(CLK_LOCAL_MEM_FENCE);
    if (lane==0 && v0 < VOCAB_SIZE) { arena[OFF_LOGITS+v0]=lr[tid]+lr[tid+1]; arena[OFF_LOGITS+v0+1]=lr[128+tid]+lr[128+tid+1]; }
}
