// ==============================================================================
// GPU-LLM-011: Falcon3-7B-Instruct 1.58-bit (I2_S) — Motor F2 Otimizado & Autonomo
// Target: AMD Radeon RX 6600 (gfx1032, Wave32, OpenCL C 2.0, Device-Side Enqueue)
// Arquitetura: 28 camadas | Dim 3072 | FFN 23040 | 12 Q / 4 KV Heads | HeadDim 256
// Vocabulario: 131080 | RoPE Base: 1000042.0 | RMSNorm Eps: 1e-6 | EOS: 11
// ==============================================================================

#define DIM 3072
#define HIDDEN_DIM 23040
#define NUM_HEADS 12
#define NUM_KV_HEADS 4
#define HEAD_DIM 256
#define KV_DIM 1024
#define VOCAB_SIZE 131080
#define MAX_CONTEXT 512
#define NUM_LAYERS 28
#define RMS_EPS 1e-6f
#define ROPE_BASE 1000042.0f

#define OFF_X       0
#define OFF_NORM    3072
#define OFF_Q       6144
#define OFF_K       9216
#define OFF_V       10240
#define OFF_ATT     11264
#define OFF_FFN     18432
#define OFF_LOGITS  43008
#define OFF_KV      174088

typedef struct {
    ulong off_embd;
    ulong off_out_norm;
    ulong off_lm_head;
    ulong attn_norm[NUM_LAYERS];
    ulong attn_q[NUM_LAYERS];
    ulong attn_q_sc[NUM_LAYERS];
    ulong attn_k[NUM_LAYERS];
    ulong attn_k_sc[NUM_LAYERS];
    ulong attn_v[NUM_LAYERS];
    ulong attn_v_sc[NUM_LAYERS];
    ulong attn_out[NUM_LAYERS];
    ulong attn_out_sc[NUM_LAYERS];
    ulong ffn_norm[NUM_LAYERS];
    ulong ffn_gate[NUM_LAYERS];
    ulong ffn_gate_sc[NUM_LAYERS];
    ulong ffn_up[NUM_LAYERS];
    ulong ffn_up_sc[NUM_LAYERS];
    ulong ffn_down[NUM_LAYERS];
    ulong ffn_down_sc[NUM_LAYERS];
} Falcon3LayoutStruct;

typedef struct {
    int current_token;
    int token_position;
    int max_tokens;
    int eos_token;
    int generation_finished;
    int prompt_len;
    int generated_count;
    int total_engine_dispatches;
    int dispatches_attempted;
    int dispatches_enqueued;
    int dispatches_failed;
    int last_error_code;
    int failed_stage;
} AutonomousGpuStateF3;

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

// ==============================================================================
// OPERADORES RDNA2 ZERO-LDS-BLOAT & UINT-COALESCED PARA FALCON3-7B I2_S
// ==============================================================================

kernel __attribute__((reqd_work_group_size(64, 1, 1)))
void op_embed_f16_f3(
    global const AutonomousGpuStateF3* state,
    global float* arena,
    global const uchar* weights_vram,
    ulong embed_offset
) {
    int gid = get_global_id(0);
    if (gid >= DIM) return;
    int tok = state->current_token;
    ulong byte_off = embed_offset + ((ulong)tok * (ulong)DIM + (ulong)gid) * 2ul;
    arena[OFF_X + gid] = half_to_float(*(global const ushort*)(weights_vram + byte_off));
}

kernel __attribute__((reqd_work_group_size(256, 1, 1)))
void op_rmsnorm_f3(
    global float* arena,
    global const uchar* weights_vram,
    ulong norm_off
) {
    local float ls[256];
    int tid = get_local_id(0);
    global const float* x = arena + OFF_X;
    global float* nx = arena + OFF_NORM;
    float sq = 0.0f;
    for (int i = tid; i < DIM; i += 256) {
        float v = x[i];
        sq += v * v;
    }
    ls[tid] = sq;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) ls[tid] += ls[tid + s];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float sc = rsqrt((ls[0] / (float)DIM) + RMS_EPS);
    global const float* w = (global const float*)(weights_vram + norm_off);
    for (int i = tid; i < DIM; i += 256) {
        nx[i] = (x[i] * sc) * w[i];
    }
}

// Q/K/V I2_S coalesced uint loads + 2 rows/pair reusing float4 activations
kernel __attribute__((reqd_work_group_size(128, 1, 1)))
void op_qkv_f3(
    global float* arena,
    global const uchar* weights_vram,
    global const Falcon3LayoutStruct* layout,
    int l
) {
    local float l_red[256];
    int tid = get_local_id(0);
    int row_pair = tid >> 4;
    int lane = tid & 15;
    int row0 = (get_group_id(0) * 8 + row_pair) * 2;
    global const float* nx = arena + OFF_NORM;

    float sum0 = 0.0f, sum1 = 0.0f;
    global float* out_ptr = 0;
    int local_row0 = 0;
    float w_sc = 0.0f;

    if (row0 < 5120) {
        const int blocks = DIM >> 7;
        const ulong row_bytes = (ulong)blocks * 32ul;
        global const uchar* rp0;
        if (row0 < 3072) {
            local_row0 = row0;
            rp0 = weights_vram + layout->attn_q[l] + (ulong)local_row0 * row_bytes;
            w_sc = *(global const float*)(weights_vram + layout->attn_q_sc[l]);
            out_ptr = arena + OFF_Q;
        } else if (row0 < 4096) {
            local_row0 = row0 - 3072;
            rp0 = weights_vram + layout->attn_k[l] + (ulong)local_row0 * row_bytes;
            w_sc = *(global const float*)(weights_vram + layout->attn_k_sc[l]);
            out_ptr = arena + OFF_K;
        } else {
            local_row0 = row0 - 4096;
            rp0 = weights_vram + layout->attn_v[l] + (ulong)local_row0 * row_bytes;
            w_sc = *(global const float*)(weights_vram + layout->attn_v_sc[l]);
            out_ptr = arena + OFF_V;
        }
        global const uchar* rp1 = rp0 + row_bytes;
        int sub_b = lane >> 3;
        int gp0 = (lane & 7) << 2;

        for (int b = sub_b; b < blocks; b += 2) {
            int xb = b << 7;
            float4 x0 = vload4(0, nx + xb + gp0);
            float4 x1 = vload4(0, nx + xb + 32 + gp0);
            float4 x2 = vload4(0, nx + xb + 64 + gp0);
            float4 x3 = vload4(0, nx + xb + 96 + gp0);

            uint w0 = *(global const uint*)(rp0 + (ulong)b * 32ul + (ulong)gp0);
            uchar b00 = (uchar)(w0), b01 = (uchar)(w0 >> 8), b02 = (uchar)(w0 >> 16), b03 = (uchar)(w0 >> 24);
            sum0 += ((float)((b00>>6)&3)-1.f)*x0.s0 + ((float)((b00>>4)&3)-1.f)*x1.s0 + ((float)((b00>>2)&3)-1.f)*x2.s0 + ((float)(b00&3)-1.f)*x3.s0
                  + ((float)((b01>>6)&3)-1.f)*x0.s1 + ((float)((b01>>4)&3)-1.f)*x1.s1 + ((float)((b01>>2)&3)-1.f)*x2.s1 + ((float)(b01&3)-1.f)*x3.s1
                  + ((float)((b02>>6)&3)-1.f)*x0.s2 + ((float)((b02>>4)&3)-1.f)*x1.s2 + ((float)((b02>>2)&3)-1.f)*x2.s2 + ((float)(b02&3)-1.f)*x3.s2
                  + ((float)((b03>>6)&3)-1.f)*x0.s3 + ((float)((b03>>4)&3)-1.f)*x1.s3 + ((float)((b03>>2)&3)-1.f)*x2.s3 + ((float)(b03&3)-1.f)*x3.s3;

            uint w1 = *(global const uint*)(rp1 + (ulong)b * 32ul + (ulong)gp0);
            uchar b10 = (uchar)(w1), b11 = (uchar)(w1 >> 8), b12 = (uchar)(w1 >> 16), b13 = (uchar)(w1 >> 24);
            sum1 += ((float)((b10>>6)&3)-1.f)*x0.s0 + ((float)((b10>>4)&3)-1.f)*x1.s0 + ((float)((b10>>2)&3)-1.f)*x2.s0 + ((float)(b10&3)-1.f)*x3.s0
                  + ((float)((b11>>6)&3)-1.f)*x0.s1 + ((float)((b11>>4)&3)-1.f)*x1.s1 + ((float)((b11>>2)&3)-1.f)*x2.s1 + ((float)(b11&3)-1.f)*x3.s1
                  + ((float)((b12>>6)&3)-1.f)*x0.s2 + ((float)((b12>>4)&3)-1.f)*x1.s2 + ((float)((b12>>2)&3)-1.f)*x2.s2 + ((float)(b12&3)-1.f)*x3.s2
                  + ((float)((b13>>6)&3)-1.f)*x0.s3 + ((float)((b13>>4)&3)-1.f)*x1.s3 + ((float)((b13>>2)&3)-1.f)*x2.s3 + ((float)(b13&3)-1.f)*x3.s3;
        }
    }

    l_red[tid] = sum0;
    l_red[128 + tid] = sum1;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lane < 8) { l_red[tid] += l_red[tid + 8]; l_red[128 + tid] += l_red[128 + tid + 8]; }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lane < 4) { l_red[tid] += l_red[tid + 4]; l_red[128 + tid] += l_red[128 + tid + 4]; }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lane < 2) { l_red[tid] += l_red[tid + 2]; l_red[128 + tid] += l_red[128 + tid + 2]; }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lane == 0 && row0 < 5120) {
        out_ptr[local_row0]     = (l_red[tid] + l_red[tid + 1]) * w_sc;
        out_ptr[local_row0 + 1] = (l_red[128 + tid] + l_red[128 + tid + 1]) * w_sc;
    }
}

kernel __attribute__((reqd_work_group_size(32, 1, 1)))
void op_rope_f3(
    global const AutonomousGpuStateF3* state,
    global float* arena,
    int l
) {
    int h = get_global_id(0);
    if (h >= NUM_HEADS) return;
    int pos = state->token_position;
    global float* q = arena + OFF_Q;
    global float* k = arena + OFF_K;
    global const float* v = arena + OFF_V;
    global float* kv_cache = arena + OFF_KV;

    int q_off = h * HEAD_DIM;
    for (int i = 0; i < HEAD_DIM; i += 2) {
        float freq = native_powr(ROPE_BASE, -(float)i / (float)HEAD_DIM);
        float th = (float)pos * freq;
        float c = cos(th); float s = sin(th);
        float v0 = q[q_off + i]; float v1 = q[q_off + i + 1];
        q[q_off + i]     = v0 * c - v1 * s;
        q[q_off + i + 1] = v0 * s + v1 * c;
    }
    if (h < NUM_KV_HEADS) {
        int k_off = h * HEAD_DIM;
        for (int i = 0; i < HEAD_DIM; i += 2) {
            float freq = native_powr(ROPE_BASE, -(float)i / (float)HEAD_DIM);
            float th = (float)pos * freq;
            float c = cos(th); float s = sin(th);
            float k0 = k[k_off + i]; float k1 = k[k_off + i + 1];
            k[k_off + i]     = k0 * c - k1 * s;
            k[k_off + i + 1] = k0 * s + k1 * c;
        }
        ulong layer_k_base = (ulong)l * 2ul * (ulong)MAX_CONTEXT * (ulong)KV_DIM;
        ulong layer_v_base = layer_k_base + ((ulong)MAX_CONTEXT * (ulong)KV_DIM);
        ulong k_dest = layer_k_base + ((ulong)pos * (ulong)KV_DIM) + (ulong)k_off;
        ulong v_dest = layer_v_base + ((ulong)pos * (ulong)KV_DIM) + (ulong)k_off;
        for (int i = 0; i < HEAD_DIM; i++) {
            kv_cache[k_dest + (ulong)i] = k[k_off + i];
            kv_cache[v_dest + (ulong)i] = v[k_off + i];
        }
    }
}

kernel __attribute__((reqd_work_group_size(32, 1, 1)))
void op_attn_f3(
    global const AutonomousGpuStateF3* state,
    global float* arena,
    int l
) {
    int hq = get_group_id(0);
    int tid = get_local_id(0);
    int pos = state->token_position;
    global const float* q = arena + OFF_Q;
    global const float* kv_cache = arena + OFF_KV;
    global float* att_out = arena + OFF_ATT;

    local float s_scores[MAX_CONTEXT];
    local float s_max, s_sum_exp, l_red[32];

    if (hq < NUM_HEADS) {
        int hkv = hq / 3;
        int q_off = hq * HEAD_DIM;
        int kv_off = hkv * HEAD_DIM;
        ulong layer_k_base = (ulong)l * 2ul * (ulong)MAX_CONTEXT * (ulong)KV_DIM;
        ulong layer_v_base = layer_k_base + ((ulong)MAX_CONTEXT * (ulong)KV_DIM);

        if (tid == 0) { s_max = -1e9f; s_sum_exp = 0.0f; }
        barrier(CLK_LOCAL_MEM_FENCE);

        int np = pos + 1;
        if (np > MAX_CONTEXT) np = MAX_CONTEXT;

        for (int p = tid; p < np; p += 32) {
            ulong pk = layer_k_base + ((ulong)p * (ulong)KV_DIM) + (ulong)kv_off;
            float dot = 0.0f;
            for (int i = 0; i < HEAD_DIM; i++) dot += q[q_off + i] * kv_cache[pk + (ulong)i];
            s_scores[p] = dot * 0.0625f;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        float lm = -1e9f;
        for (int p = tid; p < np; p += 32) { if (s_scores[p] > lm) lm = s_scores[p]; }
        l_red[tid] = lm;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int s = 16; s > 0; s >>= 1) {
            if (tid < s && l_red[tid + s] > l_red[tid]) l_red[tid] = l_red[tid + s];
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        if (tid == 0) s_max = l_red[0];
        barrier(CLK_LOCAL_MEM_FENCE);

        float ls = 0.0f;
        for (int p = tid; p < np; p += 32) {
            float e = native_exp(s_scores[p] - s_max);
            s_scores[p] = e;
            ls += e;
        }
        l_red[tid] = ls;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int s = 16; s > 0; s >>= 1) {
            if (tid < s) l_red[tid] += l_red[tid + s];
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        if (tid == 0) s_sum_exp = l_red[0];
        barrier(CLK_LOCAL_MEM_FENCE);

        float inv = 1.0f / (s_sum_exp + 1e-6f);
        for (int p = tid; p < np; p += 32) s_scores[p] *= inv;
        barrier(CLK_LOCAL_MEM_FENCE);

        for (int i = tid; i < HEAD_DIM; i += 32) {
            float acc = 0.0f;
            for (int p = 0; p < np; p++) {
                ulong pv = layer_v_base + ((ulong)p * (ulong)KV_DIM) + (ulong)kv_off;
                acc += s_scores[p] * kv_cache[pv + (ulong)i];
            }
            att_out[q_off + i] = acc;
        }
    }
}

kernel __attribute__((reqd_work_group_size(128, 1, 1)))
void op_matmul_res_f3(
    global float* arena,
    int in_off,
    global const uchar* weights_vram,
    ulong data_off,
    ulong scale_off,
    int in_dim
) {
    local float l_red[256];
    int tid = get_local_id(0);
    int row_pair = tid >> 4;
    int lane = tid & 15;
    int row0 = (get_group_id(0) * 8 + row_pair) * 2;

    global float* x_buf = arena + OFF_X;
    global const float* in_buf = arena + in_off;

    float sum0 = 0.0f, sum1 = 0.0f;
    if (row0 < DIM) {
        int blocks = in_dim >> 7;
        ulong row_bytes = (ulong)blocks * 32ul;
        global const uchar* rp0 = weights_vram + data_off + (ulong)row0 * row_bytes;
        global const uchar* rp1 = rp0 + row_bytes;
        int sub_b = lane >> 3;
        int gp0 = (lane & 7) << 2;
        for (int b = sub_b; b < blocks; b += 2) {
            int xb = b << 7;
            float4 x0 = vload4(0, in_buf + xb + gp0);
            float4 x1 = vload4(0, in_buf + xb + 32 + gp0);
            float4 x2 = vload4(0, in_buf + xb + 64 + gp0);
            float4 x3 = vload4(0, in_buf + xb + 96 + gp0);

            uint w0 = *(global const uint*)(rp0 + (ulong)b * 32ul + (ulong)gp0);
            uchar b00 = (uchar)(w0), b01 = (uchar)(w0 >> 8), b02 = (uchar)(w0 >> 16), b03 = (uchar)(w0 >> 24);
            sum0 += ((float)((b00>>6)&3)-1.f)*x0.s0 + ((float)((b00>>4)&3)-1.f)*x1.s0 + ((float)((b00>>2)&3)-1.f)*x2.s0 + ((float)(b00&3)-1.f)*x3.s0
                  + ((float)((b01>>6)&3)-1.f)*x0.s1 + ((float)((b01>>4)&3)-1.f)*x1.s1 + ((float)((b01>>2)&3)-1.f)*x2.s1 + ((float)(b01&3)-1.f)*x3.s1
                  + ((float)((b02>>6)&3)-1.f)*x0.s2 + ((float)((b02>>4)&3)-1.f)*x1.s2 + ((float)((b02>>2)&3)-1.f)*x2.s2 + ((float)(b02&3)-1.f)*x3.s2
                  + ((float)((b03>>6)&3)-1.f)*x0.s3 + ((float)((b03>>4)&3)-1.f)*x1.s3 + ((float)((b03>>2)&3)-1.f)*x2.s3 + ((float)(b03&3)-1.f)*x3.s3;

            uint w1 = *(global const uint*)(rp1 + (ulong)b * 32ul + (ulong)gp0);
            uchar b10 = (uchar)(w1), b11 = (uchar)(w1 >> 8), b12 = (uchar)(w1 >> 16), b13 = (uchar)(w1 >> 24);
            sum1 += ((float)((b10>>6)&3)-1.f)*x0.s0 + ((float)((b10>>4)&3)-1.f)*x1.s0 + ((float)((b10>>2)&3)-1.f)*x2.s0 + ((float)(b10&3)-1.f)*x3.s0
                  + ((float)((b11>>6)&3)-1.f)*x0.s1 + ((float)((b11>>4)&3)-1.f)*x1.s1 + ((float)((b11>>2)&3)-1.f)*x2.s1 + ((float)(b11&3)-1.f)*x3.s1
                  + ((float)((b12>>6)&3)-1.f)*x0.s2 + ((float)((b12>>4)&3)-1.f)*x1.s2 + ((float)((b12>>2)&3)-1.f)*x2.s2 + ((float)(b12&3)-1.f)*x3.s2
                  + ((float)((b13>>6)&3)-1.f)*x0.s3 + ((float)((b13>>4)&3)-1.f)*x1.s3 + ((float)((b13>>2)&3)-1.f)*x2.s3 + ((float)(b13&3)-1.f)*x3.s3;
        }
    }
    l_red[tid] = sum0; l_red[128 + tid] = sum1;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lane < 8) { l_red[tid] += l_red[tid + 8]; l_red[128 + tid] += l_red[128 + tid + 8]; }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lane < 4) { l_red[tid] += l_red[tid + 4]; l_red[128 + tid] += l_red[128 + tid + 4]; }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lane < 2) { l_red[tid] += l_red[tid + 2]; l_red[128 + tid] += l_red[128 + tid + 2]; }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lane == 0 && row0 < DIM) {
        float w_sc = *(global const float*)(weights_vram + scale_off);
        x_buf[row0]     += (l_red[tid] + l_red[tid + 1]) * w_sc;
        x_buf[row0 + 1] += (l_red[128 + tid] + l_red[128 + tid + 1]) * w_sc;
    }
}

kernel __attribute__((reqd_work_group_size(128, 1, 1)))
void op_ffn_swiglu_f3(
    global float* arena,
    global const uchar* weights_vram,
    global const Falcon3LayoutStruct* layout,
    int l
) {
    local float l_red[256];
    int tid = get_local_id(0);
    int row = get_group_id(0) * 8 + (tid >> 4);
    int lane = tid & 15;
    global const float* nx = arena + OFF_NORM;
    global float* ffn_act = arena + OFF_FFN;

    float sg = 0.0f, su = 0.0f;
    if (row < HIDDEN_DIM) {
        const int blocks = DIM >> 7;
        const ulong rb = (ulong)blocks * 32ul;
        global const uchar* rpg = weights_vram + layout->ffn_gate[l] + (ulong)row * rb;
        global const uchar* rpu = weights_vram + layout->ffn_up[l]   + (ulong)row * rb;
        int sub_b = lane >> 3;
        int gp0 = (lane & 7) << 2;
        for (int b = sub_b; b < blocks; b += 2) {
            int xb = b << 7;
            float4 x0 = vload4(0, nx + xb + gp0);
            float4 x1 = vload4(0, nx + xb + 32 + gp0);
            float4 x2 = vload4(0, nx + xb + 64 + gp0);
            float4 x3 = vload4(0, nx + xb + 96 + gp0);

            uint wg = *(global const uint*)(rpg + (ulong)b * 32ul + (ulong)gp0);
            uchar g0 = (uchar)(wg), g1 = (uchar)(wg >> 8), g2 = (uchar)(wg >> 16), g3 = (uchar)(wg >> 24);
            sg += ((float)((g0>>6)&3)-1.f)*x0.s0 + ((float)((g0>>4)&3)-1.f)*x1.s0 + ((float)((g0>>2)&3)-1.f)*x2.s0 + ((float)(g0&3)-1.f)*x3.s0
                + ((float)((g1>>6)&3)-1.f)*x0.s1 + ((float)((g1>>4)&3)-1.f)*x1.s1 + ((float)((g1>>2)&3)-1.f)*x2.s1 + ((float)(g1&3)-1.f)*x3.s1
                + ((float)((g2>>6)&3)-1.f)*x0.s2 + ((float)((g2>>4)&3)-1.f)*x1.s2 + ((float)((g2>>2)&3)-1.f)*x2.s2 + ((float)(g2&3)-1.f)*x3.s2
                + ((float)((g3>>6)&3)-1.f)*x0.s3 + ((float)((g3>>4)&3)-1.f)*x1.s3 + ((float)((g3>>2)&3)-1.f)*x2.s3 + ((float)(g3&3)-1.f)*x3.s3;

            uint wu = *(global const uint*)(rpu + (ulong)b * 32ul + (ulong)gp0);
            uchar u0 = (uchar)(wu), u1 = (uchar)(wu >> 8), u2 = (uchar)(wu >> 16), u3 = (uchar)(wu >> 24);
            su += ((float)((u0>>6)&3)-1.f)*x0.s0 + ((float)((u0>>4)&3)-1.f)*x1.s0 + ((float)((u0>>2)&3)-1.f)*x2.s0 + ((float)(u0&3)-1.f)*x3.s0
                + ((float)((u1>>6)&3)-1.f)*x0.s1 + ((float)((u1>>4)&3)-1.f)*x1.s1 + ((float)((u1>>2)&3)-1.f)*x2.s1 + ((float)(u1&3)-1.f)*x3.s1
                + ((float)((u2>>6)&3)-1.f)*x0.s2 + ((float)((u2>>4)&3)-1.f)*x1.s2 + ((float)((u2>>2)&3)-1.f)*x2.s2 + ((float)(u2&3)-1.f)*x3.s2
                + ((float)((u3>>6)&3)-1.f)*x0.s3 + ((float)((u3>>4)&3)-1.f)*x1.s3 + ((float)((u3>>2)&3)-1.f)*x2.s3 + ((float)(u3&3)-1.f)*x3.s3;
        }
    }

    l_red[tid] = sg; l_red[128 + tid] = su;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lane < 8) { l_red[tid] += l_red[tid + 8]; l_red[128 + tid] += l_red[128 + tid + 8]; }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lane < 4) { l_red[tid] += l_red[tid + 4]; l_red[128 + tid] += l_red[128 + tid + 4]; }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lane < 2) { l_red[tid] += l_red[tid + 2]; l_red[128 + tid] += l_red[128 + tid + 2]; }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lane == 0 && row < HIDDEN_DIM) {
        float sc_g = *(global const float*)(weights_vram + layout->ffn_gate_sc[l]);
        float sc_u = *(global const float*)(weights_vram + layout->ffn_up_sc[l]);
        float g = (l_red[tid] + l_red[tid + 1]) * sc_g;
        float u = (l_red[128 + tid] + l_red[128 + tid + 1]) * sc_u;
        ffn_act[row] = (g / (1.0f + native_exp(-g))) * u;
    }
}

// Fast 2-row/pair LM Head F16: 16 rows/WG, reuses float8 norm_x!
kernel __attribute__((reqd_work_group_size(128, 1, 1)))
void op_lm_head_f16_f3(
    global float* arena,
    global const uchar* weights_vram,
    ulong off_lm_head
) {
    local float l_red[256];
    int tid = get_local_id(0);
    int row_pair = tid >> 4;
    int lane = tid & 15;
    int v0 = (get_group_id(0) * 8 + row_pair) * 2;
    global const float* norm_x = arena + OFF_NORM;
    global float* logits       = arena + OFF_LOGITS;

    float s0 = 0.0f, s1 = 0.0f;
    if (v0 < VOCAB_SIZE) {
        global const ushort* r0 = (global const ushort*)(weights_vram + off_lm_head + (ulong)v0 * (ulong)DIM * 2ul);
        global const ushort* r1 = r0 + DIM;
        for (int i = lane * 8; i < DIM; i += 128) {
            float8 x0 = vload8(0, norm_x + i);
            ushort8 w0 = vload8(0, r0 + i);
            ushort8 w1 = vload8(0, r1 + i);
            s0 += half_to_float(w0.s0)*x0.s0 + half_to_float(w0.s1)*x0.s1 + half_to_float(w0.s2)*x0.s2 + half_to_float(w0.s3)*x0.s3
                + half_to_float(w0.s4)*x0.s4 + half_to_float(w0.s5)*x0.s5 + half_to_float(w0.s6)*x0.s6 + half_to_float(w0.s7)*x0.s7;
            s1 += half_to_float(w1.s0)*x0.s0 + half_to_float(w1.s1)*x0.s1 + half_to_float(w1.s2)*x0.s2 + half_to_float(w1.s3)*x0.s3
                + half_to_float(w1.s4)*x0.s4 + half_to_float(w1.s5)*x0.s5 + half_to_float(w1.s6)*x0.s6 + half_to_float(w1.s7)*x0.s7;
        }
    }
    l_red[tid] = s0; l_red[128 + tid] = s1;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lane < 8) { l_red[tid] += l_red[tid + 8]; l_red[128 + tid] += l_red[128 + tid + 8]; }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lane < 4) { l_red[tid] += l_red[tid + 4]; l_red[128 + tid] += l_red[128 + tid + 4]; }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lane < 2) { l_red[tid] += l_red[tid + 2]; l_red[128 + tid] += l_red[128 + tid + 2]; }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lane == 0 && v0 < VOCAB_SIZE) {
        logits[v0]     = l_red[tid] + l_red[tid + 1];
        logits[v0 + 1] = l_red[128 + tid] + l_red[128 + tid + 1];
    }
}

// ==============================================================================
// ORQUESTRADOR AUTONOMO 100% GPU (5 ARGS, <= 10 SITIOS ENQUEUE_KERNEL)
// ==============================================================================

#define F3_ARGS \
    global AutonomousGpuStateF3* state, \
    global float* arena, \
    global const uchar* weights_vram, \
    global const Falcon3LayoutStruct* layout, \
    global int* tokens_io

#define PASS_F3_ARGS state, arena, weights_vram, layout, tokens_io

kernel void gpu_autonomous_controller_f3(F3_ARGS);
kernel void stage_attn_f3(F3_ARGS, int l);
kernel void stage_ffn_f3(F3_ARGS, int l);
kernel void stage_post_layers_f3(F3_ARGS);

#define ENQ_F3(q_dev, ndr_obj, stage_code, block_expr) \
    do { \
        state->dispatches_attempted++; \
        clk_event_t next_evt; \
        int rc; \
        if (!has_prev_evt) { \
            rc = enqueue_kernel(q_dev, CLK_ENQUEUE_FLAGS_NO_WAIT, ndr_obj, 0, NULL, &next_evt, block_expr); \
        } else { \
            clk_event_t wait_arr[1] = { prev_evt }; \
            rc = enqueue_kernel(q_dev, CLK_ENQUEUE_FLAGS_NO_WAIT, ndr_obj, 1, wait_arr, &next_evt, block_expr); \
            release_event(prev_evt); \
            has_prev_evt = false; \
        } \
        if (rc != CLK_SUCCESS) { \
            state->dispatches_failed++; \
            state->last_error_code = rc; \
            state->failed_stage = stage_code; \
            return; \
        } \
        state->dispatches_enqueued++; \
        prev_evt = next_evt; \
        has_prev_evt = true; \
    } while(0)

#define ENQ_NEXT_F3(q_dev, stage_code, block_expr) \
    do { \
        clk_event_t wait_arr[1] = { prev_evt }; \
        int rc_next = enqueue_kernel(q_dev, CLK_ENQUEUE_FLAGS_NO_WAIT, ndrange_1D(1, 1), 1, wait_arr, NULL, block_expr); \
        release_event(prev_evt); \
        has_prev_evt = false; \
        if (rc_next != CLK_SUCCESS) { \
            state->dispatches_failed++; \
            state->last_error_code = rc_next; \
            state->failed_stage = stage_code; \
            return; \
        } \
    } while(0)

kernel void stage_attn_f3(F3_ARGS, int l) {
    if (get_global_id(0) == 0) {
        queue_t q_dev = get_default_queue();
        clk_event_t prev_evt;
        bool has_prev_evt = false;
        ulong off_an = layout->attn_norm[l];
        ulong off_ao = layout->attn_out[l];
        ulong off_ao_sc = layout->attn_out_sc[l];
        int op_base = 1 + l * 8;

        ENQ_F3(q_dev, ndrange_1D(256, 256), op_base,
            ^{ op_rmsnorm_f3(arena, weights_vram, off_an); });

        ENQ_F3(q_dev, ndrange_1D(40960, 128), op_base + 1,
            ^{ op_qkv_f3(arena, weights_vram, layout, l); });

        ENQ_F3(q_dev, ndrange_1D(32, 32), op_base + 2,
            ^{ op_rope_f3(state, arena, l); });

        ENQ_F3(q_dev, ndrange_1D(384, 32), op_base + 3,
            ^{ op_attn_f3(state, arena, l); });

        ENQ_F3(q_dev, ndrange_1D(24576, 128), op_base + 4,
            ^{ op_matmul_res_f3(arena, OFF_ATT, weights_vram, off_ao, off_ao_sc, DIM); });

        ENQ_NEXT_F3(q_dev, 8050 + l, ^{ stage_ffn_f3(PASS_F3_ARGS, l); });
    }
}

kernel void stage_ffn_f3(F3_ARGS, int l) {
    if (get_global_id(0) == 0) {
        queue_t q_dev = get_default_queue();
        clk_event_t prev_evt;
        bool has_prev_evt = false;
        ulong off_fn = layout->ffn_norm[l];
        ulong off_fd = layout->ffn_down[l];
        ulong off_fd_sc = layout->ffn_down_sc[l];
        int op_base = 1 + l * 8;

        ENQ_F3(q_dev, ndrange_1D(256, 256), op_base + 5,
            ^{ op_rmsnorm_f3(arena, weights_vram, off_fn); });

        ENQ_F3(q_dev, ndrange_1D(368640, 128), op_base + 6,
            ^{ op_ffn_swiglu_f3(arena, weights_vram, layout, l); });

        ENQ_F3(q_dev, ndrange_1D(24576, 128), op_base + 7,
            ^{ op_matmul_res_f3(arena, OFF_FFN, weights_vram, off_fd, off_fd_sc, HIDDEN_DIM); });

        if (l < 27) {
            int next_l = l + 1;
            ENQ_NEXT_F3(q_dev, 8100 + l, ^{ stage_attn_f3(PASS_F3_ARGS, next_l); });
        } else {
            ENQ_NEXT_F3(q_dev, 8200, ^{ stage_post_layers_f3(PASS_F3_ARGS); });
        }
    }
}

kernel void stage_post_layers_f3(F3_ARGS) {
    if (get_global_id(0) == 0) {
        queue_t q_dev = get_default_queue();

        if (state->token_position + 1 < state->prompt_len) {
            int next_pos = state->token_position + 1;
            state->token_position = next_pos;
            state->current_token = tokens_io[next_pos];
            if (next_pos >= state->max_tokens) {
                state->generation_finished = 1;
                return;
            }
            int rc_prefill = enqueue_kernel(q_dev, CLK_ENQUEUE_FLAGS_NO_WAIT, ndrange_1D(1, 1), 0, NULL, NULL,
                ^{ gpu_autonomous_controller_f3(PASS_F3_ARGS); });
            if (rc_prefill != CLK_SUCCESS) {
                state->dispatches_failed++;
                state->last_error_code = rc_prefill;
                state->failed_stage = 9001;
            }
            return;
        }

        clk_event_t prev_evt;
        bool has_prev_evt = false;
        ulong off_out_norm = layout->off_out_norm;
        ulong off_lm_head  = layout->off_lm_head;

        ENQ_F3(q_dev, ndrange_1D(256, 256), 225,
            ^{ op_rmsnorm_f3(arena, weights_vram, off_out_norm); });

        // 131080 rows / 16 rows_per_wg = 8193 WGs * 128 = 1048704
        ENQ_F3(q_dev, ndrange_1D(1048704, 128), 226,
            ^{ op_lm_head_f16_f3(arena, weights_vram, off_lm_head); });

        ENQ_F3(q_dev, ndrange_1D(256, 256), 227,
            ^{
                int tid = get_local_id(0);
                local float l_max_vals[256];
                local int   l_max_idxs[256];
                global const float* logits = arena + OFF_LOGITS;

                float max_val = -1e30f;
                int max_idx = 0;
                for (int i = tid; i < VOCAB_SIZE; i += 256) {
                    float val = logits[i];
                    if (val > max_val) { max_val = val; max_idx = i; }
                }
                l_max_vals[tid] = max_val;
                l_max_idxs[tid] = max_idx;
                barrier(CLK_LOCAL_MEM_FENCE);

                for (int s = 128; s > 0; s >>= 1) {
                    if (tid < s && l_max_vals[tid + s] > l_max_vals[tid]) {
                        l_max_vals[tid] = l_max_vals[tid + s];
                        l_max_idxs[tid] = l_max_idxs[tid + s];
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
                    if (next_token == state->eos_token || state->token_position >= state->max_tokens) {
                        state->generation_finished = 1;
                    }
                }
            });

        ENQ_NEXT_F3(q_dev, 9002,
            ^{ gpu_autonomous_controller_f3(PASS_F3_ARGS); });
    }
}

kernel void gpu_autonomous_controller_f3(F3_ARGS) {
    if (get_global_id(0) == 0) {
        if (state->generation_finished != 0 || state->token_position >= state->max_tokens) {
            return;
        }
        atomic_inc(&state->total_engine_dispatches);
        queue_t q_dev = get_default_queue();
        clk_event_t prev_evt;
        bool has_prev_evt = false;
        ulong off_embd = layout->off_embd;

        ENQ_F3(q_dev, ndrange_1D(DIM, 64), 0,
            ^{ op_embed_f16_f3(state, arena, weights_vram, off_embd); });

        ENQ_NEXT_F3(q_dev, 8000,
            ^{ stage_attn_f3(PASS_F3_ARGS, 0); });
    }
}
