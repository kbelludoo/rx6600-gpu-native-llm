// OpenCL C 2.0 Kernels: GPU-LLM-011 Fase F2 — Motor Autonomo Ultra-Compacto e Otimizado
// Arquitetura 5-Argumentos (Arena + ModelLayout) + 1 Estagio/Camada + RMSNorm Fundido + Q8_0 Coalescido
// Prefill + Geracao Autoregressiva + Parada em EOS em 1 UNICO disparo da CPU!
// Alvo: AMD Radeon RX 6600 (RDNA2 gfx1032, OpenCL C 2.0)

#define DIM 2048
#define HIDDEN_DIM 5632
#define NUM_HEADS 32
#define NUM_KV_HEADS 4
#define HEAD_DIM 64
#define MAX_CONTEXT 512
#define VOCAB_SIZE 32000

// Offsets em floats dentro da Arena unificada em VRAM
#define OFF_X      0
#define OFF_NORM   2048
#define OFF_Q      4096
#define OFF_K      6144
#define OFF_V      6400
#define OFF_ATT    6656
#define OFF_FFN    8704
#define OFF_LOGITS 14336
#define OFF_KV     46336

inline float half_to_float(ushort h) {
    uint sign = ((uint)h & 0x8000u) << 16;
    int exp   = ((int)h & 0x7C00) >> 10;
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
    return as_float(sign | ((uint)exp << 23) | (mant << 13));
}

typedef struct {
    ulong off_embd;
    ulong off_out_norm;
    ulong off_lm_head;
    ulong attn_norm[22];
    ulong attn_q[22];
    ulong attn_k[22];
    ulong attn_v[22];
    ulong attn_out[22];
    ulong ffn_norm[22];
    ulong ffn_gate[22];
    ulong ffn_up[22];
    ulong ffn_down[22];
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
    int dispatches_attempted;
    int dispatches_enqueued;
    int dispatches_failed;
    int last_error_code;
    int failed_stage;
} AutonomousGpuStateF2;

// ==============================================================================
// OPERADORES OTIMIZADOS RDNA2
// ==============================================================================

kernel void op_embed_f2(
    global const AutonomousGpuStateF2* state,
    global float* arena,
    global const uchar* weights_vram,
    ulong off_embd
) {
    int gid = get_global_id(0);
    if (gid < DIM) {
        int tok = state->current_token;
        int block_idx = gid >> 5;
        int sub_idx   = gid & 31;
        ulong row_bytes = (ulong)(DIM >> 5) * 34ul;
        ulong block_offset = off_embd + ((ulong)tok * row_bytes) + ((ulong)block_idx * 34ul);
        global const uchar* bptr = weights_vram + block_offset;
        float d = half_to_float((ushort)bptr[0] | ((ushort)bptr[1] << 8));
        global const char* qs = (global const char*)(bptr + 2);
        arena[OFF_X + gid] = (float)qs[sub_idx] * d;
    }
}

// RMSNorm + QKV Fused Coalescido (l_nx[2048] em LDS = 8 KB; elimina kernel de RMSNorm separado)
kernel __attribute__((reqd_work_group_size(128, 1, 1)))
void op_qkv_norm_f2(
    global float* arena,
    global const uchar* weights_vram,
    global const ModelLayoutStruct* layout,
    int l
) {
    local float l_nx[2048];
    local float l_red[256];
    int tid = get_local_id(0);

    global const float* x  = arena + OFF_X;
    global const float* nw = (global const float*)(weights_vram + layout->attn_norm[l]);
    float sq = 0.0f;
    for (int i = tid; i < DIM; i += 128) {
        float v = x[i];
        l_nx[i] = v;
        sq += v * v;
    }
    l_red[tid] = sq;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int s = 64; s > 0; s >>= 1) {
        if (tid < s) l_red[tid] += l_red[tid + s];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float sc = rsqrt((l_red[0] / (float)DIM) + 1e-5f);
    for (int i = tid; i < DIM; i += 128) l_nx[i] = (l_nx[i] * sc) * nw[i];
    barrier(CLK_LOCAL_MEM_FENCE);

    int row_pair = tid >> 4;
    int sub_lane = tid & 15;
    int row0 = (get_group_id(0) * 8 + row_pair) * 2;

    float sum0 = 0.0f, sum1 = 0.0f;
    if (row0 < 2560) {
        int blocks = DIM >> 5;
        ulong row_bytes = (ulong)blocks * 34ul;
        global const uchar* rp0;
        global float* out_ptr;
        int local_row0;
        if (row0 < 2048) {
            local_row0 = row0;
            rp0 = weights_vram + layout->attn_q[l] + (ulong)local_row0 * row_bytes;
            out_ptr = arena + OFF_Q;
        } else if (row0 < 2304) {
            local_row0 = row0 - 2048;
            rp0 = weights_vram + layout->attn_k[l] + (ulong)local_row0 * row_bytes;
            out_ptr = arena + OFF_K;
        } else {
            local_row0 = row0 - 2304;
            rp0 = weights_vram + layout->attn_v[l] + (ulong)local_row0 * row_bytes;
            out_ptr = arena + OFF_V;
        }
        global const uchar* rp1 = rp0 + row_bytes;

        int blk_grp = sub_lane >> 1;
        int sub = sub_lane & 1;
        for (int b = blk_grp; b < blocks; b += 8) {
            int xb = (b << 5) + (sub << 4);
            global const uchar* bp0 = rp0 + (ulong)b * 34ul;
            float d0 = half_to_float((ushort)bp0[0] | ((ushort)bp0[1] << 8));
            char16 q0 = vload16(0, (global const char*)(bp0 + 2 + sub * 16));
            sum0 += d0 * ((float)q0.s0*l_nx[xb+0]  + (float)q0.s1*l_nx[xb+1]  + (float)q0.s2*l_nx[xb+2]  + (float)q0.s3*l_nx[xb+3]
                        + (float)q0.s4*l_nx[xb+4]  + (float)q0.s5*l_nx[xb+5]  + (float)q0.s6*l_nx[xb+6]  + (float)q0.s7*l_nx[xb+7]
                        + (float)q0.s8*l_nx[xb+8]  + (float)q0.s9*l_nx[xb+9]  + (float)q0.sa*l_nx[xb+10] + (float)q0.sb*l_nx[xb+11]
                        + (float)q0.sc*l_nx[xb+12] + (float)q0.sd*l_nx[xb+13] + (float)q0.se*l_nx[xb+14] + (float)q0.sf*l_nx[xb+15]);

            global const uchar* bp1 = rp1 + (ulong)b * 34ul;
            float d1 = half_to_float((ushort)bp1[0] | ((ushort)bp1[1] << 8));
            char16 q1 = vload16(0, (global const char*)(bp1 + 2 + sub * 16));
            sum1 += d1 * ((float)q1.s0*l_nx[xb+0]  + (float)q1.s1*l_nx[xb+1]  + (float)q1.s2*l_nx[xb+2]  + (float)q1.s3*l_nx[xb+3]
                        + (float)q1.s4*l_nx[xb+4]  + (float)q1.s5*l_nx[xb+5]  + (float)q1.s6*l_nx[xb+6]  + (float)q1.s7*l_nx[xb+7]
                        + (float)q1.s8*l_nx[xb+8]  + (float)q1.s9*l_nx[xb+9]  + (float)q1.sa*l_nx[xb+10] + (float)q1.sb*l_nx[xb+11]
                        + (float)q1.sc*l_nx[xb+12] + (float)q1.sd*l_nx[xb+13] + (float)q1.se*l_nx[xb+14] + (float)q1.sf*l_nx[xb+15]);
        }

        l_red[tid] = sum0; l_red[128 + tid] = sum1;
        barrier(CLK_LOCAL_MEM_FENCE);
        if (sub_lane < 8) { l_red[tid] += l_red[tid + 8]; l_red[128 + tid] += l_red[128 + tid + 8]; }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (sub_lane < 4) { l_red[tid] += l_red[tid + 4]; l_red[128 + tid] += l_red[128 + tid + 4]; }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (sub_lane < 2) { l_red[tid] += l_red[tid + 2]; l_red[128 + tid] += l_red[128 + tid + 2]; }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (sub_lane == 0) {
            out_ptr[local_row0]     = l_red[tid] + l_red[tid + 1];
            out_ptr[local_row0 + 1] = l_red[128 + tid] + l_red[128 + tid + 1];
        }
    } else {
        l_red[tid] = 0.0f; l_red[128 + tid] = 0.0f;
        barrier(CLK_LOCAL_MEM_FENCE); barrier(CLK_LOCAL_MEM_FENCE); barrier(CLK_LOCAL_MEM_FENCE); barrier(CLK_LOCAL_MEM_FENCE);
    }
}

kernel void op_rope_f2(
    global const AutonomousGpuStateF2* state,
    global float* arena,
    int l
) {
    int h = get_global_id(0);
    int current_pos = state->token_position;
    global float* q = arena + OFF_Q;
    global float* k = arena + OFF_K;
    global const float* v = arena + OFF_V;
    global float* kv_cache = arena + OFF_KV;

    if (h < NUM_HEADS) {
        int q_off = h * HEAD_DIM;
        for (int i = 0; i < HEAD_DIM; i += 2) {
            float freq = native_powr(10000.0f, -(float)i / (float)HEAD_DIM);
            float theta = (float)current_pos * freq;
            float cos_theta = cos(theta);
            float sin_theta = sin(theta);
            float v0 = q[q_off + i];
            float v1 = q[q_off + i + 1];
            q[q_off + i]     = v0 * cos_theta - v1 * sin_theta;
            q[q_off + i + 1] = v0 * sin_theta + v1 * cos_theta;
        }
        if (h < NUM_KV_HEADS) {
            int k_off = h * HEAD_DIM;
            for (int i = 0; i < HEAD_DIM; i += 2) {
                float freq = native_powr(10000.0f, -(float)i / (float)HEAD_DIM);
                float theta = (float)current_pos * freq;
                float cos_theta = cos(theta);
                float sin_theta = sin(theta);
                float k0 = k[k_off + i];
                float k1 = k[k_off + i + 1];
                k[k_off + i]     = k0 * cos_theta - k1 * sin_theta;
                k[k_off + i + 1] = k0 * sin_theta + k1 * cos_theta;
            }
            ulong kv_dim = (ulong)(NUM_KV_HEADS * HEAD_DIM);
            ulong layer_k_base = (ulong)l * 2ul * (ulong)MAX_CONTEXT * kv_dim;
            ulong layer_v_base = layer_k_base + ((ulong)MAX_CONTEXT * kv_dim);
            ulong k_dest = layer_k_base + ((ulong)current_pos * kv_dim) + (ulong)k_off;
            ulong v_dest = layer_v_base + ((ulong)current_pos * kv_dim) + (ulong)k_off;
            for (int i = 0; i < HEAD_DIM; i++) {
                kv_cache[k_dest + (ulong)i] = k[k_off + i];
                kv_cache[v_dest + (ulong)i] = v[k_off + i];
            }
        }
    }
}

kernel __attribute__((reqd_work_group_size(32, 1, 1)))
void op_attn_f2(
    global const AutonomousGpuStateF2* state,
    global float* arena,
    int l
) {
    int hq = get_group_id(0);
    int tid = get_local_id(0);
    int current_pos = state->token_position;
    global const float* q = arena + OFF_Q;
    global const float* kv_cache = arena + OFF_KV;
    global float* att_out = arena + OFF_ATT;

    local float s_scores[MAX_CONTEXT];
    local float s_max, s_sum_exp, l_max[32], l_sum[32];

    if (hq < NUM_HEADS) {
        int hkv = hq / 8;
        int q_off = hq * HEAD_DIM;
        int kv_head_off = hkv * HEAD_DIM;
        ulong kv_dim = (ulong)(NUM_KV_HEADS * HEAD_DIM);
        ulong layer_k_base = (ulong)l * 2ul * (ulong)MAX_CONTEXT * kv_dim;
        ulong layer_v_base = layer_k_base + ((ulong)MAX_CONTEXT * kv_dim);

        if (tid == 0) { s_max = -1e9f; s_sum_exp = 0.0f; }
        barrier(CLK_LOCAL_MEM_FENCE);

        int num_positions = current_pos + 1;
        if (num_positions > MAX_CONTEXT) num_positions = MAX_CONTEXT;

        for (int p = tid; p < num_positions; p += 32) {
            ulong past_k_off = layer_k_base + ((ulong)p * kv_dim) + (ulong)kv_head_off;
            float dot = 0.0f;
            for (int i = 0; i < HEAD_DIM; i++) dot += q[q_off + i] * kv_cache[past_k_off + (ulong)i];
            s_scores[p] = dot * 0.125f;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        float my_max = -1e9f;
        for (int p = tid; p < num_positions; p += 32) if (s_scores[p] > my_max) my_max = s_scores[p];
        l_max[tid] = my_max; barrier(CLK_LOCAL_MEM_FENCE);
        for (int s = 16; s > 0; s >>= 1) { if (tid < s && l_max[tid + s] > l_max[tid]) l_max[tid] = l_max[tid + s]; barrier(CLK_LOCAL_MEM_FENCE); }
        if (tid == 0) s_max = l_max[0]; barrier(CLK_LOCAL_MEM_FENCE);

        float my_sum = 0.0f;
        for (int p = tid; p < num_positions; p += 32) { float ex = native_exp(s_scores[p] - s_max); s_scores[p] = ex; my_sum += ex; }
        l_sum[tid] = my_sum; barrier(CLK_LOCAL_MEM_FENCE);
        for (int s = 16; s > 0; s >>= 1) { if (tid < s) l_sum[tid] += l_sum[tid + s]; barrier(CLK_LOCAL_MEM_FENCE); }
        if (tid == 0) s_sum_exp = l_sum[0]; barrier(CLK_LOCAL_MEM_FENCE);

        float inv_sum = 1.0f / (s_sum_exp + 1e-10f);
        for (int p = tid; p < num_positions; p += 32) s_scores[p] *= inv_sum;
        barrier(CLK_LOCAL_MEM_FENCE);

        for (int d = tid; d < HEAD_DIM; d += 32) {
            float v_acc = 0.0f;
            for (int p = 0; p < num_positions; p++) {
                ulong past_v_off = layer_v_base + ((ulong)p * kv_dim) + (ulong)kv_head_off;
                v_acc += s_scores[p] * kv_cache[past_v_off + (ulong)d];
            }
            att_out[q_off + d] = v_acc;
        }
    }
}

kernel __attribute__((reqd_work_group_size(128, 1, 1)))
void op_matmul_res_f2(
    global float* arena,
    int in_off,
    global const uchar* weights_vram,
    ulong weight_off,
    int in_dim
) {
    local float l_red[256];
    int tid = get_local_id(0);
    int row_pair = tid >> 4;
    int sub_lane = tid & 15;
    int row0 = (get_group_id(0) * 8 + row_pair) * 2;
    int row1 = row0 + 1;

    global float* x = arena + OFF_X;
    global const float* in_buf = arena + in_off;

    float sum0 = 0.0f, sum1 = 0.0f;
    int blocks = in_dim >> 5;
    ulong row_bytes = (ulong)blocks * 34ul;
    int blk_grp = sub_lane >> 1;
    int sub = sub_lane & 1;

    if (row1 < DIM) {
        global const uchar* rp0 = weights_vram + weight_off + (ulong)row0 * row_bytes;
        global const uchar* rp1 = rp0 + row_bytes;
        for (int b = blk_grp; b < blocks; b += 8) {
            int xb = (b << 5) + (sub << 4);
            float4 x0 = vload4(0, in_buf + xb);
            float4 x1 = vload4(0, in_buf + xb + 4);
            float4 x2 = vload4(0, in_buf + xb + 8);
            float4 x3 = vload4(0, in_buf + xb + 12);

            global const uchar* bp0 = rp0 + (ulong)b * 34ul;
            float d0 = half_to_float((ushort)bp0[0] | ((ushort)bp0[1] << 8));
            char16 q0 = vload16(0, (global const char*)(bp0 + 2 + sub * 16));
            sum0 += d0 * ((float)q0.s0*x0.s0 + (float)q0.s1*x0.s1 + (float)q0.s2*x0.s2 + (float)q0.s3*x0.s3
                        + (float)q0.s4*x1.s0 + (float)q0.s5*x1.s1 + (float)q0.s6*x1.s2 + (float)q0.s7*x1.s3
                        + (float)q0.s8*x2.s0 + (float)q0.s9*x2.s1 + (float)q0.sa*x2.s2 + (float)q0.sb*x2.s3
                        + (float)q0.sc*x3.s0 + (float)q0.sd*x3.s1 + (float)q0.se*x3.s2 + (float)q0.sf*x3.s3);

            global const uchar* bp1 = rp1 + (ulong)b * 34ul;
            float d1 = half_to_float((ushort)bp1[0] | ((ushort)bp1[1] << 8));
            char16 q1 = vload16(0, (global const char*)(bp1 + 2 + sub * 16));
            sum1 += d1 * ((float)q1.s0*x0.s0 + (float)q1.s1*x0.s1 + (float)q1.s2*x0.s2 + (float)q1.s3*x0.s3
                        + (float)q1.s4*x1.s0 + (float)q1.s5*x1.s1 + (float)q1.s6*x1.s2 + (float)q1.s7*x1.s3
                        + (float)q1.s8*x2.s0 + (float)q1.s9*x2.s1 + (float)q1.sa*x2.s2 + (float)q1.sb*x2.s3
                        + (float)q1.sc*x3.s0 + (float)q1.sd*x3.s1 + (float)q1.se*x3.s2 + (float)q1.sf*x3.s3);
        }
    }
    l_red[tid] = sum0; l_red[128 + tid] = sum1;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sub_lane < 8) { l_red[tid] += l_red[tid + 8]; l_red[128 + tid] += l_red[128 + tid + 8]; }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sub_lane < 4) { l_red[tid] += l_red[tid + 4]; l_red[128 + tid] += l_red[128 + tid + 4]; }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sub_lane < 2) { l_red[tid] += l_red[tid + 2]; l_red[128 + tid] += l_red[128 + tid + 2]; }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sub_lane == 0 && row1 < DIM) {
        x[row0] += l_red[tid] + l_red[tid + 1];
        x[row1] += l_red[128 + tid] + l_red[128 + tid + 1];
    }
}

// RMSNorm + FFN Gate + Up + SwiGLU Fundido
kernel __attribute__((reqd_work_group_size(128, 1, 1)))
void op_ffn_swiglu_norm_f2(
    global float* arena,
    global const uchar* weights_vram,
    global const ModelLayoutStruct* layout,
    int l
) {
    local float l_nx[2048];
    local float l_red[256];
    int tid = get_local_id(0);

    global const float* x  = arena + OFF_X;
    global float* ffn_act  = arena + OFF_FFN;
    global const float* nw = (global const float*)(weights_vram + layout->ffn_norm[l]);
    float sq = 0.0f;
    for (int i = tid; i < DIM; i += 128) {
        float v = x[i];
        l_nx[i] = v;
        sq += v * v;
    }
    l_red[tid] = sq;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int s = 64; s > 0; s >>= 1) {
        if (tid < s) l_red[tid] += l_red[tid + s];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float sc = rsqrt((l_red[0] / (float)DIM) + 1e-5f);
    for (int i = tid; i < DIM; i += 128) l_nx[i] = (l_nx[i] * sc) * nw[i];
    barrier(CLK_LOCAL_MEM_FENCE);

    int row_in_wg = tid >> 4;
    int sub_lane  = tid & 15;
    int row = get_group_id(0) * 8 + row_in_wg;

    float sum_g = 0.0f, sum_u = 0.0f;
    if (row < HIDDEN_DIM) {
        int blocks = DIM >> 5;
        ulong row_bytes = (ulong)blocks * 34ul;
        global const uchar* rpg = weights_vram + layout->ffn_gate[l] + (ulong)row * row_bytes;
        global const uchar* rpu = weights_vram + layout->ffn_up[l]   + (ulong)row * row_bytes;
        int blk_grp = sub_lane >> 1;
        int sub = sub_lane & 1;
        for (int b = blk_grp; b < blocks; b += 8) {
            int xb = (b << 5) + (sub << 4);
            global const uchar* bpg = rpg + (ulong)b * 34ul;
            float dg = half_to_float((ushort)bpg[0] | ((ushort)bpg[1] << 8));
            char16 qg = vload16(0, (global const char*)(bpg + 2 + sub * 16));
            sum_g += dg * ((float)qg.s0*l_nx[xb+0]  + (float)qg.s1*l_nx[xb+1]  + (float)qg.s2*l_nx[xb+2]  + (float)qg.s3*l_nx[xb+3]
                         + (float)qg.s4*l_nx[xb+4]  + (float)qg.s5*l_nx[xb+5]  + (float)qg.s6*l_nx[xb+6]  + (float)qg.s7*l_nx[xb+7]
                         + (float)qg.s8*l_nx[xb+8]  + (float)qg.s9*l_nx[xb+9]  + (float)qg.sa*l_nx[xb+10] + (float)qg.sb*l_nx[xb+11]
                         + (float)qg.sc*l_nx[xb+12] + (float)qg.sd*l_nx[xb+13] + (float)qg.se*l_nx[xb+14] + (float)qg.sf*l_nx[xb+15]);

            global const uchar* bpu = rpu + (ulong)b * 34ul;
            float du = half_to_float((ushort)bpu[0] | ((ushort)bpu[1] << 8));
            char16 qu = vload16(0, (global const char*)(bpu + 2 + sub * 16));
            sum_u += du * ((float)qu.s0*l_nx[xb+0]  + (float)qu.s1*l_nx[xb+1]  + (float)qu.s2*l_nx[xb+2]  + (float)qu.s3*l_nx[xb+3]
                         + (float)qu.s4*l_nx[xb+4]  + (float)qu.s5*l_nx[xb+5]  + (float)qu.s6*l_nx[xb+6]  + (float)qu.s7*l_nx[xb+7]
                         + (float)qu.s8*l_nx[xb+8]  + (float)qu.s9*l_nx[xb+9]  + (float)qu.sa*l_nx[xb+10] + (float)qu.sb*l_nx[xb+11]
                         + (float)qu.sc*l_nx[xb+12] + (float)qu.sd*l_nx[xb+13] + (float)qu.se*l_nx[xb+14] + (float)qu.sf*l_nx[xb+15]);
        }
    }
    l_red[tid] = sum_g; l_red[128 + tid] = sum_u;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sub_lane < 8) { l_red[tid] += l_red[tid + 8]; l_red[128 + tid] += l_red[128 + tid + 8]; }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sub_lane < 4) { l_red[tid] += l_red[tid + 4]; l_red[128 + tid] += l_red[128 + tid + 4]; }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sub_lane < 2) { l_red[tid] += l_red[tid + 2]; l_red[128 + tid] += l_red[128 + tid + 2]; }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sub_lane == 0 && row < HIDDEN_DIM) {
        float g_val = l_red[tid] + l_red[tid + 1];
        float u_val = l_red[128 + tid] + l_red[128 + tid + 1];
        float silu_g = g_val / (1.0f + native_exp(-g_val));
        ffn_act[row] = silu_g * u_val;
    }
}

kernel __attribute__((reqd_work_group_size(256, 1, 1)))
void op_rmsnorm_out_f2(
    global float* arena,
    global const uchar* weights_vram,
    ulong weight_off
) {
    local float l_sum[256];
    int tid = get_local_id(0);
    global const float* x = arena + OFF_X;
    global float* norm_x  = arena + OFF_NORM;
    float my_sq = 0.0f;
    for (int i = tid; i < DIM; i += 256) {
        float val = x[i];
        my_sq += val * val;
    }
    l_sum[tid] = my_sq;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) l_sum[tid] += l_sum[tid + s];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float scale = rsqrt((l_sum[0] / (float)DIM) + 1e-5f);
    global const float* w = (global const float*)(weights_vram + weight_off);
    for (int i = tid; i < DIM; i += 256) {
        norm_x[i] = x[i] * scale * w[i];
    }
}

kernel __attribute__((reqd_work_group_size(128, 1, 1)))
void op_lm_head_f2(
    global float* arena,
    global const uchar* weights_vram,
    ulong off_lm_head
) {
    local float l_red[256];
    int tid = get_local_id(0);
    int row_pair = tid >> 4;
    int sub_lane = tid & 15;
    int row0 = (get_group_id(0) * 8 + row_pair) * 2;
    int row1 = row0 + 1;

    global const float* norm_x = arena + OFF_NORM;
    global float* logits       = arena + OFF_LOGITS;

    float sum0 = 0.0f, sum1 = 0.0f;
    if (row1 < VOCAB_SIZE) {
        int blocks = DIM >> 5;
        ulong row_bytes = (ulong)blocks * 34ul;
        global const uchar* rp0 = weights_vram + off_lm_head + (ulong)row0 * row_bytes;
        global const uchar* rp1 = rp0 + row_bytes;
        int blk_grp = sub_lane >> 1;
        int sub = sub_lane & 1;
        for (int b = blk_grp; b < blocks; b += 8) {
            int xb = (b << 5) + (sub << 4);
            float4 x0 = vload4(0, norm_x + xb);
            float4 x1 = vload4(0, norm_x + xb + 4);
            float4 x2 = vload4(0, norm_x + xb + 8);
            float4 x3 = vload4(0, norm_x + xb + 12);

            global const uchar* bp0 = rp0 + (ulong)b * 34ul;
            float d0 = half_to_float((ushort)bp0[0] | ((ushort)bp0[1] << 8));
            char16 q0 = vload16(0, (global const char*)(bp0 + 2 + sub * 16));
            sum0 += d0 * ((float)q0.s0*x0.s0 + (float)q0.s1*x0.s1 + (float)q0.s2*x0.s2 + (float)q0.s3*x0.s3
                        + (float)q0.s4*x1.s0 + (float)q0.s5*x1.s1 + (float)q0.s6*x1.s2 + (float)q0.s7*x1.s3
                        + (float)q0.s8*x2.s0 + (float)q0.s9*x2.s1 + (float)q0.sa*x2.s2 + (float)q0.sb*x2.s3
                        + (float)q0.sc*x3.s0 + (float)q0.sd*x3.s1 + (float)q0.se*x3.s2 + (float)q0.sf*x3.s3);

            global const uchar* bp1 = rp1 + (ulong)b * 34ul;
            float d1 = half_to_float((ushort)bp1[0] | ((ushort)bp1[1] << 8));
            char16 q1 = vload16(0, (global const char*)(bp1 + 2 + sub * 16));
            sum1 += d1 * ((float)q1.s0*x0.s0 + (float)q1.s1*x0.s1 + (float)q1.s2*x0.s2 + (float)q1.s3*x0.s3
                        + (float)q1.s4*x1.s0 + (float)q1.s5*x1.s1 + (float)q1.s6*x1.s2 + (float)q1.s7*x1.s3
                        + (float)q1.s8*x2.s0 + (float)q1.s9*x2.s1 + (float)q1.sa*x2.s2 + (float)q1.sb*x2.s3
                        + (float)q1.sc*x3.s0 + (float)q1.sd*x3.s1 + (float)q1.se*x3.s2 + (float)q1.sf*x3.s3);
        }
    }
    l_red[tid] = sum0; l_red[128 + tid] = sum1;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sub_lane < 8) { l_red[tid] += l_red[tid + 8]; l_red[128 + tid] += l_red[128 + tid + 8]; }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sub_lane < 4) { l_red[tid] += l_red[tid + 4]; l_red[128 + tid] += l_red[128 + tid + 4]; }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sub_lane < 2) { l_red[tid] += l_red[tid + 2]; l_red[128 + tid] += l_red[128 + tid + 2]; }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sub_lane == 0 && row1 < VOCAB_SIZE) {
        logits[row0] = l_red[tid] + l_red[tid + 1];
        logits[row1] = l_red[128 + tid] + l_red[128 + tid + 1];
    }
}

// ==============================================================================
// ORQUESTRADOR 5-ARGS / 1-ESTAGIO-POR-CAMADA (<=8 sitios enqueue_kernel!)
// ==============================================================================

#define F2_ARGS \
    global AutonomousGpuStateF2* state, \
    global float* arena, \
    global const uchar* weights_vram, \
    global const ModelLayoutStruct* layout, \
    global int* tokens_io

#define PASS_F2_ARGS state, arena, weights_vram, layout, tokens_io

kernel void gpu_autonomous_controller_f2(F2_ARGS);
kernel void stage_layer_f2(F2_ARGS, int l);
kernel void stage_post_layers_f2(F2_ARGS);

#define ENQ_F2(q_dev, ndr_obj, stage_code, block_expr) \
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

#define ENQ_NEXT_F2(q_dev, stage_code, block_expr) \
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

// 1 estagio unico por camada: 6 ops + 2 next branches = 8 sitios (<=11 limite com 5 args!)
kernel void stage_layer_f2(F2_ARGS, int l) {
    if (get_global_id(0) == 0) {
        queue_t q_dev = get_default_queue();
        clk_event_t prev_evt;
        bool has_prev_evt = false;
        ulong off_attn_out = layout->attn_out[l];
        ulong off_ffn_down = layout->ffn_down[l];
        int op_base = 1 + l * 6;

        ENQ_F2(q_dev, ndrange_1D(20480, 128), op_base,
            ^{ op_qkv_norm_f2(arena, weights_vram, layout, l); });

        ENQ_F2(q_dev, ndrange_1D(32, 32), op_base + 1,
            ^{ op_rope_f2(state, arena, l); });

        ENQ_F2(q_dev, ndrange_1D(1024, 32), op_base + 2,
            ^{ op_attn_f2(state, arena, l); });

        ENQ_F2(q_dev, ndrange_1D(16384, 128), op_base + 3,
            ^{ op_matmul_res_f2(arena, OFF_ATT, weights_vram, off_attn_out, DIM); });

        ENQ_F2(q_dev, ndrange_1D(90112, 128), op_base + 4,
            ^{ op_ffn_swiglu_norm_f2(arena, weights_vram, layout, l); });

        ENQ_F2(q_dev, ndrange_1D(16384, 128), op_base + 5,
            ^{ op_matmul_res_f2(arena, OFF_FFN, weights_vram, off_ffn_down, HIDDEN_DIM); });

        if (l < 21) {
            int next_l = l + 1;
            ENQ_NEXT_F2(q_dev, 8100 + l, ^{ stage_layer_f2(PASS_F2_ARGS, next_l); });
        } else {
            ENQ_NEXT_F2(q_dev, 8200, ^{ stage_post_layers_f2(PASS_F2_ARGS); });
        }
    }
}

kernel void stage_post_layers_f2(F2_ARGS) {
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
                ^{ gpu_autonomous_controller_f2(PASS_F2_ARGS); });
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

        ENQ_F2(q_dev, ndrange_1D(256, 256), 133,
            ^{ op_rmsnorm_out_f2(arena, weights_vram, off_out_norm); });

        ENQ_F2(q_dev, ndrange_1D(256000, 128), 134,
            ^{ op_lm_head_f2(arena, weights_vram, off_lm_head); });

        ENQ_F2(q_dev, ndrange_1D(256, 256), 135,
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

        ENQ_NEXT_F2(q_dev, 9002,
            ^{ gpu_autonomous_controller_f2(PASS_F2_ARGS); });
    }
}

kernel void gpu_autonomous_controller_f2(F2_ARGS) {
    if (get_global_id(0) == 0) {
        if (state->generation_finished != 0 || state->token_position >= state->max_tokens) {
            return;
        }
        atomic_inc(&state->total_engine_dispatches);
        queue_t q_dev = get_default_queue();
        clk_event_t prev_evt;
        bool has_prev_evt = false;
        ulong off_embd = layout->off_embd;

        ENQ_F2(q_dev, ndrange_1D(DIM, 64), 0,
            ^{ op_embed_f2(state, arena, weights_vram, off_embd); });

        ENQ_NEXT_F2(q_dev, 8000,
            ^{ stage_layer_f2(PASS_F2_ARGS, 0); });
    }
}
