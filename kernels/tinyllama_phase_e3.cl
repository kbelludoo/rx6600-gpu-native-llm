// ==============================================================================
// GPU-LLM-006 FASE E3: CAMADA TRANSFORMER COMPLETA NA GPU (AMD RDNA2 gfx1032)
// Pipeline de 10 operadores em VRAM com sincronização por fronteira de despacho.
// ==============================================================================

#define DIM 2048
#define HIDDEN_DIM 5632
#define NUM_HEADS 32
#define NUM_KV_HEADS 4
#define HEAD_DIM 64
#define MAX_CONTEXT 512

// Conversão IEEE 754 Float16 para Float32 com expoente com sinal (seguro contra underflow em subnormais)
inline float half_to_float(ushort h) {
    uint sign = ((uint)h & 0x8000u) << 16;
    int exp   = ((int)h & 0x7C00) >> 10;
    uint mant = ((uint)h & 0x03FFu);
    if (exp == 0) {
        if (mant == 0) return as_float(sign);
        while ((mant & 0x0400u) == 0) { 
            mant <<= 1; 
            exp--; 
        }
        exp++;
        mant &= ~0x0400u;
    } else if (exp == 31) {
        return as_float(sign | 0x7F800000u | (mant << 13));
    }
    exp = exp + (127 - 15);
    return as_float(sign | ((uint)exp << 23) | (mant << 13));
}

// Produto escalar Q8_0 por linha desenrolado (32 bytes por bloco)
inline float dot_q8_row(
    __global const uchar* weights_vram,
    ulong row_offset,
    __global const float* x,
    int in_dim
) {
    int blocks_per_row = in_dim / 32;
    __global const uchar* row_ptr = weights_vram + row_offset;
    float row_sum = 0.0f;

    for (int b = 0; b < blocks_per_row; b++) {
        __global const uchar* block_ptr = row_ptr + (ulong)b * 34ul;
        ushort d_raw = (ushort)block_ptr[0] | ((ushort)block_ptr[1] << 8);
        float d = half_to_float(d_raw);
        __global const char* qs = (__global const char*)(block_ptr + 2);
        int x_base = b * 32;

        float dot = 0.0f;
        #pragma unroll
        for (int j = 0; j < 32; j += 4) {
            dot += (float)qs[j]     * x[x_base + j] +
                   (float)qs[j + 1] * x[x_base + j + 1] +
                   (float)qs[j + 2] * x[x_base + j + 2] +
                   (float)qs[j + 3] * x[x_base + j + 3];
        }
        row_sum += d * dot;
    }
    return row_sum;
}

// ------------------------------------------------------------------------------
// 1. RMSNorm (Etapa 1: Attn RMSNorm e Etapa 7: FFN RMSNorm)
// ------------------------------------------------------------------------------
__kernel void k_rmsnorm_e3(
    __global float* out,
    __global const float* in,
    __global const uchar* weights_vram,
    ulong byte_offset,
    int dim
) {
    int gid = get_global_id(0);
    if (gid >= dim) return;

    __global const float* w = (__global const float*)(weights_vram + byte_offset);

    float sum_sq = 0.0f;
    for (int i = 0; i < dim; i++) {
        sum_sq += in[i] * in[i];
    }
    float scale = rsqrt((sum_sq / (float)dim) + 1e-5f);

    out[gid] = in[gid] * scale * w[gid];
}

// ------------------------------------------------------------------------------
// 2. QKV Fused MatMul Multi-Workgroup (Etapa 2)
// Global Work Size = 2560 threads (10 Workgroups de 256 threads)
// ------------------------------------------------------------------------------
__kernel void k_matmul_qkv_fused_e3(
    __global float* q_out,
    __global float* k_out,
    __global float* v_out,
    __global const float* x,
    __global const uchar* weights_vram,
    ulong off_q,
    ulong off_k,
    ulong off_v,
    int in_dim
) {
    int gid = get_global_id(0);
    if (gid >= 2560) return;

    ulong row_bytes = (ulong)(in_dim / 32) * 34ul;

    if (gid < 2048) {
        ulong off = off_q + (ulong)gid * row_bytes;
        q_out[gid] = dot_q8_row(weights_vram, off, x, in_dim);
    } else if (gid < 2304) {
        int k_idx = gid - 2048;
        ulong off = off_k + (ulong)k_idx * row_bytes;
        k_out[k_idx] = dot_q8_row(weights_vram, off, x, in_dim);
    } else {
        int v_idx = gid - 2304;
        ulong off = off_v + (ulong)v_idx * row_bytes;
        v_out[v_idx] = dot_q8_row(weights_vram, off, x, in_dim);
    }
}

// ------------------------------------------------------------------------------
// 3. RoPE e Atualização do KV-Cache (Etapas 3 e 4)
// ------------------------------------------------------------------------------
__kernel void k_rope_e3(
    __global float* q,
    __global float* k,
    __global const float* v,
    __global float* kv_cache,
    int layer_idx,
    int current_pos
) {
    int h = get_global_id(0);
    if (h >= NUM_HEADS) return;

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
        ulong layer_k_base = (ulong)layer_idx * 2ul * (ulong)MAX_CONTEXT * kv_dim;
        ulong layer_v_base = layer_k_base + ((ulong)MAX_CONTEXT * kv_dim);

        ulong k_dest = layer_k_base + ((ulong)current_pos * kv_dim) + (ulong)k_off;
        ulong v_dest = layer_v_base + ((ulong)current_pos * kv_dim) + (ulong)k_off;

        for (int i = 0; i < HEAD_DIM; i++) {
            kv_cache[k_dest + (ulong)i] = k[k_off + i];
            kv_cache[v_dest + (ulong)i] = v[k_off + i];
        }
    }
}

// ------------------------------------------------------------------------------
// 4. Atenção GQA com Softmax em LDS (Etapa 5)
// Global Work Size = 32 * 32 = 1024 threads (32 Workgroups de 32 threads)
// ------------------------------------------------------------------------------
__kernel void k_gqa_attention_parallel_e3(
    __global float* att_out,
    __global const float* q,
    __global const float* kv_cache,
    int layer_idx,
    int current_pos
) {
    int hq = get_group_id(0); // 0 .. 31 (Cabeça Q atribuída a este Workgroup)
    int tid = get_local_id(0); // 0 .. 31 (Thread dentro da Wavefront)

    if (hq >= NUM_HEADS) return;

    int hkv = hq / 8; // 4 cabeças KV
    int q_off = hq * HEAD_DIM;
    int kv_head_off = hkv * HEAD_DIM;

    ulong kv_dim = (ulong)(NUM_KV_HEADS * HEAD_DIM);
    ulong layer_k_base = (ulong)layer_idx * 2ul * (ulong)MAX_CONTEXT * kv_dim;
    ulong layer_v_base = layer_k_base + ((ulong)MAX_CONTEXT * kv_dim);

    __local float s_scores[MAX_CONTEXT];
    __local float s_max;
    __local float s_sum_exp;

    if (tid == 0) {
        s_max = -1e9f;
        s_sum_exp = 0.0f;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // Passo 1: Q * K_cache
    int num_positions = current_pos + 1;
    if (num_positions > MAX_CONTEXT) num_positions = MAX_CONTEXT;

    for (int p = tid; p < num_positions; p += 32) {
        ulong past_k_off = layer_k_base + ((ulong)p * kv_dim) + (ulong)kv_head_off;
        float dot = 0.0f;
        for (int i = 0; i < HEAD_DIM; i++) {
            dot += q[q_off + i] * kv_cache[past_k_off + (ulong)i];
        }
        dot *= 0.125f; // 1 / sqrt(64)
        s_scores[p] = dot;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // Passo 2: Max reduction
    float my_max = -1e9f;
    for (int p = tid; p < num_positions; p += 32) {
        if (s_scores[p] > my_max) my_max = s_scores[p];
    }
    __local float l_max[32];
    l_max[tid] = my_max;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int s = 16; s > 0; s >>= 1) {
        if (tid < s && l_max[tid + s] > l_max[tid]) l_max[tid] = l_max[tid + s];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (tid == 0) s_max = l_max[0];
    barrier(CLK_LOCAL_MEM_FENCE);

    // Passo 3: Softmax Exp + Sum
    float my_sum = 0.0f;
    for (int p = tid; p < num_positions; p += 32) {
        float ex = native_exp(s_scores[p] - s_max);
        s_scores[p] = ex;
        my_sum += ex;
    }
    __local float l_sum[32];
    l_sum[tid] = my_sum;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int s = 16; s > 0; s >>= 1) {
        if (tid < s) l_sum[tid] += l_sum[tid + s];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (tid == 0) s_sum_exp = l_sum[0];
    barrier(CLK_LOCAL_MEM_FENCE);

    float inv_sum = 1.0f / (s_sum_exp + 1e-10f);
    for (int p = tid; p < num_positions; p += 32) {
        s_scores[p] *= inv_sum;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // Passo 4: Atenção ponderada contra V
    for (int d = tid; d < HEAD_DIM; d += 32) {
        float v_acc = 0.0f;
        for (int p = 0; p < num_positions; p++) {
            ulong past_v_off = layer_v_base + ((ulong)p * kv_dim) + (ulong)kv_head_off;
            v_acc += s_scores[p] * kv_cache[past_v_off + (ulong)d];
        }
        att_out[q_off + d] = v_acc;
    }
}

// ------------------------------------------------------------------------------
// 5. MatMul Q8 Genérico Multi-Workgroup (Output Proj e FFN Down)
// ------------------------------------------------------------------------------
__kernel void k_matmul_q8_e3(
    __global float* y,
    __global const float* x,
    __global const uchar* weights_vram,
    ulong byte_offset,
    int out_dim,
    int in_dim
) {
    int gid = get_global_id(0);
    if (gid >= out_dim) return;

    ulong row_bytes = (ulong)(in_dim / 32) * 34ul;
    ulong off = byte_offset + (ulong)gid * row_bytes;
    y[gid] = dot_q8_row(weights_vram, off, x, in_dim);
}

// ------------------------------------------------------------------------------
// 6. Conexão Residual In-Place (Etapas 7 e 11)
// ------------------------------------------------------------------------------
__kernel void k_residual_add_e3(
    __global float* a,
    __global const float* b,
    int dim
) {
    int gid = get_global_id(0);
    if (gid < dim) a[gid] += b[gid];
}

// ------------------------------------------------------------------------------
// 7. Gate-Up-SwiGLU Fused Multi-Workgroup com Reúso de Registradores (Etapa 9)
// Global Work Size = 5632 threads (22 Workgroups de 256 threads)
// ------------------------------------------------------------------------------
__kernel void k_fused_gate_up_swiglu_e3(
    __global float* ffn_act,
    __global const float* x,
    __global const uchar* weights_vram,
    ulong off_gate,
    ulong off_up,
    int in_dim,
    int hidden_dim
) {
    int row = get_global_id(0);
    if (row >= hidden_dim) return;

    ulong row_bytes = (ulong)(in_dim / 32) * 34ul;

    // Passo 1: Gate
    ulong off_g = off_gate + (ulong)row * row_bytes;
    float g_val = dot_q8_row(weights_vram, off_g, x, in_dim);
    float sw = g_val / (1.0f + native_exp(-g_val));

    // Passo 2: Up com registradores reciclados
    ulong off_u = off_up + (ulong)row * row_bytes;
    float u_val = dot_q8_row(weights_vram, off_u, x, in_dim);

    // Passo 3: Produto final
    ffn_act[row] = sw * u_val;
}
