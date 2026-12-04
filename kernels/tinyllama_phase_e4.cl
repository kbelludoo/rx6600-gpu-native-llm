// ==============================================================================
// GPU-LLM-007 FASE E4: 22 CAMADAS TRANSFORMER E GERAÇÃO AUTORREGRESSIVA NA GPU
// AMD Radeon RX 6600 (RDNA2 gfx1032, OpenCL 2.0)
// ==============================================================================

#define DIM 2048
#define HIDDEN_DIM 5632
#define NUM_HEADS 32
#define NUM_KV_HEADS 4
#define HEAD_DIM 64
#define MAX_CONTEXT 512
#define VOCAB_SIZE 32000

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
// 0. Embedding Lookup direto a partir de ponteiro em VRAM (Elimina leitura pela CPU)
// ------------------------------------------------------------------------------
__kernel void k_embed_token_vram_e4(
    __global float* x,
    __global const uchar* weights_vram,
    ulong embed_offset,
    __global const int* token_id_ptr
) {
    int gid = get_global_id(0);
    if (gid >= DIM) return;

    int token_id = *token_id_ptr;
    int block_idx = gid / 32;
    int sub_idx   = gid % 32;

    ulong row_bytes = (ulong)(DIM / 32) * 34ul;
    ulong block_offset = embed_offset + ((ulong)token_id * row_bytes) + ((ulong)block_idx * 34ul);
    __global const uchar* bptr = weights_vram + block_offset;
    ushort d_raw = (ushort)bptr[0] | ((ushort)bptr[1] << 8);
    float d = half_to_float(d_raw);
    __global const char* qs = (__global const char*)(bptr + 2);

    x[gid] = d * (float)qs[sub_idx];
}

// Embedding com token_id escalar (para prefill inicial de prompt pela CPU)
__kernel void k_embed_token_scalar_e4(
    __global float* x,
    __global const uchar* weights_vram,
    ulong embed_offset,
    int token_id
) {
    int gid = get_global_id(0);
    if (gid >= DIM) return;

    int block_idx = gid / 32;
    int sub_idx   = gid % 32;

    ulong row_bytes = (ulong)(DIM / 32) * 34ul;
    ulong block_offset = embed_offset + ((ulong)token_id * row_bytes) + ((ulong)block_idx * 34ul);
    __global const uchar* bptr = weights_vram + block_offset;
    ushort d_raw = (ushort)bptr[0] | ((ushort)bptr[1] << 8);
    float d = half_to_float(d_raw);
    __global const char* qs = (__global const char*)(bptr + 2);

    x[gid] = d * (float)qs[sub_idx];
}

// ------------------------------------------------------------------------------
// 1. RMSNorm (Attention RMSNorm e FFN RMSNorm)
// ------------------------------------------------------------------------------
__kernel void k_rmsnorm_e4(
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
// 2. QKV Fused MatMul Multi-Workgroup (10 Workgroups de 256 threads)
// ------------------------------------------------------------------------------
__kernel void k_matmul_qkv_fused_e4(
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
// 3. RoPE e Atualização do KV-Cache
// ------------------------------------------------------------------------------
__kernel void k_rope_e4(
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
// 4. Atenção GQA com Softmax em LDS (32 Workgroups de 32 threads)
// ------------------------------------------------------------------------------
__kernel void k_gqa_attention_parallel_e4(
    __global float* att_out,
    __global const float* q,
    __global const float* kv_cache,
    int layer_idx,
    int current_pos
) {
    int hq = get_group_id(0);
    int tid = get_local_id(0);

    if (hq >= NUM_HEADS) return;

    int hkv = hq / 8;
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

    int num_positions = current_pos + 1;
    if (num_positions > MAX_CONTEXT) num_positions = MAX_CONTEXT;

    for (int p = tid; p < num_positions; p += 32) {
        ulong past_k_off = layer_k_base + ((ulong)p * kv_dim) + (ulong)kv_head_off;
        float dot = 0.0f;
        for (int i = 0; i < HEAD_DIM; i++) {
            dot += q[q_off + i] * kv_cache[past_k_off + (ulong)i];
        }
        dot *= 0.125f;
        s_scores[p] = dot;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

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
// 5. MatMul Q8 Genérico (Output Proj, FFN Down Proj e LM Head)
// ------------------------------------------------------------------------------
__kernel void k_matmul_q8_e4(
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
// 6. Conexão Residual In-Place (a += b)
// ------------------------------------------------------------------------------
__kernel void k_residual_add_e4(
    __global float* a,
    __global const float* b,
    int dim
) {
    int gid = get_global_id(0);
    if (gid < dim) a[gid] += b[gid];
}

// ------------------------------------------------------------------------------
// 7. Gate-Up-SwiGLU Fused Multi-Workgroup (22 Workgroups de 256 threads)
// ------------------------------------------------------------------------------
__kernel void k_fused_gate_up_swiglu_e4(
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

// ------------------------------------------------------------------------------
// 8. ArgMax e Seleção do Próximo Token em VRAM (Elimina leitura da CPU)
// Grava o token selecionado em *current_token_ptr e em token_history[step]
// Opcionalmente grava a linha de logits em step_logits_history para auditoria
// ------------------------------------------------------------------------------
__kernel void k_sample_argmax_and_advance_e4(
    __global int* current_token_ptr,
    __global int* token_history,
    __global float* step_logits_history,
    __global const float* logits,
    int vocab_size,
    int step
) {
    int tid = get_local_id(0); // 0 .. 255
    __local float l_max_vals[256];
    __local int   l_max_idxs[256];

    // Opcional: salvar logits para telemetria de paridade
    if (step_logits_history != 0) {
        ulong history_off = (ulong)step * (ulong)vocab_size;
        for (int i = tid; i < vocab_size; i += 256) {
            step_logits_history[history_off + (ulong)i] = logits[i];
        }
    }

    // Redução ArgMax
    float best_val = -1e30f;
    int   best_idx = 0;

    for (int i = tid; i < vocab_size; i += 256) {
        float val = logits[i];
        if (val > best_val) {
            best_val = val;
            best_idx = i;
        }
    }

    l_max_vals[tid] = best_val;
    l_max_idxs[tid] = best_idx;
    barrier(CLK_LOCAL_MEM_FENCE);

    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            if (l_max_vals[tid + s] > l_max_vals[tid]) {
                l_max_vals[tid] = l_max_vals[tid + s];
                l_max_idxs[tid] = l_max_idxs[tid + s];
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (tid == 0) {
        int winner = l_max_idxs[0];
        *current_token_ptr = winner;
        token_history[step] = winner;
    }
}
