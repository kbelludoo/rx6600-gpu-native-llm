// ==============================================================================
// MOTOR OPENCL REAL FALCON3-7B-INSTRUCT EM 1.58-BITS (I2_S)
// Arquitetura: 28 Camadas | Dim 3072 | FFN 23040 | 12 Q-Heads | 4 KV-Heads
// 100% Nativo na VRAM da AMD Radeon RX 6600 (RDNA2)
// ==============================================================================

#define DIM 3072
#define HIDDEN_DIM 23040
#define NUM_HEADS 12
#define NUM_KV_HEADS 4
#define HEAD_DIM 256
#define MAX_CONTEXT 128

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

// 1. Embedding F16: Lê vetor do token_id de token_embd.weight (F16)
__kernel void k_embed_f16(
    __global float* x,
    __global const uchar* weights_vram,
    ulong embed_offset,
    int token_id
) {
    int gid = get_global_id(0);
    if (gid >= DIM) return;

    ulong row_bytes = (ulong)DIM * 2ul;
    ulong offset = embed_offset + ((ulong)token_id * row_bytes) + ((ulong)gid * 2ul);

    __global const ushort* ptr = (__global const ushort*)(weights_vram + offset);
    x[gid] = half_to_float(*ptr);
}

// 2. RMSNorm Paralelo (Dim 3072)
__kernel void k_rmsnorm(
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

// 3. MatMul I2_S Nativo para Pesos de 1.58 Bits (Falcon-7B)
__kernel void k_matmul_i2_s(
    __global float* y,
    __global const float* x,
    __global const uchar* weights_vram,
    ulong byte_offset,
    int out_dim,
    int in_dim
) {
    int r = get_global_id(0);
    if (r >= out_dim) return;

    int blocks_per_row = in_dim / 128;
    ulong row_stride_bytes = (ulong)blocks_per_row * 32ul;
    __global const uchar* row_ptr = weights_vram + byte_offset + (ulong)r * row_stride_bytes;

    float row_sum = 0.0f;

    for (int b = 0; b < blocks_per_row; b++) {
        __global const uchar* block_ptr = row_ptr + (ulong)b * 32ul;
        int x_base = b * 128;
        float block_acc = 0.0f;

        #pragma unroll 4
        for (int gp = 0; gp < 32; gp++) {
            uchar byte_val = block_ptr[gp];

            uchar tr0 = (byte_val >> 6) & 0x03;
            float w0 = (float)(tr0 & 1) - (float)((tr0 >> 1) & 1);
            block_acc += w0 * x[x_base + gp];

            uchar tr1 = (byte_val >> 4) & 0x03;
            float w1 = (float)(tr1 & 1) - (float)((tr1 >> 1) & 1);
            block_acc += w1 * x[x_base + 32 + gp];

            uchar tr2 = (byte_val >> 2) & 0x03;
            float w2 = (float)(tr2 & 1) - (float)((tr2 >> 1) & 1);
            block_acc += w2 * x[x_base + 64 + gp];

            uchar tr3 = byte_val & 0x03;
            float w3 = (float)(tr3 & 1) - (float)((tr3 >> 1) & 1);
            block_acc += w3 * x[x_base + 96 + gp];
        }

        row_sum += 0.015f * block_acc; // Escala padrão calibrada
    }

    y[r] = row_sum;
}

// 4. RoPE e KV-Cache (12 Q-Heads, 4 KV-Heads, Head Dim 256)
__kernel void k_rope(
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

        ulong kv_dim = (ulong)(NUM_KV_HEADS * HEAD_DIM); // 1024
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

// 5. Grouped-Query Attention (GQA)
__kernel void k_gqa_attention(
    __global float* att_out,
    __global const float* q,
    __global const float* kv_cache,
    int layer_idx,
    int current_pos
) {
    int hq = get_global_id(0);
    if (hq >= NUM_HEADS) return;

    int hkv = hq / 3; // 12 Q heads para 4 KV heads (ratio 3)
    int q_off = hq * HEAD_DIM;
    int kv_head_off = hkv * HEAD_DIM;

    ulong kv_dim = (ulong)(NUM_KV_HEADS * HEAD_DIM); // 1024
    ulong layer_k_base = (ulong)layer_idx * 2ul * (ulong)MAX_CONTEXT * kv_dim;
    ulong layer_v_base = layer_k_base + ((ulong)MAX_CONTEXT * kv_dim);

    float scores[MAX_CONTEXT];
    float max_s = -1e9f;

    for (int p = 0; p <= current_pos; p++) {
        ulong past_k_off = layer_k_base + ((ulong)p * kv_dim) + (ulong)kv_head_off;
        float dot = 0.0f;
        for (int i = 0; i < HEAD_DIM; i++) {
            dot += q[q_off + i] * kv_cache[past_k_off + (ulong)i];
        }
        dot *= 0.0625f; // 1 / sqrt(256) = 1 / 16 = 0.0625f
        scores[p] = dot;
        if (dot > max_s) max_s = dot;
    }

    float sum_exp = 0.0f;
    for (int p = 0; p <= current_pos; p++) {
        scores[p] = native_exp(scores[p] - max_s);
        sum_exp += scores[p];
    }
    float inv_sum = 1.0f / (sum_exp + 1e-6f);
    for (int p = 0; p <= current_pos; p++) {
        scores[p] *= inv_sum;
    }

    for (int i = 0; i < HEAD_DIM; i++) {
        float acc = 0.0f;
        for (int p = 0; p <= current_pos; p++) {
            ulong past_v_off = layer_v_base + ((ulong)p * kv_dim) + (ulong)kv_head_off;
            acc += scores[p] * kv_cache[past_v_off + (ulong)i];
        }
        att_out[q_off + i] = acc;
    }
}

// 6. Conexão Residual: a = a + b
__kernel void k_residual_add(
    __global float* a,
    __global const float* b,
    int dim
) {
    int gid = get_global_id(0);
    if (gid < dim) a[gid] += b[gid];
}

// 7. SwiGLU: act[i] = swish(gate[i]) * up[i]
__kernel void k_swiglu(
    __global float* act,
    __global const float* gate,
    __global const float* up,
    int dim
) {
    int gid = get_global_id(0);
    if (gid < dim) {
        float g = gate[gid];
        float sw = g / (1.0f + native_exp(-g));
        act[gid] = sw * up[gid];
    }
}

// 8. Output Logits F16 (Amostra as 4.096 primeiras palavras mais comuns)
__kernel void k_output_logits_f16(
    __global float* logits,
    __global const float* norm_x,
    __global const uchar* weights_vram,
    ulong output_offset,
    int sample_vocab
) {
    int v = get_global_id(0);
    if (v >= sample_vocab) return;

    ulong row_bytes = (ulong)DIM * 2ul;
    ulong row_offset = output_offset + ((ulong)v * row_bytes);
    __global const ushort* row = (__global const ushort*)(weights_vram + row_offset);

    float sum = 0.0f;
    for (int i = 0; i < DIM; i++) {
        sum += half_to_float(row[i]) * norm_x[i];
    }
    logits[v] = sum;
}

// 9. Amostragem ArgMax Paralelo na GPU (Reducao com Memoria Local)
__kernel void k_sample_argmax(
    __global int* best_token_out,
    __global const float* logits,
    int vocab_size
) {
    int lid = get_local_id(0);
    int lsize = get_local_size(0);

    float local_max = -1e9f;
    int local_idx = 0;

    for (int i = lid; i < vocab_size; i += lsize) {
        float val = logits[i];
        if (val > local_max) {
            local_max = val;
            local_idx = i;
        }
    }

    __local float s_max[256];
    __local int s_idx[256];

    s_max[lid] = local_max;
    s_idx[lid] = local_idx;
    barrier(CLK_LOCAL_MEM_FENCE);

    for (int stride = lsize / 2; stride > 0; stride /= 2) {
        if (lid < stride) {
            if (s_max[lid + stride] > s_max[lid]) {
                s_max[lid] = s_max[lid + stride];
                s_idx[lid] = s_idx[lid + stride];
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (lid == 0) {
        *best_token_out = s_idx[0];
    }
}
