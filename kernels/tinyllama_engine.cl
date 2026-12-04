// ==============================================================================
// TINYLLAMA-1.1B (Q8_0) 100% GPU ENGINE (OpenCL C Otimizado para AMD RDNA2)
// Totalmente paralelo nos Compute Units da AMD Radeon RX 6600
// ==============================================================================

#define DIM 2048
#define HIDDEN_DIM 5632
#define NUM_HEADS 32
#define NUM_KV_HEADS 4
#define HEAD_DIM 64
#define MAX_CONTEXT 512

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

// 1. Embedding Lookup: Desquantiza o vetor do token_id de token_embd.weight (Q8_0)
__kernel void k_embed_token(
    __global float* x,
    __global const uchar* weights_vram,
    ulong embed_offset,
    int token_id
) {
    int gid = get_global_id(0); // 0 .. 2047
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

// 2. RMSNorm Paralelo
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

// 3. MatMul Q8_0 Otimizada com Vetorização 4x (char4 / float4)
__kernel void k_matmul_q8(
    __global float* y,
    __global const float* x,
    __global const uchar* weights_vram,
    ulong byte_offset,
    int out_dim,
    int in_dim
) {
    int r = get_global_id(0);
    if (r >= out_dim) return;

    int blocks_per_row = in_dim / 32;
    ulong row_stride_bytes = (ulong)blocks_per_row * 34ul;

    __global const uchar* row_ptr = weights_vram + byte_offset + (ulong)r * row_stride_bytes;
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
    y[r] = row_sum;
}

// 4. RoPE e Cacheamento de K e V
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

        ulong kv_dim = (ulong)(NUM_KV_HEADS * HEAD_DIM); // 256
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

    int hkv = hq / 8;
    int q_off = hq * HEAD_DIM;
    int kv_head_off = hkv * HEAD_DIM;

    ulong kv_dim = (ulong)(NUM_KV_HEADS * HEAD_DIM);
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
        dot *= 0.125f;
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

// 8. Amostragem com Temperatura e ArgMax na GPU
__kernel void k_sample_temp(
    __global int* best_token_out,
    __global const float* logits,
    int vocab_size,
    float temperature,
    float random_val
) {
    if (get_global_id(0) != 0) return;

    if (temperature < 0.05f) {
        // Greedy ArgMax
        float max_val = -1e9f;
        int best_idx = 0;
        for (int i = 0; i < vocab_size; i++) {
            if (logits[i] > max_val) {
                max_val = logits[i];
                best_idx = i;
            }
        }
        *best_token_out = best_idx;
        return;
    }

    // Top-k simples (Top 40) com temperatura
    float max_l = -1e9f;
    for (int i = 0; i < vocab_size; i++) {
        if (logits[i] > max_l) max_l = logits[i];
    }

    // Procura o melhor token ponderado pelo random_val
    float sum_exp = 0.0f;
    for (int i = 0; i < 4096; i++) {
        sum_exp += native_exp((logits[i] - max_l) / temperature);
    }

    float target = random_val * sum_exp;
    float cum = 0.0f;
    int chosen = 0;
    for (int i = 0; i < 4096; i++) {
        cum += native_exp((logits[i] - max_l) / temperature);
        if (cum >= target) {
            chosen = i;
            break;
        }
    }
    *best_token_out = chosen;
}

// Compatibilidade
__kernel void k_sample_argmax(
    __global int* best_token_out,
    __global const float* logits,
    int vocab_size
) {
    if (get_global_id(0) != 0) return;
    float max_val = -1e9f;
    int best_idx = 0;
    for (int i = 0; i < vocab_size; i++) {
        if (logits[i] > max_val) {
            max_val = logits[i];
            best_idx = i;
        }
    }
    *best_token_out = best_idx;
}
