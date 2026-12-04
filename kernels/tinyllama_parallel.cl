// ==============================================================================
// KERNELS PARALELOS TINYLLAMA-1.1B (Q8_0) 100% NA GPU (OpenCL C)
// Cada kernel é executado de forma massivamente paralela nos Compute Units da placa
// ==============================================================================

#define DIM 2048
#define HIDDEN_DIM 5632
#define NUM_HEADS 32
#define NUM_KV_HEADS 4
#define HEAD_DIM 64
#define MAX_CONTEXT 64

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

// 1. RMSNorm Paralelo
__kernel void k_rmsnorm(
    __global float* out,
    __global const float* in,
    __global const float* weights_vram,
    ulong float_offset,
    int dim
) {
    uint gid = get_global_id(0);
    __global const float* w = weights_vram + float_offset;

    // Calcula soma dos quadrados
    float sum_sq = 0.0f;
    for (int i = 0; i < dim; i++) {
        sum_sq += in[i] * in[i];
    }
    float scale = rsqrt((sum_sq / (float)dim) + 1e-5f);

    if (gid < (uint)dim) {
        out[gid] = in[gid] * scale * w[gid];
    }
}

// 2. MatMul Q8_0 Paralela: N threads calculam N linhas de saída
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
        #pragma unroll 4
        for (int j = 0; j < 32; j++) {
            dot += (float)qs[j] * x[x_base + j];
        }
        row_sum += d * dot;
    }
    y[r] = row_sum;
}

// 3. RoPE e Grouped-Query Attention (GQA) na VRAM
__kernel void k_rope_gqa(
    __global float* att_out,
    __global float* q,
    __global float* k,
    __global float* v,
    __global float* kv_cache,
    int layer_idx,
    int current_pos
) {
    int hq = get_global_id(0);
    if (hq >= NUM_HEADS) return;

    int hkv = hq / 8; // 32 Q heads para 4 KV heads (GQA)
    int q_off = hq * HEAD_DIM;
    int kv_head_off = hkv * HEAD_DIM;

    // Aplica RoPE na cabeça Q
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

    // Se for uma das primeiras 4 threads, aplica RoPE em K e grava no KV-cache
    if (hq < NUM_KV_HEADS) {
        int k_off = hq * HEAD_DIM;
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

        ulong stride = (ulong)MAX_CONTEXT * (ulong)DIM;
        ulong k_cache_off = ((ulong)layer_idx * 2ul * stride) + ((ulong)current_pos * (ulong)(NUM_KV_HEADS * HEAD_DIM)) + (ulong)k_off;
        ulong v_cache_off = ((ulong)layer_idx * 2ul * stride) + stride + ((ulong)current_pos * (ulong)(NUM_KV_HEADS * HEAD_DIM)) + (ulong)k_off;

        for (int i = 0; i < HEAD_DIM; i++) {
            kv_cache[k_cache_off + (ulong)i] = k[k_off + i];
            kv_cache[v_cache_off + (ulong)i] = v[k_off + i];
        }
    }

    barrier(CLK_GLOBAL_MEM_FENCE);

    // Atenção com posições passadas
    ulong stride = (ulong)MAX_CONTEXT * (ulong)DIM;
    float scores[MAX_CONTEXT];
    float max_s = -1e9f;

    for (int p = 0; p <= current_pos; p++) {
        float dot = 0.0f;
        ulong past_k_off = ((ulong)layer_idx * 2ul * stride) + ((ulong)p * (ulong)(NUM_KV_HEADS * HEAD_DIM)) + (ulong)kv_head_off;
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
    for (int p = 0; p <= current_pos; p++) scores[p] *= inv_sum;

    for (int i = 0; i < HEAD_DIM; i++) {
        float acc = 0.0f;
        for (int p = 0; p <= current_pos; p++) {
            ulong past_v_off = ((ulong)layer_idx * 2ul * stride) + stride + ((ulong)p * (ulong)(NUM_KV_HEADS * HEAD_DIM)) + (ulong)kv_head_off;
            acc += scores[p] * kv_cache[past_v_off + (ulong)i];
        }
        att_out[q_off + i] = acc;
    }
}

// 4. Conexão Residual: a = a + b
__kernel void k_residual_add(
    __global float* a,
    __global const float* b,
    int dim
) {
    int gid = get_global_id(0);
    if (gid < dim) a[gid] += b[gid];
}

// 5. SwiGLU: act[i] = swish(gate[i]) * up[i]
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

// 6. Amostragem de Logits na GPU
__kernel void k_sample_logits(
    __global const float* norm_x,
    __global const uchar* weights_vram,
    ulong out_head_offset,
    float temperature,
    __global int* best_token_out,
    int vocab_sample_size
) {
    if (get_global_id(0) != 0) return;

    float max_l = -1e9f;
    int best_tok = 2;

    int blocks = DIM / 32;
    ulong row_stride = (ulong)blocks * 34ul;

    for (int v = 0; v < vocab_sample_size; v++) {
        __global const uchar* row = weights_vram + out_head_offset + (ulong)v * row_stride;
        float row_sum = 0.0f;
        for (int b = 0; b < blocks; b++) {
            __global const uchar* block_ptr = row + (ulong)b * 34ul;
            ushort d_raw = (ushort)block_ptr[0] | ((ushort)block_ptr[1] << 8);
            float d = half_to_float(d_raw);
            __global const char* qs = (__global const char*)(block_ptr + 2);
            int x_base = b * 32;
            float dot = 0.0f;
            for (int j = 0; j < 32; j++) dot += (float)qs[j] * norm_x[x_base + j];
            row_sum += d * dot;
        }

        float scaled = row_sum / (temperature > 0.05f ? temperature : 1.0f);
        if (scaled > max_l) {
            max_l = scaled;
            best_tok = v;
        }
    }

    *best_token_out = best_tok;
}
