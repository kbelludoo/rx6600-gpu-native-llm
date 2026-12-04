// ==============================================================================
// GPU-LLM-003 FASE C: KERNELS OTIMIZADOS TINYLLAMA-1.1B Q8_0 (AMD RDNA2)
// C1. Fusão MatMul Q, K e V (k_matmul_qkv_fused)
// C2. Fusão MatMul Gate, Up e SwiGLU (k_fused_gate_up_swiglu)
// C3. Atenção GQA Paralela com 32 Workgroups (1 por cabeça Q) e LDS
// C4. ArgMax Paralelo com Redução em Memória Local (LDS)
// ==============================================================================

#define DIM 2048
#define HIDDEN_DIM 5632
#define NUM_HEADS 32
#define NUM_KV_HEADS 4
#define HEAD_DIM 64
#define MAX_CONTEXT 512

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

// ------------------------------------------------------------------------------
// Embedding Lookup
// ------------------------------------------------------------------------------
__kernel void k_embed_token(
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
// RMSNorm Paralelo
// ------------------------------------------------------------------------------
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

// ------------------------------------------------------------------------------
// C1. FUSÃO MATMUL Q, K E V
// Global Work Size = 2048 (Q) + 256 (K) + 256 (V) = 2560 threads
// ------------------------------------------------------------------------------
__kernel void k_matmul_qkv_fused(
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

    int blocks_per_row = in_dim / 32;
    ulong row_stride_bytes = (ulong)blocks_per_row * 34ul;

    ulong row_offset;
    int write_idx;
    int dest_type; // 0 = Q, 1 = K, 2 = V

    if (gid < 2048) {
        dest_type = 0;
        write_idx = gid;
        row_offset = off_q + (ulong)gid * row_stride_bytes;
    } else if (gid < 2304) {
        dest_type = 1;
        write_idx = gid - 2048;
        row_offset = off_k + (ulong)write_idx * row_stride_bytes;
    } else {
        dest_type = 2;
        write_idx = gid - 2304;
        row_offset = off_v + (ulong)write_idx * row_stride_bytes;
    }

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

    if (dest_type == 0) q_out[write_idx] = row_sum;
    else if (dest_type == 1) k_out[write_idx] = row_sum;
    else v_out[write_idx] = row_sum;
}

// ------------------------------------------------------------------------------
// RoPE e Cacheamento de K e V
// ------------------------------------------------------------------------------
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

// ------------------------------------------------------------------------------
// C3. ATENÇÃO GQA PARALELA COM 32 WORKGROUPS (1 POR CABEÇA Q) E LDS
// Global Work Size = 32 * 32 = 1024 threads
// Local Work Size  = 32 threads (1 Wavefront completa por Cabeça Q)
// ------------------------------------------------------------------------------
__kernel void k_gqa_attention_parallel(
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

    // Memória local compartilhada no Compute Unit (LDS)
    __local float s_scores[MAX_CONTEXT];
    __local float s_max;
    __local float s_sum_exp;

    if (tid == 0) {
        s_max = -1e9f;
        s_sum_exp = 0.0f;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // Passo 1: Cálculo de scores Q * K_cache distribuído pelas 32 threads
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

    // Passo 2: Max reduction para Softmax estável (thread 0 encontra max)
    if (tid == 0) {
        float m = -1e9f;
        for (int p = 0; p < num_positions; p++) {
            if (s_scores[p] > m) m = s_scores[p];
        }
        s_max = m;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // Passo 3: Exponencial distribuído
    float my_m = s_max;
    for (int p = tid; p < num_positions; p += 32) {
        s_scores[p] = native_exp(s_scores[p] - my_m);
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // Passo 4: Sum exp reduction (thread 0 acumula)
    if (tid == 0) {
        float s = 0.0f;
        for (int p = 0; p < num_positions; p++) {
            s += s_scores[p];
        }
        s_sum_exp = 1.0f / (s + 1e-6f);
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // Passo 5: Normalização de scores
    float inv_sum = s_sum_exp;
    for (int p = tid; p < num_positions; p += 32) {
        s_scores[p] *= inv_sum;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // Passo 6: Acumulação do vetor de saída Attention Out = Sum(scores[p] * V_cache[p])
    // As 32 threads colaboram: cada thread calcula 2 dimensões do HEAD_DIM (64 / 32 = 2)
    for (int d_idx = tid; d_idx < HEAD_DIM; d_idx += 32) {
        float acc = 0.0f;
        for (int p = 0; p < num_positions; p++) {
            ulong past_v_off = layer_v_base + ((ulong)p * kv_dim) + (ulong)kv_head_off;
            acc += s_scores[p] * kv_cache[past_v_off + (ulong)d_idx];
        }
        att_out[q_off + d_idx] = acc;
    }
}

// ------------------------------------------------------------------------------
// MatMul Q8_0 Padrão (usado para Output Proj e FFN Down)
// ------------------------------------------------------------------------------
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

// ------------------------------------------------------------------------------
// C2. FUSÃO MATMUL GATE, UP E SWIGLU
// Global Work Size = 5632 threads
// Elimina o buffer intermediário de Gate e Up, escreve direto em ffn_act!
// ------------------------------------------------------------------------------
__kernel void k_fused_gate_up_swiglu(
    __global float* ffn_act,
    __global const float* x,
    __global const uchar* weights_vram,
    ulong off_gate,
    ulong off_up,
    int in_dim
) {
    int r = get_global_id(0);
    if (r >= HIDDEN_DIM) return;

    int blocks_per_row = in_dim / 32;
    ulong row_stride_bytes = (ulong)blocks_per_row * 34ul;

    __global const uchar* gate_row = weights_vram + off_gate + (ulong)r * row_stride_bytes;
    __global const uchar* up_row   = weights_vram + off_up   + (ulong)r * row_stride_bytes;

    float gate_sum = 0.0f;
    float up_sum   = 0.0f;

    for (int b = 0; b < blocks_per_row; b++) {
        int x_base = b * 32;

        // Gate dot
        __global const uchar* b_gate = gate_row + (ulong)b * 34ul;
        ushort d_gate_raw = (ushort)b_gate[0] | ((ushort)b_gate[1] << 8);
        float d_gate = half_to_float(d_gate_raw);
        __global const char* qs_gate = (__global const char*)(b_gate + 2);

        // Up dot
        __global const uchar* b_up = up_row + (ulong)b * 34ul;
        ushort d_up_raw = (ushort)b_up[0] | ((ushort)b_up[1] << 8);
        float d_up = half_to_float(d_up_raw);
        __global const char* qs_up = (__global const char*)(b_up + 2);

        float dot_gate = 0.0f;
        float dot_up   = 0.0f;

        #pragma unroll
        for (int j = 0; j < 32; j += 4) {
            float x0 = x[x_base + j];
            float x1 = x[x_base + j + 1];
            float x2 = x[x_base + j + 2];
            float x3 = x[x_base + j + 3];

            dot_gate += (float)qs_gate[j]     * x0 +
                        (float)qs_gate[j + 1] * x1 +
                        (float)qs_gate[j + 2] * x2 +
                        (float)qs_gate[j + 3] * x3;

            dot_up   += (float)qs_up[j]     * x0 +
                        (float)qs_up[j + 1] * x1 +
                        (float)qs_up[j + 2] * x2 +
                        (float)qs_up[j + 3] * x3;
        }

        gate_sum += d_gate * dot_gate;
        up_sum   += d_up   * dot_up;
    }

    // SwiGLU in-place nos registradores: swish(gate) * up
    float sw = gate_sum / (1.0f + native_exp(-gate_sum));
    ffn_act[r] = sw * up_sum;
}

// ------------------------------------------------------------------------------
// Conexão Residual: a = a + b
// ------------------------------------------------------------------------------
__kernel void k_residual_add(
    __global float* a,
    __global const float* b,
    int dim
) {
    int gid = get_global_id(0);
    if (gid < dim) a[gid] += b[gid];
}

// ------------------------------------------------------------------------------
// C4. ARGMAX PARALELO COM REDUÇÃO EM MEMÓRIA LOCAL (LDS)
// Global Work Size = 256 threads
// Local Work Size  = 256 threads (8 Wavefronts no mesmo Workgroup)
// ------------------------------------------------------------------------------
__kernel void k_sample_argmax_parallel(
    __global int* best_token_out,
    __global const float* logits,
    int vocab_size
) {
    int tid = get_local_id(0);

    __local float l_max[256];
    __local int   l_idx[256];

    // Cada uma das 256 threads varre uma fatia dos 32.000 logits
    float my_max = -1e9f;
    int my_idx = 0;

    for (int i = tid; i < vocab_size; i += 256) {
        float val = logits[i];
        if (val > my_max) {
            my_max = val;
            my_idx = i;
        }
    }

    l_max[tid] = my_max;
    l_idx[tid] = my_idx;
    barrier(CLK_LOCAL_MEM_FENCE);

    // Redução em árvore em LDS: 256 -> 128 -> 64 -> 32 -> 16 -> 8 -> 4 -> 2 -> 1
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            if (l_max[tid + s] > l_max[tid]) {
                l_max[tid] = l_max[tid + s];
                l_idx[tid] = l_idx[tid + s];
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (tid == 0) {
        *best_token_out = l_idx[0];
    }
}
