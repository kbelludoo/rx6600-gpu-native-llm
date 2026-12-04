// ==============================================================================
// GPU-LLM-004 FASE D: AUTOREGRESSIVE PERSISTENT MEGAKERNEL (AMD RDNA2)
// Executa o ciclo autorregressivo completo de LLM diretamente na VRAM
// 1 ÚNICO DISPATCH DA CPU PARA TODA A SEQUÊNCIA (PREFILL + GERAÇÃO)
// ==============================================================================

#define DIM 2048
#define HIDDEN_DIM 5632
#define NUM_HEADS 32
#define NUM_KV_HEADS 4
#define HEAD_DIM 64
#define MAX_CONTEXT 512
#define VOCAB_SIZE 32000
#define NUM_LAYERS 22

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
    ulong attn_norm;
    ulong attn_q;
    ulong attn_k;
    ulong attn_v;
    ulong attn_out;
    ulong ffn_norm;
    ulong ffn_gate;
    ulong ffn_up;
    ulong ffn_down;
} GpuLayerOffsets;

typedef struct {
    int prompt_len;
    int max_new_tokens;
    int current_pos;
    int current_token;
    int eos_token;
    int total_tokens_generated;
} GpuAutoregressiveState;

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

// ==============================================================================
// KERNEL AUTORREGRESSIVO PERSISTENTE NA GPU
// ==============================================================================
__kernel void k_tinyllama_autoregressive_megakernel(
    __global GpuAutoregressiveState* state,
    __global int* token_history,               // [MAX_CONTEXT]
    __global const GpuLayerOffsets* layers,    // [22]
    __global const uchar* weights_vram,        // 1.17 GB pesos
    ulong embed_offset,
    ulong output_norm_offset,
    ulong output_offset,
    __global float* x,                         // [2048]
    __global float* norm_x,                    // [2048]
    __global float* q,                         // [2048]
    __global float* k,                         // [256]
    __global float* v,                         // [256]
    __global float* att_out,                   // [2048]
    __global float* x_proj,                    // [2048]
    __global float* ffn_act,                   // [5632]
    __global float* kv_cache,                  // [22 * 2 * 512 * 256]
    __global float* logits,                    // [32000]
    __global float* step_logits_history        // [MAX_TOKENS * 32000] (Auditoria de paridade de logits)
) {
    int tid = get_local_id(0); // 0 .. 255

    __local float l_reduce[256];
    __local int   l_indices[256];
    __local float s_scores[MAX_CONTEXT];

    int prompt_len = state->prompt_len;
    int max_tokens = state->max_new_tokens;
    int eos_tok    = state->eos_token;

    int cur_pos = 0;
    int tokens_generated = 0;
    int cur_tok = token_history[0];

    // ==========================================================================
    // FASE 1: PREFILL DO PROMPT NA GPU
    // ==========================================================================
    for (int p = 0; p < prompt_len; p++) {
        cur_pos = p;
        cur_tok = token_history[p];

        // 1. Embedding lookup
        ulong row_bytes = (ulong)(DIM / 32) * 34ul;
        ulong emb_base = embed_offset + ((ulong)cur_tok * row_bytes);

        for (int gid = tid; gid < DIM; gid += 256) {
            int block_idx = gid / 32;
            int sub_idx   = gid % 32;
            ulong block_offset = emb_base + ((ulong)block_idx * 34ul);
            __global const uchar* bptr = weights_vram + block_offset;
            ushort d_raw = (ushort)bptr[0] | ((ushort)bptr[1] << 8);
            float d = half_to_float(d_raw);
            __global const char* qs = (__global const char*)(bptr + 2);
            x[gid] = d * (float)qs[sub_idx];
        }
        barrier(CLK_GLOBAL_MEM_FENCE | CLK_LOCAL_MEM_FENCE);

        // 2. Loop das 22 camadas
        for (int l = 0; l < NUM_LAYERS; l++) {
            GpuLayerOffsets lay = layers[l];

            // 2.1 Attention RMSNorm
            float my_sum = 0.0f;
            for (int i = tid; i < DIM; i += 256) my_sum += x[i] * x[i];
            l_reduce[tid] = my_sum;
            barrier(CLK_LOCAL_MEM_FENCE);
            for (int s = 128; s > 0; s >>= 1) {
                if (tid < s) l_reduce[tid] += l_reduce[tid + s];
                barrier(CLK_LOCAL_MEM_FENCE);
            }
            float scale = rsqrt((l_reduce[0] / (float)DIM) + 1e-5f);
            __global const float* w_attn_norm = (__global const float*)(weights_vram + lay.attn_norm);
            for (int i = tid; i < DIM; i += 256) norm_x[i] = x[i] * scale * w_attn_norm[i];
            barrier(CLK_GLOBAL_MEM_FENCE | CLK_LOCAL_MEM_FENCE);

            // 2.2 Fusão MatMul Q, K e V
            for (int row = tid; row < 2560; row += 256) {
                if (row < 2048) {
                    ulong off = lay.attn_q + (ulong)row * ((ulong)(DIM / 32) * 34ul);
                    q[row] = dot_q8_row(weights_vram, off, norm_x, DIM);
                } else if (row < 2304) {
                    int k_idx = row - 2048;
                    ulong off = lay.attn_k + (ulong)k_idx * ((ulong)(DIM / 32) * 34ul);
                    k[k_idx] = dot_q8_row(weights_vram, off, norm_x, DIM);
                } else {
                    int v_idx = row - 2304;
                    ulong off = lay.attn_v + (ulong)v_idx * ((ulong)(DIM / 32) * 34ul);
                    v[v_idx] = dot_q8_row(weights_vram, off, norm_x, DIM);
                }
            }
            barrier(CLK_GLOBAL_MEM_FENCE | CLK_LOCAL_MEM_FENCE);

            // 2.3 RoPE e Atualização do KV-Cache
            if (tid < NUM_HEADS) {
                int h = tid;
                int q_off = h * HEAD_DIM;
                for (int i = 0; i < HEAD_DIM; i += 2) {
                    float freq = native_powr(10000.0f, -(float)i / (float)HEAD_DIM);
                    float theta = (float)cur_pos * freq;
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
                        float theta = (float)cur_pos * freq;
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
                    ulong k_dest = layer_k_base + ((ulong)cur_pos * kv_dim) + (ulong)k_off;
                    ulong v_dest = layer_v_base + ((ulong)cur_pos * kv_dim) + (ulong)k_off;

                    for (int i = 0; i < HEAD_DIM; i++) {
                        kv_cache[k_dest + (ulong)i] = k[k_off + i];
                        kv_cache[v_dest + (ulong)i] = v[k_off + i];
                    }
                }
            }
            barrier(CLK_GLOBAL_MEM_FENCE | CLK_LOCAL_MEM_FENCE);

            // 2.4 Atenção GQA sobre o Histórico do KV-Cache
            ulong kv_dim = (ulong)(NUM_KV_HEADS * HEAD_DIM);
            ulong layer_k_base = (ulong)l * 2ul * (ulong)MAX_CONTEXT * kv_dim;
            ulong layer_v_base = layer_k_base + ((ulong)MAX_CONTEXT * kv_dim);
            int num_positions = cur_pos + 1;

            for (int hq = 0; hq < NUM_HEADS; hq++) {
                int hkv = hq / 8;
                int q_off = hq * HEAD_DIM;
                int kv_head_off = hkv * HEAD_DIM;

                for (int pos_idx = tid; pos_idx < num_positions; pos_idx += 256) {
                    ulong past_k_off = layer_k_base + ((ulong)pos_idx * kv_dim) + (ulong)kv_head_off;
                    float dot = 0.0f;
                    for (int i = 0; i < HEAD_DIM; i++) {
                        dot += q[q_off + i] * kv_cache[past_k_off + (ulong)i];
                    }
                    s_scores[pos_idx] = dot * 0.125f;
                }
                barrier(CLK_LOCAL_MEM_FENCE);

                if (tid == 0) {
                    float m = -1e9f;
                    for (int pos_idx = 0; pos_idx < num_positions; pos_idx++) {
                        if (s_scores[pos_idx] > m) m = s_scores[pos_idx];
                    }
                    l_reduce[0] = m;
                }
                barrier(CLK_LOCAL_MEM_FENCE);

                float s_max = l_reduce[0];
                for (int pos_idx = tid; pos_idx < num_positions; pos_idx += 256) {
                    s_scores[pos_idx] = native_exp(s_scores[pos_idx] - s_max);
                }
                barrier(CLK_LOCAL_MEM_FENCE);

                if (tid == 0) {
                    float s = 0.0f;
                    for (int pos_idx = 0; pos_idx < num_positions; pos_idx++) s += s_scores[pos_idx];
                    l_reduce[0] = 1.0f / (s + 1e-6f);
                }
                barrier(CLK_LOCAL_MEM_FENCE);

                float inv_sum = l_reduce[0];
                for (int pos_idx = tid; pos_idx < num_positions; pos_idx += 256) {
                    s_scores[pos_idx] *= inv_sum;
                }
                barrier(CLK_LOCAL_MEM_FENCE);

                for (int d_idx = tid; d_idx < HEAD_DIM; d_idx += 256) {
                    float acc = 0.0f;
                    for (int pos_idx = 0; pos_idx < num_positions; pos_idx++) {
                        ulong past_v_off = layer_v_base + ((ulong)pos_idx * kv_dim) + (ulong)kv_head_off;
                        acc += s_scores[pos_idx] * kv_cache[past_v_off + (ulong)d_idx];
                    }
                    att_out[q_off + d_idx] = acc;
                }
                barrier(CLK_LOCAL_MEM_FENCE);
            }
            barrier(CLK_GLOBAL_MEM_FENCE | CLK_LOCAL_MEM_FENCE);

            // 2.5 Attention Output Projection
            for (int r = tid; r < DIM; r += 256) {
                ulong off = lay.attn_out + (ulong)r * ((ulong)(DIM / 32) * 34ul);
                x_proj[r] = dot_q8_row(weights_vram, off, att_out, DIM);
            }
            barrier(CLK_GLOBAL_MEM_FENCE | CLK_LOCAL_MEM_FENCE);

            // 2.6 Residual Add
            for (int i = tid; i < DIM; i += 256) x[i] += x_proj[i];
            barrier(CLK_GLOBAL_MEM_FENCE | CLK_LOCAL_MEM_FENCE);

            // 2.7 FFN RMSNorm
            float ffn_sum = 0.0f;
            for (int i = tid; i < DIM; i += 256) ffn_sum += x[i] * x[i];
            l_reduce[tid] = ffn_sum;
            barrier(CLK_LOCAL_MEM_FENCE);
            for (int s = 128; s > 0; s >>= 1) {
                if (tid < s) l_reduce[tid] += l_reduce[tid + s];
                barrier(CLK_LOCAL_MEM_FENCE);
            }
            float ffn_scale = rsqrt((l_reduce[0] / (float)DIM) + 1e-5f);
            __global const float* w_ffn_norm = (__global const float*)(weights_vram + lay.ffn_norm);
            for (int i = tid; i < DIM; i += 256) norm_x[i] = x[i] * ffn_scale * w_ffn_norm[i];
            barrier(CLK_GLOBAL_MEM_FENCE | CLK_LOCAL_MEM_FENCE);

            // 2.8 Fusão MatMul Gate, Up e SwiGLU
            for (int r = tid; r < HIDDEN_DIM; r += 256) {
                ulong off_gate = lay.ffn_gate + (ulong)r * ((ulong)(DIM / 32) * 34ul);
                ulong off_up   = lay.ffn_up   + (ulong)r * ((ulong)(DIM / 32) * 34ul);
                float g_val = dot_q8_row(weights_vram, off_gate, norm_x, DIM);
                float u_val = dot_q8_row(weights_vram, off_up, norm_x, DIM);
                float sw = g_val / (1.0f + native_exp(-g_val));
                ffn_act[r] = sw * u_val;
            }
            barrier(CLK_GLOBAL_MEM_FENCE | CLK_LOCAL_MEM_FENCE);

            // 2.9 FFN Down Projection
            for (int r = tid; r < DIM; r += 256) {
                ulong off = lay.ffn_down + (ulong)r * ((ulong)(HIDDEN_DIM / 32) * 34ul);
                x_proj[r] = dot_q8_row(weights_vram, off, ffn_act, HIDDEN_DIM);
            }
            barrier(CLK_GLOBAL_MEM_FENCE | CLK_LOCAL_MEM_FENCE);

            // 2.10 Residual Add
            for (int i = tid; i < DIM; i += 256) x[i] += x_proj[i];
            barrier(CLK_GLOBAL_MEM_FENCE | CLK_LOCAL_MEM_FENCE);
        }
    }

    // ==========================================================================
    // FASE 2: GERAÇÃO AUTORREGRESSIVA PERSISTENTE (N NOVOS TOKENS)
    // ==========================================================================
    while (tokens_generated < max_tokens && cur_pos < MAX_CONTEXT - 1) {

        // 1. Output RMSNorm final
        float out_sum = 0.0f;
        for (int i = tid; i < DIM; i += 256) out_sum += x[i] * x[i];
        l_reduce[tid] = out_sum;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int s = 128; s > 0; s >>= 1) {
            if (tid < s) l_reduce[tid] += l_reduce[tid + s];
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        float out_scale = rsqrt((l_reduce[0] / (float)DIM) + 1e-5f);
        __global const float* w_out_norm = (__global const float*)(weights_vram + output_norm_offset);
        for (int i = tid; i < DIM; i += 256) norm_x[i] = x[i] * out_scale * w_out_norm[i];
        barrier(CLK_GLOBAL_MEM_FENCE | CLK_LOCAL_MEM_FENCE);

        // 2. Output Head Logits (32.000)
        for (int r = tid; r < VOCAB_SIZE; r += 256) {
            ulong off = output_offset + (ulong)r * ((ulong)(DIM / 32) * 34ul);
            logits[r] = dot_q8_row(weights_vram, off, norm_x, DIM);
        }
        barrier(CLK_GLOBAL_MEM_FENCE | CLK_LOCAL_MEM_FENCE);

        // Registro de telemetria dos logits para auditoria matemática C-D (em VRAM)
        if (step_logits_history != 0) {
            ulong step_off = (ulong)tokens_generated * (ulong)VOCAB_SIZE;
            for (int r = tid; r < VOCAB_SIZE; r += 256) {
                step_logits_history[step_off + (ulong)r] = logits[r];
            }
            barrier(CLK_GLOBAL_MEM_FENCE | CLK_LOCAL_MEM_FENCE);
        }

        // 3. ArgMax Paralelo em LDS
        float my_max = -1e9f;
        int   my_idx = 0;
        for (int i = tid; i < VOCAB_SIZE; i += 256) {
            float val = logits[i];
            if (val > my_max) {
                my_max = val;
                my_idx = i;
            }
        }
        l_reduce[tid]  = my_max;
        l_indices[tid] = my_idx;
        barrier(CLK_LOCAL_MEM_FENCE);

        for (int s = 128; s > 0; s >>= 1) {
            if (tid < s) {
                if (l_reduce[tid + s] > l_reduce[tid]) {
                    l_reduce[tid]  = l_reduce[tid + s];
                    l_indices[tid] = l_indices[tid + s];
                }
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }

        int next_token = l_indices[0];

        // Atualiza estado e histórico
        if (tid == 0) {
            token_history[cur_pos + 1] = next_token;
            state->current_token = next_token;
            state->current_pos = cur_pos + 1;
            state->total_tokens_generated = tokens_generated + 1;
        }

        cur_tok = next_token;
        cur_pos++;
        tokens_generated++;

        barrier(CLK_GLOBAL_MEM_FENCE | CLK_LOCAL_MEM_FENCE);

        if (cur_tok == eos_tok || tokens_generated >= max_tokens) {
            break;
        }

        // 4. Executa forward do próximo token gerado para alimentar o próximo passo
        ulong row_bytes = (ulong)(DIM / 32) * 34ul;
        ulong emb_base = embed_offset + ((ulong)cur_tok * row_bytes);

        for (int gid = tid; gid < DIM; gid += 256) {
            int block_idx = gid / 32;
            int sub_idx   = gid % 32;
            ulong block_offset = emb_base + ((ulong)block_idx * 34ul);
            __global const uchar* bptr = weights_vram + block_offset;
            ushort d_raw = (ushort)bptr[0] | ((ushort)bptr[1] << 8);
            float d = half_to_float(d_raw);
            __global const char* qs = (__global const char*)(bptr + 2);
            x[gid] = d * (float)qs[sub_idx];
        }
        barrier(CLK_GLOBAL_MEM_FENCE | CLK_LOCAL_MEM_FENCE);

        // Loop das 22 camadas para o próximo token
        for (int l = 0; l < NUM_LAYERS; l++) {
            GpuLayerOffsets lay = layers[l];

            // Attention RMSNorm
            float my_sum = 0.0f;
            for (int i = tid; i < DIM; i += 256) my_sum += x[i] * x[i];
            l_reduce[tid] = my_sum;
            barrier(CLK_LOCAL_MEM_FENCE);
            for (int s = 128; s > 0; s >>= 1) {
                if (tid < s) l_reduce[tid] += l_reduce[tid + s];
                barrier(CLK_LOCAL_MEM_FENCE);
            }
            float scale = rsqrt((l_reduce[0] / (float)DIM) + 1e-5f);
            __global const float* w_attn_norm = (__global const float*)(weights_vram + lay.attn_norm);
            for (int i = tid; i < DIM; i += 256) norm_x[i] = x[i] * scale * w_attn_norm[i];
            barrier(CLK_GLOBAL_MEM_FENCE | CLK_LOCAL_MEM_FENCE);

            // MatMul QKV Fused
            for (int row = tid; row < 2560; row += 256) {
                if (row < 2048) {
                    ulong off = lay.attn_q + (ulong)row * ((ulong)(DIM / 32) * 34ul);
                    q[row] = dot_q8_row(weights_vram, off, norm_x, DIM);
                } else if (row < 2304) {
                    int k_idx = row - 2048;
                    ulong off = lay.attn_k + (ulong)k_idx * ((ulong)(DIM / 32) * 34ul);
                    k[k_idx] = dot_q8_row(weights_vram, off, norm_x, DIM);
                } else {
                    int v_idx = row - 2304;
                    ulong off = lay.attn_v + (ulong)v_idx * ((ulong)(DIM / 32) * 34ul);
                    v[v_idx] = dot_q8_row(weights_vram, off, norm_x, DIM);
                }
            }
            barrier(CLK_GLOBAL_MEM_FENCE | CLK_LOCAL_MEM_FENCE);

            // RoPE e KV-Cache
            if (tid < NUM_HEADS) {
                int h = tid;
                int q_off = h * HEAD_DIM;
                for (int i = 0; i < HEAD_DIM; i += 2) {
                    float freq = native_powr(10000.0f, -(float)i / (float)HEAD_DIM);
                    float theta = (float)cur_pos * freq;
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
                        float theta = (float)cur_pos * freq;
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
                    ulong k_dest = layer_k_base + ((ulong)cur_pos * kv_dim) + (ulong)k_off;
                    ulong v_dest = layer_v_base + ((ulong)cur_pos * kv_dim) + (ulong)k_off;

                    for (int i = 0; i < HEAD_DIM; i++) {
                        kv_cache[k_dest + (ulong)i] = k[k_off + i];
                        kv_cache[v_dest + (ulong)i] = v[k_off + i];
                    }
                }
            }
            barrier(CLK_GLOBAL_MEM_FENCE | CLK_LOCAL_MEM_FENCE);

            // Atenção GQA
            ulong kv_dim = (ulong)(NUM_KV_HEADS * HEAD_DIM);
            ulong layer_k_base = (ulong)l * 2ul * (ulong)MAX_CONTEXT * kv_dim;
            ulong layer_v_base = layer_k_base + ((ulong)MAX_CONTEXT * kv_dim);
            int num_positions = cur_pos + 1;

            for (int hq = 0; hq < NUM_HEADS; hq++) {
                int hkv = hq / 8;
                int q_off = hq * HEAD_DIM;
                int kv_head_off = hkv * HEAD_DIM;

                for (int pos_idx = tid; pos_idx < num_positions; pos_idx += 256) {
                    ulong past_k_off = layer_k_base + ((ulong)pos_idx * kv_dim) + (ulong)kv_head_off;
                    float dot = 0.0f;
                    for (int i = 0; i < HEAD_DIM; i++) {
                        dot += q[q_off + i] * kv_cache[past_k_off + (ulong)i];
                    }
                    s_scores[pos_idx] = dot * 0.125f;
                }
                barrier(CLK_LOCAL_MEM_FENCE);

                if (tid == 0) {
                    float m = -1e9f;
                    for (int pos_idx = 0; pos_idx < num_positions; pos_idx++) {
                        if (s_scores[pos_idx] > m) m = s_scores[pos_idx];
                    }
                    l_reduce[0] = m;
                }
                barrier(CLK_LOCAL_MEM_FENCE);

                float s_max = l_reduce[0];
                for (int pos_idx = tid; pos_idx < num_positions; pos_idx += 256) {
                    s_scores[pos_idx] = native_exp(s_scores[pos_idx] - s_max);
                }
                barrier(CLK_LOCAL_MEM_FENCE);

                if (tid == 0) {
                    float s = 0.0f;
                    for (int pos_idx = 0; pos_idx < num_positions; pos_idx++) s += s_scores[pos_idx];
                    l_reduce[0] = 1.0f / (s + 1e-6f);
                }
                barrier(CLK_LOCAL_MEM_FENCE);

                float inv_sum = l_reduce[0];
                for (int pos_idx = tid; pos_idx < num_positions; pos_idx += 256) {
                    s_scores[pos_idx] *= inv_sum;
                }
                barrier(CLK_LOCAL_MEM_FENCE);

                for (int d_idx = tid; d_idx < HEAD_DIM; d_idx += 256) {
                    float acc = 0.0f;
                    for (int pos_idx = 0; pos_idx < num_positions; pos_idx++) {
                        ulong past_v_off = layer_v_base + ((ulong)pos_idx * kv_dim) + (ulong)kv_head_off;
                        acc += s_scores[pos_idx] * kv_cache[past_v_off + (ulong)d_idx];
                    }
                    att_out[q_off + d_idx] = acc;
                }
                barrier(CLK_LOCAL_MEM_FENCE);
            }
            barrier(CLK_GLOBAL_MEM_FENCE | CLK_LOCAL_MEM_FENCE);

            // Attention Out Proj
            for (int r = tid; r < DIM; r += 256) {
                ulong off = lay.attn_out + (ulong)r * ((ulong)(DIM / 32) * 34ul);
                x_proj[r] = dot_q8_row(weights_vram, off, att_out, DIM);
            }
            barrier(CLK_GLOBAL_MEM_FENCE | CLK_LOCAL_MEM_FENCE);

            // Residual Add
            for (int i = tid; i < DIM; i += 256) x[i] += x_proj[i];
            barrier(CLK_GLOBAL_MEM_FENCE | CLK_LOCAL_MEM_FENCE);

            // FFN RMSNorm
            float ffn_sum = 0.0f;
            for (int i = tid; i < DIM; i += 256) ffn_sum += x[i] * x[i];
            l_reduce[tid] = ffn_sum;
            barrier(CLK_LOCAL_MEM_FENCE);
            for (int s = 128; s > 0; s >>= 1) {
                if (tid < s) l_reduce[tid] += l_reduce[tid + s];
                barrier(CLK_LOCAL_MEM_FENCE);
            }
            float ffn_scale = rsqrt((l_reduce[0] / (float)DIM) + 1e-5f);
            __global const float* w_ffn_norm = (__global const float*)(weights_vram + lay.ffn_norm);
            for (int i = tid; i < DIM; i += 256) norm_x[i] = x[i] * ffn_scale * w_ffn_norm[i];
            barrier(CLK_GLOBAL_MEM_FENCE | CLK_LOCAL_MEM_FENCE);

            // Fused Gate Up SwiGLU
            for (int r = tid; r < HIDDEN_DIM; r += 256) {
                ulong off_gate = lay.ffn_gate + (ulong)r * ((ulong)(DIM / 32) * 34ul);
                ulong off_up   = lay.ffn_up   + (ulong)r * ((ulong)(DIM / 32) * 34ul);
                float g_val = dot_q8_row(weights_vram, off_gate, norm_x, DIM);
                float u_val = dot_q8_row(weights_vram, off_up, norm_x, DIM);
                float sw = g_val / (1.0f + native_exp(-g_val));
                ffn_act[r] = sw * u_val;
            }
            barrier(CLK_GLOBAL_MEM_FENCE | CLK_LOCAL_MEM_FENCE);

            // FFN Down
            for (int r = tid; r < DIM; r += 256) {
                ulong off = lay.ffn_down + (ulong)r * ((ulong)(HIDDEN_DIM / 32) * 34ul);
                x_proj[r] = dot_q8_row(weights_vram, off, ffn_act, HIDDEN_DIM);
            }
            barrier(CLK_GLOBAL_MEM_FENCE | CLK_LOCAL_MEM_FENCE);

            // Residual Add
            for (int i = tid; i < DIM; i += 256) x[i] += x_proj[i];
            barrier(CLK_GLOBAL_MEM_FENCE | CLK_LOCAL_MEM_FENCE);
        }
    }
}
