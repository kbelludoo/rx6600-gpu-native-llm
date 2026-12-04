// OpenCL C 2.0 Kernels para GPU-LLM-011: Subgates R2 e R3 (Cadeia Real de 180 Operadores com clk_event_t)
// Alvo: AMD Radeon RX 6600 (Driver 3652.0)
// Compilado com -cl-std=CL2.0

#define DIM 2048
#define HIDDEN_DIM 5632
#define NUM_HEADS 32
#define NUM_KV_HEADS 4
#define HEAD_DIM 64
#define MAX_CONTEXT 512
#define VOCAB_SIZE 32000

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

inline float dot_q8_row(
    global const uchar* weights_vram,
    ulong row_offset,
    global const float* x,
    int in_dim
) {
    int blocks_per_row = in_dim / 32;
    global const uchar* row_ptr = weights_vram + row_offset;
    float row_sum = 0.0f;

    for (int b = 0; b < blocks_per_row; b++) {
        global const uchar* block_ptr = row_ptr + (ulong)b * 34ul;
        ushort d_raw = (ushort)block_ptr[0] | ((ushort)block_ptr[1] << 8);
        float d = half_to_float(d_raw);
        global const char* qs = (global const char*)(block_ptr + 2);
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
} LayerOffsetsStruct;

typedef struct {
    int current_token;
    int token_position;
    int max_tokens;
    int eos_token;
    int generation_finished;
    int total_engine_dispatches;
    int dispatches_attempted;
    int dispatches_enqueued;
    int dispatches_completed;
    int dispatches_failed;
    int last_error_code;
    int failed_stage;
} HardenedFullModelState;

// Macro auxiliar para enfileirar nó com clk_event_t e verificação fail-closed
#define ENQUEUE_OP_CHAIN(q_dev, ndr_obj, stage_code, block_expr) \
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
        } \
        if (rc != CLK_SUCCESS) { \
            state->dispatches_failed++; \
            state->last_error_code = rc; \
            state->failed_stage = stage_code; \
            if (has_prev_evt) release_event(prev_evt); \
            return; \
        } \
        state->dispatches_enqueued++; \
        prev_evt = next_evt; \
        has_prev_evt = true; \
    } while(0)

// Motor de 1 Token com 180 operadores explicitamente encadeados por clk_event_t
kernel void full_token_gpu_engine_r(
    global HardenedFullModelState* state,
    global float* x,
    global float* norm_x,
    global float* q,
    global float* k,
    global float* v,
    global float* kv_cache,
    global float* att_out,
    global float* x_proj,
    global float* ffn_act,
    global float* logits,
    global int* token_history,
    global const uchar* weights_vram,
    global const LayerOffsetsStruct* layers_offsets,
    ulong off_embd,
    ulong off_out_norm,
    ulong off_lm_head,
    global int* stage_markers,
    global int* completion_counter
) {
    if (get_global_id(0) == 0) {
        atomic_inc(&state->total_engine_dispatches);
        queue_t q_dev = get_default_queue();
        ndrange_t r_dim64 = ndrange_1D(DIM, 64);
        int pos = state->token_position;
        int tok = state->current_token;

        clk_event_t prev_evt;
        bool has_prev_evt = false;
        int op_seq = 0;

        // 1. Embedding (Op 0)
        ENQUEUE_OP_CHAIN(q_dev, r_dim64, op_seq,
            ^{ 
                int gid = get_global_id(0);
                if (gid < DIM) {
                    int block_idx = gid / 32;
                    int sub_idx   = gid % 32;
                    ulong row_bytes = (ulong)(DIM / 32) * 34ul;
                    ulong block_offset = off_embd + ((ulong)tok * row_bytes) + ((ulong)block_idx * 34ul);
                    global const uchar* bptr = weights_vram + block_offset;
                    ushort d_raw = (ushort)bptr[0] | ((ushort)bptr[1] << 8);
                    float d = half_to_float(d_raw);
                    global const char* qs = (global const char*)(bptr + 2);
                    x[gid] = (float)qs[sub_idx] * d;
                }
                if (gid == 0) {
                    int c = atomic_inc(completion_counter);
                    if (stage_markers != NULL && c < 256) stage_markers[c] = 1000;
                }
            });
        op_seq++;

        // 2. Loop das 22 Camadas (22 x 8 = 176 operadores)
        for (int l = 0; l < 22; l++) {
            ulong off_attn_norm = layers_offsets[l].attn_norm;
            ulong off_attn_q    = layers_offsets[l].attn_q;
            ulong off_attn_k    = layers_offsets[l].attn_k;
            ulong off_attn_v    = layers_offsets[l].attn_v;
            ulong off_attn_out  = layers_offsets[l].attn_out;
            ulong off_ffn_norm  = layers_offsets[l].ffn_norm;
            ulong off_ffn_gate  = layers_offsets[l].ffn_gate;
            ulong off_ffn_up    = layers_offsets[l].ffn_up;
            ulong off_ffn_down  = layers_offsets[l].ffn_down;

            // 2.1 RMSNorm Attn
            ENQUEUE_OP_CHAIN(q_dev, r_dim64, op_seq,
                ^{ 
                    int gid = get_global_id(0);
                    if (gid < DIM) {
                        global const float* w = (global const float*)(weights_vram + off_attn_norm);
                        float sum_sq = 0.0f;
                        for (int i = 0; i < DIM; i++) sum_sq += x[i] * x[i];
                        float scale = rsqrt((sum_sq / (float)DIM) + 1e-5f);
                        norm_x[gid] = x[gid] * scale * w[gid];
                    }
                    if (gid == 0) {
                        int c = atomic_inc(completion_counter);
                        if (stage_markers != NULL && c < 256) stage_markers[c] = 2000 + l * 10 + 1;
                    }
                });
            op_seq++;

            // 2.2 QKV MatMul Fused
            ENQUEUE_OP_CHAIN(q_dev, ndrange_1D(2560, 256), op_seq,
                ^{ 
                    int gid = get_global_id(0);
                    if (gid < 2048) {
                        ulong row_bytes = (ulong)(DIM / 32) * 34ul;
                        ulong off = off_attn_q + (ulong)gid * row_bytes;
                        q[gid] = dot_q8_row(weights_vram, off, norm_x, DIM);
                    } else if (gid < 2048 + 256) {
                        int k_idx = gid - 2048;
                        ulong row_bytes = (ulong)(DIM / 32) * 34ul;
                        ulong off = off_attn_k + (ulong)k_idx * row_bytes;
                        k[k_idx] = dot_q8_row(weights_vram, off, norm_x, DIM);
                    } else if (gid < 2560) {
                        int v_idx = gid - 2304;
                        ulong row_bytes = (ulong)(DIM / 32) * 34ul;
                        ulong off = off_attn_v + (ulong)v_idx * row_bytes;
                        v[v_idx] = dot_q8_row(weights_vram, off, norm_x, DIM);
                    }
                    if (gid == 0) {
                        int c = atomic_inc(completion_counter);
                        if (stage_markers != NULL && c < 256) stage_markers[c] = 2000 + l * 10 + 2;
                    }
                });
            op_seq++;

            // 2.3 RoPE
            ENQUEUE_OP_CHAIN(q_dev, ndrange_1D(32, 32), op_seq,
                ^{ 
                    int i = get_global_id(0);
                    if (i < 32) {
                        float freq = 1.0f / pow(10000.0f, (float)(i * 2) / 64.0f);
                        float theta = (float)pos * freq;
                        float cos_val = cos(theta);
                        float sin_val = sin(theta);

                        for (int h = 0; h < 32; h++) {
                            int base_q = h * 64 + i;
                            float q0 = q[base_q];
                            float q1 = q[base_q + 32];
                            q[base_q]      = q0 * cos_val - q1 * sin_val;
                            q[base_q + 32] = q0 * sin_val + q1 * cos_val;
                        }
                        for (int kv = 0; kv < 4; kv++) {
                            int base_k = kv * 64 + i;
                            float k0 = k[base_k];
                            float k1 = k[base_k + 32];
                            float k_rot0 = k0 * cos_val - k1 * sin_val;
                            float k_rot1 = k0 * sin_val + k1 * cos_val;
                            k[base_k]      = k_rot0;
                            k[base_k + 32] = k_rot1;

                            ulong cache_base = ((ulong)l * 2ul * 4ul * 512ul * 64ul) + ((ulong)kv * 512ul * 64ul) + ((ulong)pos * 64ul);
                            kv_cache[cache_base + (ulong)i]        = k_rot0;
                            kv_cache[cache_base + (ulong)(i + 32)] = k_rot1;

                            ulong v_cache_base = cache_base + (4ul * 512ul * 64ul);
                            kv_cache[v_cache_base + (ulong)i]        = v[base_k];
                            kv_cache[v_cache_base + (ulong)(i + 32)] = v[base_k + 32];
                        }
                    }
                    if (i == 0) {
                        int c = atomic_inc(completion_counter);
                        if (stage_markers != NULL && c < 256) stage_markers[c] = 2000 + l * 10 + 3;
                    }
                });
            op_seq++;

            // 2.4 GQA Attention
            ENQUEUE_OP_CHAIN(q_dev, ndrange_1D(32 * 32, 32), op_seq,
                ^{ 
                    int gid = get_global_id(0);
                    int h = gid / 32;
                    int tid = gid % 32;
                    if (h < 32) {
                        int kv_h = h / 8;
                        float scale = 0.125f;
                        float scores[512];
                        float max_score = -1e30f;

                        for (int t = 0; t <= pos; t++) {
                            ulong k_cache_off = ((ulong)l * 2ul * 4ul * 512ul * 64ul) + ((ulong)kv_h * 512ul * 64ul) + ((ulong)t * 64ul);
                            float dot = 0.0f;
                            for (int d = 0; d < 64; d++) dot += q[h * 64 + d] * kv_cache[k_cache_off + (ulong)d];
                            float score = dot * scale;
                            scores[t] = score;
                            if (score > max_score) max_score = score;
                        }

                        float sum_exp = 0.0f;
                        for (int t = 0; t <= pos; t++) {
                            float exp_score = exp(scores[t] - max_score);
                            scores[t] = exp_score;
                            sum_exp += exp_score;
                        }
                        float inv_sum = 1.0f / sum_exp;
                        for (int t = 0; t <= pos; t++) scores[t] *= inv_sum;

                        for (int d_sub = 0; d_sub < 2; d_sub++) {
                            int d = tid * 2 + d_sub;
                            float weighted_val = 0.0f;
                            ulong v_cache_off = ((ulong)l * 2ul * 4ul * 512ul * 64ul) + (4ul * 512ul * 64ul) + ((ulong)kv_h * 512ul * 64ul);
                            for (int t = 0; t <= pos; t++) {
                                weighted_val += scores[t] * kv_cache[v_cache_off + ((ulong)t * 64ul) + (ulong)d];
                            }
                            att_out[h * 64 + d] = weighted_val;
                        }
                    }
                    if (gid == 0) {
                        int c = atomic_inc(completion_counter);
                        if (stage_markers != NULL && c < 256) stage_markers[c] = 2000 + l * 10 + 4;
                    }
                });
            op_seq++;

            // 2.5 Attn Out Projection + Residual Add (Passo E)
            ENQUEUE_OP_CHAIN(q_dev, r_dim64, op_seq,
                ^{ 
                    int gid = get_global_id(0);
                    if (gid < DIM) {
                        ulong row_bytes = (ulong)(DIM / 32) * 34ul;
                        ulong off = off_attn_out + (ulong)gid * row_bytes;
                        float proj = dot_q8_row(weights_vram, off, att_out, DIM);
                        x_proj[gid] = proj;
                        x[gid] += proj;
                    }
                    if (gid == 0) {
                        int c = atomic_inc(completion_counter);
                        if (stage_markers != NULL && c < 256) stage_markers[c] = 2000 + l * 10 + 5;
                    }
                });
            op_seq++;

            // 2.6 RMSNorm FFN (Passo F)
            ENQUEUE_OP_CHAIN(q_dev, r_dim64, op_seq,
                ^{ 
                    int gid = get_global_id(0);
                    if (gid < DIM) {
                        global const float* w = (global const float*)(weights_vram + off_ffn_norm);
                        float sum_sq = 0.0f;
                        for (int i = 0; i < DIM; i++) sum_sq += x[i] * x[i];
                        float scale = rsqrt((sum_sq / (float)DIM) + 1e-5f);
                        norm_x[gid] = x[gid] * scale * w[gid];
                    }
                    if (gid == 0) {
                        int c = atomic_inc(completion_counter);
                        if (stage_markers != NULL && c < 256) stage_markers[c] = 2000 + l * 10 + 6;
                    }
                });
            op_seq++;

            // 2.7 FFN SwiGLU Fused (Passo G)
            ENQUEUE_OP_CHAIN(q_dev, ndrange_1D(HIDDEN_DIM, 256), op_seq,
                ^{ 
                    int gid = get_global_id(0);
                    if (gid < HIDDEN_DIM) {
                        ulong row_bytes = (ulong)(DIM / 32) * 34ul;
                        ulong off_g = off_ffn_gate + (ulong)gid * row_bytes;
                        ulong off_u = off_ffn_up   + (ulong)gid * row_bytes;
                        float g_val = dot_q8_row(weights_vram, off_g, norm_x, DIM);
                        float u_val = dot_q8_row(weights_vram, off_u, norm_x, DIM);
                        float silu_g = g_val / (1.0f + native_exp(-g_val));
                        ffn_act[gid] = silu_g * u_val;
                    }
                    if (gid == 0) {
                        int c = atomic_inc(completion_counter);
                        if (stage_markers != NULL && c < 256) stage_markers[c] = 2000 + l * 10 + 7;
                    }
                });
            op_seq++;

            // 2.8 FFN Down Projection + Residual Add 2 (Passo H)
            ENQUEUE_OP_CHAIN(q_dev, r_dim64, op_seq,
                ^{ 
                    int gid = get_global_id(0);
                    if (gid < DIM) {
                        ulong row_bytes = (ulong)(HIDDEN_DIM / 32) * 34ul;
                        ulong off = off_ffn_down + (ulong)gid * row_bytes;
                        float proj = dot_q8_row(weights_vram, off, ffn_act, HIDDEN_DIM);
                        x_proj[gid] = proj;
                        x[gid] += proj;
                    }
                    if (gid == 0) {
                        int c = atomic_inc(completion_counter);
                        if (stage_markers != NULL && c < 256) stage_markers[c] = 2000 + l * 10 + 8;
                    }
                });
            op_seq++;
        }

        // 3. Final RMSNorm (Op 177)
        ENQUEUE_OP_CHAIN(q_dev, r_dim64, op_seq,
            ^{ 
                int gid = get_global_id(0);
                if (gid < DIM) {
                    global const float* w = (global const float*)(weights_vram + off_out_norm);
                    float sum_sq = 0.0f;
                    for (int i = 0; i < DIM; i++) sum_sq += x[i] * x[i];
                    float scale = rsqrt((sum_sq / (float)DIM) + 1e-5f);
                    norm_x[gid] = x[gid] * scale * w[gid];
                }
                if (gid == 0) {
                    int c = atomic_inc(completion_counter);
                    if (stage_markers != NULL && c < 256) stage_markers[c] = 3001;
                }
            });
        op_seq++;

        // 4. LM Head MatMul (Op 178)
        ENQUEUE_OP_CHAIN(q_dev, ndrange_1D(VOCAB_SIZE, 64), op_seq,
            ^{ 
                int gid = get_global_id(0);
                if (gid < VOCAB_SIZE) {
                    ulong row_bytes = (ulong)(DIM / 32) * 34ul;
                    ulong off = off_lm_head + (ulong)gid * row_bytes;
                    logits[gid] = dot_q8_row(weights_vram, off, norm_x, DIM);
                }
                if (gid == 0) {
                    int c = atomic_inc(completion_counter);
                    if (stage_markers != NULL && c < 256) stage_markers[c] = 3002;
                }
            });
        op_seq++;

        // 5. ArgMax (Op 179)
        ENQUEUE_OP_CHAIN(q_dev, ndrange_1D(256, 256), op_seq,
            ^{ 
                int tid = get_local_id(0);
                local float l_max_vals[256];
                local int   l_max_idxs[256];

                float max_val = -1e30f;
                int max_idx = 0;
                for (int i = tid; i < VOCAB_SIZE; i += 256) {
                    float val = logits[i];
                    if (val > max_val) {
                        max_val = val;
                        max_idx = i;
                    }
                }
                l_max_vals[tid] = max_val;
                l_max_idxs[tid] = max_idx;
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
                    int next_token = l_max_idxs[0];
                    token_history[pos] = next_token;
                    state->current_token = next_token;
                    state->token_position++;
                    if (next_token == state->eos_token || state->token_position >= state->max_tokens) {
                        state->generation_finished = 1;
                    }
                    int c = atomic_inc(completion_counter);
                    if (stage_markers != NULL && c < 256) stage_markers[c] = 3003;
                }
            });
        op_seq++;

        if (has_prev_evt) {
            release_event(prev_evt);
        }
    }
}

// Kernel Pai Start disparado pela CPU
kernel void parent_full_generation_hardened(
    global HardenedFullModelState* state,
    global float* x,
    global float* norm_x,
    global float* q,
    global float* k,
    global float* v,
    global float* kv_cache,
    global float* att_out,
    global float* x_proj,
    global float* ffn_act,
    global float* logits,
    global int* token_history,
    global const uchar* weights_vram,
    global const LayerOffsetsStruct* layers_offsets,
    ulong off_embd,
    ulong off_out_norm,
    ulong off_lm_head,
    global int* stage_markers,
    global int* completion_counter
) {
    if (get_global_id(0) == 0) {
        atomic_inc(&state->total_engine_dispatches);
        queue_t q_dev = get_default_queue();
        int err = enqueue_kernel(q_dev, CLK_ENQUEUE_FLAGS_WAIT_KERNEL, ndrange_1D(1, 1),
            ^{ full_token_gpu_engine_r(state, x, norm_x, q, k, v, kv_cache, att_out, x_proj, ffn_act, logits, token_history, weights_vram, layers_offsets, off_embd, off_out_norm, off_lm_head, stage_markers, completion_counter); });
        state->last_error_code = err;
        if (err == CLK_SUCCESS) {
            atomic_inc(&state->total_engine_dispatches);
        }
    }
}
