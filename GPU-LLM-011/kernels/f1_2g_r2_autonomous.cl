// OpenCL C 2.0 Kernels para GPU-LLM-011: Subgate F1.2G-R2
// GPU Autonomous Autoregressive Controller (1 CPU Launch, 180 clk_event_t ops/token, Real EOS Halt)
// Arquitetura Multi-Stage Pipeline (<=5 sitios enqueue_kernel por kernel, sem double-release)
// Alvo: AMD Radeon RX 6600 (RDNA2 gfx1032, OpenCL C 2.0)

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
} AutonomousGpuStateR2;

// ==============================================================================
// OPERADORES FOLHA INDEPENDENTES
// ==============================================================================

kernel void op_embed_r2(
    global const AutonomousGpuStateR2* state,
    global float* x,
    global const uchar* weights_vram,
    ulong off_embd,
    global int* stage_markers,
    global int* completion_counter
) {
    int gid = get_global_id(0);
    if (gid < DIM) {
        int tok = state->current_token;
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
}

kernel void op_rmsnorm_r2(
    global float* norm_x,
    global const float* x,
    global const uchar* weights_vram,
    ulong weight_off,
    global int* stage_markers,
    global int* completion_counter,
    int marker_id
) {
    int gid = get_global_id(0);
    if (gid < DIM) {
        global const float* w = (global const float*)(weights_vram + weight_off);
        float sum_sq = 0.0f;
        for (int i = 0; i < DIM; i++) sum_sq += x[i] * x[i];
        float scale = rsqrt((sum_sq / (float)DIM) + 1e-5f);
        norm_x[gid] = x[gid] * scale * w[gid];
    }
    if (gid == 0) {
        int c = atomic_inc(completion_counter);
        if (stage_markers != NULL && c < 256) stage_markers[c] = marker_id;
    }
}

kernel void op_qkv_r2(
    global float* q,
    global float* k,
    global float* v,
    global const float* norm_x,
    global const uchar* weights_vram,
    global const LayerOffsetsStruct* layer_off,
    global int* stage_markers,
    global int* completion_counter,
    int marker_id
) {
    int gid = get_global_id(0);
    if (gid < 2560) {
        ulong row_bytes = (ulong)(DIM / 32) * 34ul;
        ulong off;
        if (gid < 2048) {
            off = layer_off->attn_q + (ulong)gid * row_bytes;
        } else if (gid < 2304) {
            off = layer_off->attn_k + (ulong)(gid - 2048) * row_bytes;
        } else {
            off = layer_off->attn_v + (ulong)(gid - 2304) * row_bytes;
        }
        float val = dot_q8_row(weights_vram, off, norm_x, DIM);
        if (gid < 2048) {
            q[gid] = val;
        } else if (gid < 2304) {
            k[gid - 2048] = val;
        } else {
            v[gid - 2304] = val;
        }
    }
    if (gid == 0) {
        int c = atomic_inc(completion_counter);
        if (stage_markers != NULL && c < 256) stage_markers[c] = marker_id;
    }
}

kernel void op_rope_r2(
    global const AutonomousGpuStateR2* state,
    global float* q,
    global float* k,
    global const float* v,
    global float* kv_cache,
    int l,
    global int* stage_markers,
    global int* completion_counter,
    int marker_id
) {
    int h = get_global_id(0);
    int current_pos = state->token_position;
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
    if (h == 0) {
        int c = atomic_inc(completion_counter);
        if (stage_markers != NULL && c < 256) stage_markers[c] = marker_id;
    }
}

kernel void op_attn_r2(
    global const AutonomousGpuStateR2* state,
    global float* att_out,
    global const float* q,
    global const float* kv_cache,
    int l,
    global int* stage_markers,
    global int* completion_counter,
    int marker_id
) {
    int hq = get_group_id(0);
    int tid = get_local_id(0);
    int gid = get_global_id(0);
    int current_pos = state->token_position;

    local float s_scores[MAX_CONTEXT];
    local float s_max;
    local float s_sum_exp;
    local float l_max[32];
    local float l_sum[32];

    if (hq < NUM_HEADS) {
        int hkv = hq / 8;
        int q_off = hq * HEAD_DIM;
        int kv_head_off = hkv * HEAD_DIM;

        ulong kv_dim = (ulong)(NUM_KV_HEADS * HEAD_DIM);
        ulong layer_k_base = (ulong)l * 2ul * (ulong)MAX_CONTEXT * kv_dim;
        ulong layer_v_base = layer_k_base + ((ulong)MAX_CONTEXT * kv_dim);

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
            s_scores[p] = dot * 0.125f;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        float my_max = -1e9f;
        for (int p = tid; p < num_positions; p += 32) {
            if (s_scores[p] > my_max) my_max = s_scores[p];
        }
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
    if (gid == 0) {
        int c = atomic_inc(completion_counter);
        if (stage_markers != NULL && c < 256) stage_markers[c] = marker_id;
    }
}

kernel void op_matmul_res_r2(
    global float* x,
    global float* x_proj,
    global const float* in_buf,
    global const uchar* weights_vram,
    ulong weight_off,
    int in_dim,
    global int* stage_markers,
    global int* completion_counter,
    int marker_id
) {
    int gid = get_global_id(0);
    if (gid < DIM) {
        ulong row_bytes = (ulong)(in_dim / 32) * 34ul;
        ulong off = weight_off + (ulong)gid * row_bytes;
        float proj = dot_q8_row(weights_vram, off, in_buf, in_dim);
        x_proj[gid] = proj;
        x[gid] += proj;
    }
    if (gid == 0) {
        int c = atomic_inc(completion_counter);
        if (stage_markers != NULL && c < 256) stage_markers[c] = marker_id;
    }
}

kernel void op_ffn_swiglu_r2(
    global float* ffn_act,
    global const float* norm_x,
    global const uchar* weights_vram,
    ulong off_gate,
    ulong off_up,
    global int* stage_markers,
    global int* completion_counter,
    int marker_id
) {
    int gid = get_global_id(0);
    if (gid < HIDDEN_DIM) {
        ulong row_bytes = (ulong)(DIM / 32) * 34ul;
        ulong off_g = off_gate + (ulong)gid * row_bytes;
        ulong off_u = off_up   + (ulong)gid * row_bytes;
        float g_val = dot_q8_row(weights_vram, off_g, norm_x, DIM);
        float u_val = dot_q8_row(weights_vram, off_u, norm_x, DIM);
        float silu_g = g_val / (1.0f + native_exp(-g_val));
        ffn_act[gid] = silu_g * u_val;
    }
    if (gid == 0) {
        int c = atomic_inc(completion_counter);
        if (stage_markers != NULL && c < 256) stage_markers[c] = marker_id;
    }
}

kernel void op_lm_head_r2(
    global float* logits,
    global const float* norm_x,
    global const uchar* weights_vram,
    ulong off_lm_head,
    global int* stage_markers,
    global int* completion_counter
) {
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
}

// ==============================================================================
// PIPELINE MULTI-STAGE AUTONOMO (<=5 sitios de enqueue_kernel por kernel)
// ==============================================================================

#define R2_ARGS \
    global AutonomousGpuStateR2* state, \
    global float* x, \
    global float* norm_x, \
    global float* q, \
    global float* k, \
    global float* v, \
    global float* kv_cache, \
    global float* att_out, \
    global float* x_proj, \
    global float* ffn_act, \
    global float* logits, \
    global int* token_history, \
    global const uchar* weights_vram, \
    global const LayerOffsetsStruct* layers_offsets, \
    ulong off_embd, \
    ulong off_out_norm, \
    ulong off_lm_head, \
    global int* stage_markers, \
    global int* completion_counter

#define PASS_R2_ARGS \
    state, x, norm_x, q, k, v, kv_cache, att_out, x_proj, ffn_act, logits, token_history, weights_vram, layers_offsets, off_embd, off_out_norm, off_lm_head, stage_markers, completion_counter

kernel void gpu_autonomous_generation_controller_r2(R2_ARGS);
kernel void stage_attn1_r2(R2_ARGS, int l);
kernel void stage_attn2_r2(R2_ARGS, int l);
kernel void stage_ffn_r2(R2_ARGS, int l);
kernel void stage_head_r2(R2_ARGS);

#define ENQUEUE_OP_CHAIN_R2(q_dev, ndr_obj, stage_code, block_expr) \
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

#define ENQUEUE_NEXT_STAGE_R2(q_dev, stage_code, block_expr) \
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

kernel void stage_attn1_r2(R2_ARGS, int l) {
    if (get_global_id(0) == 0) {
        queue_t q_dev = get_default_queue();
        ndrange_t r_dim64 = ndrange_1D(DIM, 64);
        clk_event_t prev_evt;
        bool has_prev_evt = false;
        global const LayerOffsetsStruct* l_ptr = &layers_offsets[l];
        ulong off_attn_norm = l_ptr->attn_norm;
        int op_base = 1 + l * 8;

        ENQUEUE_OP_CHAIN_R2(q_dev, r_dim64, op_base,
            ^{ op_rmsnorm_r2(norm_x, x, weights_vram, off_attn_norm, stage_markers, completion_counter, 2000 + l * 10 + 1); });

        ENQUEUE_OP_CHAIN_R2(q_dev, ndrange_1D(2560, 64), op_base + 1,
            ^{ op_qkv_r2(q, k, v, norm_x, weights_vram, l_ptr, stage_markers, completion_counter, 2000 + l * 10 + 2); });

        ENQUEUE_OP_CHAIN_R2(q_dev, ndrange_1D(32, 32), op_base + 2,
            ^{ op_rope_r2(state, q, k, v, kv_cache, l, stage_markers, completion_counter, 2000 + l * 10 + 3); });

        ENQUEUE_NEXT_STAGE_R2(q_dev, 8100 + l,
            ^{ stage_attn2_r2(PASS_R2_ARGS, l); });
    }
}

kernel void stage_attn2_r2(R2_ARGS, int l) {
    if (get_global_id(0) == 0) {
        queue_t q_dev = get_default_queue();
        ndrange_t r_dim64 = ndrange_1D(DIM, 64);
        clk_event_t prev_evt;
        bool has_prev_evt = false;
        ulong off_attn_out = layers_offsets[l].attn_out;
        int op_base = 1 + l * 8;

        ENQUEUE_OP_CHAIN_R2(q_dev, ndrange_1D(32 * 32, 32), op_base + 3,
            ^{ op_attn_r2(state, att_out, q, kv_cache, l, stage_markers, completion_counter, 2000 + l * 10 + 4); });

        ENQUEUE_OP_CHAIN_R2(q_dev, r_dim64, op_base + 4,
            ^{ op_matmul_res_r2(x, x_proj, att_out, weights_vram, off_attn_out, DIM, stage_markers, completion_counter, 2000 + l * 10 + 5); });

        ENQUEUE_NEXT_STAGE_R2(q_dev, 8200 + l,
            ^{ stage_ffn_r2(PASS_R2_ARGS, l); });
    }
}

kernel void stage_ffn_r2(R2_ARGS, int l) {
    if (get_global_id(0) == 0) {
        queue_t q_dev = get_default_queue();
        ndrange_t r_dim64 = ndrange_1D(DIM, 64);
        clk_event_t prev_evt;
        bool has_prev_evt = false;
        ulong off_ffn_norm = layers_offsets[l].ffn_norm;
        ulong off_ffn_gate = layers_offsets[l].ffn_gate;
        ulong off_ffn_up   = layers_offsets[l].ffn_up;
        ulong off_ffn_down = layers_offsets[l].ffn_down;
        int op_base = 1 + l * 8;

        ENQUEUE_OP_CHAIN_R2(q_dev, r_dim64, op_base + 5,
            ^{ op_rmsnorm_r2(norm_x, x, weights_vram, off_ffn_norm, stage_markers, completion_counter, 2000 + l * 10 + 6); });

        ENQUEUE_OP_CHAIN_R2(q_dev, ndrange_1D(HIDDEN_DIM, 256), op_base + 6,
            ^{ op_ffn_swiglu_r2(ffn_act, norm_x, weights_vram, off_ffn_gate, off_ffn_up, stage_markers, completion_counter, 2000 + l * 10 + 7); });

        ENQUEUE_OP_CHAIN_R2(q_dev, r_dim64, op_base + 7,
            ^{ op_matmul_res_r2(x, x_proj, ffn_act, weights_vram, off_ffn_down, HIDDEN_DIM, stage_markers, completion_counter, 2000 + l * 10 + 8); });

        if (l < 21) {
            int next_l = l + 1;
            ENQUEUE_NEXT_STAGE_R2(q_dev, 8300 + l,
                ^{ stage_attn1_r2(PASS_R2_ARGS, next_l); });
        } else {
            ENQUEUE_NEXT_STAGE_R2(q_dev, 8400,
                ^{ stage_head_r2(PASS_R2_ARGS); });
        }
    }
}

kernel void stage_head_r2(R2_ARGS) {
    if (get_global_id(0) == 0) {
        queue_t q_dev = get_default_queue();
        ndrange_t r_dim64 = ndrange_1D(DIM, 64);
        clk_event_t prev_evt;
        bool has_prev_evt = false;

        // Op 177: Output RMSNorm
        ENQUEUE_OP_CHAIN_R2(q_dev, r_dim64, 177,
            ^{ op_rmsnorm_r2(norm_x, x, weights_vram, off_out_norm, stage_markers, completion_counter, 3001); });

        // Op 178: LM Head MatMul
        ENQUEUE_OP_CHAIN_R2(q_dev, ndrange_1D(VOCAB_SIZE, 64), 178,
            ^{ op_lm_head_r2(logits, norm_x, weights_vram, off_lm_head, stage_markers, completion_counter); });

        // Op 179: ArgMax e Decisao de Proximo Token
        ENQUEUE_OP_CHAIN_R2(q_dev, ndrange_1D(256, 256), 179,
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
                    int pos = state->token_position;
                    int next_token = l_max_idxs[0];
                    token_history[pos] = next_token;
                    state->current_token = next_token;
                    state->token_position = pos + 1;
                    if (next_token == state->eos_token || state->token_position >= state->max_tokens) {
                        state->generation_finished = 1;
                    }
                    int c = atomic_inc(completion_counter);
                    if (stage_markers != NULL && c < 256) stage_markers[c] = 3003;
                }
            });

        // Proximo token autonomo na GPU
        ENQUEUE_NEXT_STAGE_R2(q_dev, 9001,
            ^{ gpu_autonomous_generation_controller_r2(PASS_R2_ARGS); });
    }
}

// Controlador Autonomo de Geracao na GPU disparado EXATAMENTE 1 VEZ pela CPU
kernel void gpu_autonomous_generation_controller_r2(R2_ARGS) {
    if (get_global_id(0) == 0) {
        if (state->generation_finished != 0 || state->token_position >= state->max_tokens) {
            return;
        }
        atomic_inc(&state->total_engine_dispatches);
        queue_t q_dev = get_default_queue();
        ndrange_t r_dim64 = ndrange_1D(DIM, 64);
        clk_event_t prev_evt;
        bool has_prev_evt = false;

        // Op 0: Embedding
        ENQUEUE_OP_CHAIN_R2(q_dev, r_dim64, 0,
            ^{ op_embed_r2(state, x, weights_vram, off_embd, stage_markers, completion_counter); });

        // Inicia Camada 0 na GPU
        ENQUEUE_NEXT_STAGE_R2(q_dev, 8000,
            ^{ stage_attn1_r2(PASS_R2_ARGS, 0); });
    }
}
