// OpenCL C 2.0 Kernels para F1.2F: Camada 0 Completa via Device-Side Enqueue
// Alvo: AMD Radeon RX 6600 (Driver 3652.0)
// Compilado com -cl-std=CL2.0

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

// Struct com offsets da Camada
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

// Controlador GPU que orquestra uma CAMADA COMPLETA (8 passos sequenciais)
kernel void parent_layer_complete_start(
    global float* x,
    global float* norm_x,
    global float* q,
    global float* k,
    global float* v,
    global float* kv_cache,
    global float* att_out,
    global float* x_proj,
    global float* ffn_act,
    global const uchar* weights_vram,
    global const LayerOffsetsStruct* offsets,
    int layer_idx,
    int current_pos,
    global int* status_out
) {
    if (get_global_id(0) == 0) {
        queue_t q_dev = get_default_queue();

        // PASSO 1: Attention RMSNorm (dim -> norm_x)
        ndrange_t r_dim64 = ndrange_1D(DIM, 64);
        ulong off_attn_norm = offsets->attn_norm;
        int err1 = enqueue_kernel(q_dev, CLK_ENQUEUE_FLAGS_WAIT_KERNEL, r_dim64,
            ^{ 
                int gid = get_global_id(0);
                if (gid < DIM) {
                    global const float* w = (global const float*)(weights_vram + off_attn_norm);
                    float sum_sq = 0.0f;
                    for (int i = 0; i < DIM; i++) sum_sq += x[i] * x[i];
                    float scale = rsqrt((sum_sq / (float)DIM) + 1e-5f);
                    norm_x[gid] = x[gid] * scale * w[gid];
                }
            });
        status_out[0] = err1;
        if (err1 != CLK_SUCCESS) return;

        // PASSO 2: QKV Fused MatMul (norm_x -> q, k, v)
        ndrange_t r_qkv = ndrange_1D(2560, 256);
        ulong off_q = offsets->attn_q;
        ulong off_k = offsets->attn_k;
        ulong off_v = offsets->attn_v;
        int err2 = enqueue_kernel(q_dev, CLK_ENQUEUE_FLAGS_WAIT_KERNEL, r_qkv,
            ^{ 
                int gid = get_global_id(0);
                if (gid >= 2560) return;
                ulong row_bytes = (ulong)(DIM / 32) * 34ul;
                if (gid < 2048) {
                    ulong off = off_q + (ulong)gid * row_bytes;
                    q[gid] = dot_q8_row(weights_vram, off, norm_x, DIM);
                } else if (gid < 2304) {
                    int k_idx = gid - 2048;
                    ulong off = off_k + (ulong)k_idx * row_bytes;
                    k[k_idx] = dot_q8_row(weights_vram, off, norm_x, DIM);
                } else {
                    int v_idx = gid - 2304;
                    ulong off = off_v + (ulong)v_idx * row_bytes;
                    v[v_idx] = dot_q8_row(weights_vram, off, norm_x, DIM);
                }
            });
        status_out[1] = err2;
        if (err2 != CLK_SUCCESS) return;

        // PASSO 3: RoPE + Atualizacao KV-Cache
        ndrange_t r_rope = ndrange_1D(NUM_HEADS, NUM_HEADS);
        int err3 = enqueue_kernel(q_dev, CLK_ENQUEUE_FLAGS_WAIT_KERNEL, r_rope,
            ^{ 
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
            });
        status_out[2] = err3;
        if (err3 != CLK_SUCCESS) return;

        // PASSO 4: GQA Attention com Softmax em LDS
        ndrange_t r_attn = ndrange_1D(32 * 32, 32);
        int err4 = enqueue_kernel(q_dev, CLK_ENQUEUE_FLAGS_WAIT_KERNEL, r_attn,
            ^{ 
                int hq = get_group_id(0);
                int tid = get_local_id(0);
                if (hq >= NUM_HEADS) return;

                int hkv = hq / 8;
                int q_off = hq * HEAD_DIM;
                int kv_head_off = hkv * HEAD_DIM;

                ulong kv_dim = (ulong)(NUM_KV_HEADS * HEAD_DIM);
                ulong layer_k_base = (ulong)layer_idx * 2ul * (ulong)MAX_CONTEXT * kv_dim;
                ulong layer_v_base = layer_k_base + ((ulong)MAX_CONTEXT * kv_dim);

                local float s_scores[MAX_CONTEXT];
                local float s_max;
                local float s_sum_exp;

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
                local float l_max[32];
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
                local float l_sum[32];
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
            });
        status_out[3] = err4;
        if (err4 != CLK_SUCCESS) return;

        // PASSO 5: Output Projection + Residual Add (att_out -> x_proj, x += x_proj)
        ulong off_attn_out = offsets->attn_out;
        int err5 = enqueue_kernel(q_dev, CLK_ENQUEUE_FLAGS_WAIT_KERNEL, r_dim64,
            ^{ 
                int gid = get_global_id(0);
                if (gid < DIM) {
                    ulong row_bytes = (ulong)(DIM / 32) * 34ul;
                    ulong off = off_attn_out + (ulong)gid * row_bytes;
                    float proj = dot_q8_row(weights_vram, off, att_out, DIM);
                    x_proj[gid] = proj;
                    x[gid] += proj; // Residual Add imediato
                }
            });
        status_out[4] = err5;
        if (err5 != CLK_SUCCESS) return;

        // PASSO 6: FFN RMSNorm (x -> norm_x)
        ulong off_ffn_norm = offsets->ffn_norm;
        int err6 = enqueue_kernel(q_dev, CLK_ENQUEUE_FLAGS_WAIT_KERNEL, r_dim64,
            ^{ 
                int gid = get_global_id(0);
                if (gid < DIM) {
                    global const float* w = (global const float*)(weights_vram + off_ffn_norm);
                    float sum_sq = 0.0f;
                    for (int i = 0; i < DIM; i++) sum_sq += x[i] * x[i];
                    float scale = rsqrt((sum_sq / (float)DIM) + 1e-5f);
                    norm_x[gid] = x[gid] * scale * w[gid];
                }
            });
        status_out[5] = err6;
        if (err6 != CLK_SUCCESS) return;

        // PASSO 7: SwiGLU Fused (norm_x -> ffn_act)
        ndrange_t r_ffn = ndrange_1D(HIDDEN_DIM, 256);
        ulong off_ffn_gate = offsets->ffn_gate;
        ulong off_ffn_up   = offsets->ffn_up;
        int err7 = enqueue_kernel(q_dev, CLK_ENQUEUE_FLAGS_WAIT_KERNEL, r_ffn,
            ^{ 
                int row = get_global_id(0);
                if (row < HIDDEN_DIM) {
                    ulong row_bytes = (ulong)(DIM / 32) * 34ul;
                    ulong off_g = off_ffn_gate + (ulong)row * row_bytes;
                    float g_val = dot_q8_row(weights_vram, off_g, norm_x, DIM);
                    float sw = g_val / (1.0f + native_exp(-g_val));

                    ulong off_u = off_ffn_up + (ulong)row * row_bytes;
                    float u_val = dot_q8_row(weights_vram, off_u, norm_x, DIM);

                    ffn_act[row] = sw * u_val;
                }
            });
        status_out[6] = err7;
        if (err7 != CLK_SUCCESS) return;

        // PASSO 8: FFN Down Projection + Residual Add (ffn_act -> x_proj, x += x_proj)
        ulong off_ffn_down = offsets->ffn_down;
        int err8 = enqueue_kernel(q_dev, CLK_ENQUEUE_FLAGS_WAIT_KERNEL, r_dim64,
            ^{ 
                int gid = get_global_id(0);
                if (gid < DIM) {
                    ulong row_bytes = (ulong)(HIDDEN_DIM / 32) * 34ul;
                    ulong off = off_ffn_down + (ulong)gid * row_bytes;
                    float proj = dot_q8_row(weights_vram, off, ffn_act, HIDDEN_DIM);
                    x_proj[gid] = proj;
                    x[gid] += proj; // Residual Add final da camada
                }
            });
        status_out[7] = err8;
    }
}
