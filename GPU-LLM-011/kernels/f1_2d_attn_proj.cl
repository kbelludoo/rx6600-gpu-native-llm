// OpenCL C 2.0 Kernels para F1.2D: GQA Attention + Output Projection via Device-Side Enqueue
// Alvo: AMD Radeon RX 6600 (Driver 3652.0)
// Compilado com -cl-std=CL2.0

#define DIM 2048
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

// Operador Attention GQA com Softmax em LDS
kernel void op_gqa_attention_real(
    global float* att_out,
    global const float* q,
    global const float* kv_cache,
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
}

// Controlador GPU que despacha Attention GQA e em seguida Projecao Output com WAIT_KERNEL
kernel void parent_attn_proj_start(
    global float* att_out,
    global const float* q,
    global const float* kv_cache,
    int layer_idx,
    int current_pos,
    global float* x_proj,
    global const uchar* weights_vram,
    ulong off_attn_out,
    int dim,
    global int* status_out
) {
    if (get_global_id(0) == 0) {
        queue_t q_dev = get_default_queue();
        ndrange_t r_attn = ndrange_1D(32 * 32, 32); // 32 grupos de 32 threads

        // 1. Despacha Attention GQA
        int err_attn = enqueue_kernel(q_dev, CLK_ENQUEUE_FLAGS_WAIT_KERNEL, r_attn,
            ^{ op_gqa_attention_real(att_out, q, kv_cache, layer_idx, current_pos); });

        status_out[0] = err_attn;

        // 2. Despacha Output Projection após Attention ter terminado
        if (err_attn == CLK_SUCCESS) {
            ndrange_t r_proj = ndrange_1D(dim, 64);
            int err_proj = enqueue_kernel(q_dev, CLK_ENQUEUE_FLAGS_WAIT_KERNEL, r_proj,
                ^{ 
                    int gid = get_global_id(0);
                    if (gid < dim) {
                        ulong row_bytes = (ulong)(dim / 32) * 34ul;
                        ulong off = off_attn_out + (ulong)gid * row_bytes;
                        x_proj[gid] = dot_q8_row(weights_vram, off, att_out, dim);
                    }
                });
            status_out[1] = err_proj;
        } else {
            status_out[1] = -999;
        }
    }
}
