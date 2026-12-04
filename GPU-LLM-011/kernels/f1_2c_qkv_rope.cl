// OpenCL C 2.0 Kernels para F1.2C: QKV MatMul Fused + RoPE via Device-Side Enqueue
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

// Operador QKV Fused Real
kernel void op_matmul_qkv_fused_real(
    global float* q_out,
    global float* k_out,
    global float* v_out,
    global const float* x,
    global const uchar* weights_vram,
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

// Operador RoPE Real
kernel void op_rope_real(
    global float* q,
    global float* k,
    global const float* v,
    global float* kv_cache,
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

// Controlador GPU que despacha QKV Fused e em seguida RoPE com WAIT_KERNEL
kernel void parent_qkv_rope_start(
    global float* q_out,
    global float* k_out,
    global float* v_out,
    global const float* x,
    global const uchar* weights_vram,
    ulong off_q,
    ulong off_k,
    ulong off_v,
    int in_dim,
    global float* kv_cache,
    int layer_idx,
    int current_pos,
    global int* status_out
) {
    if (get_global_id(0) == 0) {
        queue_t q = get_default_queue();
        ndrange_t r_qkv = ndrange_1D(2560, 256);

        // 1. Despacha QKV Fused
        int err_qkv = enqueue_kernel(q, CLK_ENQUEUE_FLAGS_WAIT_KERNEL, r_qkv,
            ^{ 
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
            });

        status_out[0] = err_qkv;

        // 2. Despacha RoPE após QKV ter terminado (WAIT_KERNEL garante ordenacao)
        if (err_qkv == CLK_SUCCESS) {
            ndrange_t r_rope = ndrange_1D(NUM_HEADS, NUM_HEADS);
            int err_rope = enqueue_kernel(q, CLK_ENQUEUE_FLAGS_WAIT_KERNEL, r_rope,
                ^{ 
                    int h = get_global_id(0);
                    if (h >= NUM_HEADS) return;

                    int q_off = h * HEAD_DIM;
                    for (int i = 0; i < HEAD_DIM; i += 2) {
                        float freq = native_powr(10000.0f, -(float)i / (float)HEAD_DIM);
                        float theta = (float)current_pos * freq;
                        float cos_theta = cos(theta);
                        float sin_theta = sin(theta);

                        float v0 = q_out[q_off + i];
                        float v1 = q_out[q_off + i + 1];
                        q_out[q_off + i]     = v0 * cos_theta - v1 * sin_theta;
                        q_out[q_off + i + 1] = v0 * sin_theta + v1 * cos_theta;
                    }

                    if (h < NUM_KV_HEADS) {
                        int k_off = h * HEAD_DIM;
                        for (int i = 0; i < HEAD_DIM; i += 2) {
                            float freq = native_powr(10000.0f, -(float)i / (float)HEAD_DIM);
                            float theta = (float)current_pos * freq;
                            float cos_theta = cos(theta);
                            float sin_theta = sin(theta);

                            float k0 = k_out[k_off + i];
                            float k1 = k_out[k_off + i + 1];
                            k_out[k_off + i]     = k0 * cos_theta - k1 * sin_theta;
                            k_out[k_off + i + 1] = k0 * sin_theta + k1 * cos_theta;
                        }

                        ulong kv_dim = (ulong)(NUM_KV_HEADS * HEAD_DIM);
                        ulong layer_k_base = (ulong)layer_idx * 2ul * (ulong)MAX_CONTEXT * kv_dim;
                        ulong layer_v_base = layer_k_base + ((ulong)MAX_CONTEXT * kv_dim);

                        ulong k_dest = layer_k_base + ((ulong)current_pos * kv_dim) + (ulong)k_off;
                        ulong v_dest = layer_v_base + ((ulong)current_pos * kv_dim) + (ulong)k_off;

                        for (int i = 0; i < HEAD_DIM; i++) {
                            kv_cache[k_dest + (ulong)i] = k_out[k_off + i];
                            kv_cache[v_dest + (ulong)i] = v_out[k_off + i];
                        }
                    }
                });
            status_out[1] = err_rope;
        } else {
            status_out[1] = -999;
        }
    }
}
