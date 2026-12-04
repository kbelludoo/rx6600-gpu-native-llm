// OpenCL C 2.0 Kernels para F1.2E: SwiGLU Fused + FFN Down Proj + Residual Add via Device-Side Enqueue
// Alvo: AMD Radeon RX 6600 (Driver 3652.0)
// Compilado com -cl-std=CL2.0

#define DIM 2048
#define HIDDEN_DIM 5632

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

// Controlador GPU que orquestra SwiGLU -> FFN Down -> Residual Add
kernel void parent_swiglu_residual_start(
    global float* x_orig,
    global const float* norm_x,
    global float* ffn_act,
    global float* x_proj,
    global const uchar* weights_vram,
    ulong off_ffn_gate,
    ulong off_ffn_up,
    ulong off_ffn_down,
    int dim,
    int hidden_dim,
    global int* status_out
) {
    if (get_global_id(0) == 0) {
        queue_t q = get_default_queue();

        // 1. SwiGLU Fused (dim -> hidden_dim)
        ndrange_t r_swiglu = ndrange_1D(hidden_dim, 256);
        int err_swiglu = enqueue_kernel(q, CLK_ENQUEUE_FLAGS_WAIT_KERNEL, r_swiglu,
            ^{ 
                int row = get_global_id(0);
                if (row < hidden_dim) {
                    ulong row_bytes = (ulong)(dim / 32) * 34ul;
                    ulong off_g = off_ffn_gate + (ulong)row * row_bytes;
                    float g_val = dot_q8_row(weights_vram, off_g, norm_x, dim);
                    float sw = g_val / (1.0f + native_exp(-g_val));

                    ulong off_u = off_ffn_up + (ulong)row * row_bytes;
                    float u_val = dot_q8_row(weights_vram, off_u, norm_x, dim);

                    ffn_act[row] = sw * u_val;
                }
            });
        status_out[0] = err_swiglu;

        // 2. FFN Down Projection (hidden_dim -> dim)
        if (err_swiglu == CLK_SUCCESS) {
            ndrange_t r_down = ndrange_1D(dim, 64);
            int err_down = enqueue_kernel(q, CLK_ENQUEUE_FLAGS_WAIT_KERNEL, r_down,
                ^{ 
                    int gid = get_global_id(0);
                    if (gid < dim) {
                        ulong row_bytes = (ulong)(hidden_dim / 32) * 34ul;
                        ulong off = off_ffn_down + (ulong)gid * row_bytes;
                        x_proj[gid] = dot_q8_row(weights_vram, off, ffn_act, hidden_dim);
                    }
                });
            status_out[1] = err_down;

            // 3. Conexao Residual (x_orig += x_proj)
            if (err_down == CLK_SUCCESS) {
                ndrange_t r_res = ndrange_1D(dim, 64);
                int err_res = enqueue_kernel(q, CLK_ENQUEUE_FLAGS_WAIT_KERNEL, r_res,
                    ^{ 
                        int gid = get_global_id(0);
                        if (gid < dim) {
                            x_orig[gid] += x_proj[gid];
                        }
                    });
                status_out[2] = err_res;
            } else {
                status_out[2] = -999;
            }
        } else {
            status_out[1] = -999;
            status_out[2] = -999;
        }
    }
}
