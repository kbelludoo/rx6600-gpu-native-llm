// ==============================================================================
// GPU-LLM-005 FASE E: MATMUL DISTRIBUÍDO EM MÚLTIPLOS WORKGROUPS (AMD RDNA2)
// Sincronização por fronteira de despacho OpenCL, pesos e estado na VRAM.
// ==============================================================================

inline float half_to_float(ushort h) {
    uint h_exp = (h >> 10) & 0x1F;
    uint h_sig = h & 0x03FF;
    uint sign  = (uint)(h >> 15) << 31;

    if (h_exp == 0) {
        if (h_sig == 0) {
            uint res = sign;
            return as_float(res);
        } else {
            while ((h_sig & 0x0400) == 0) {
                h_sig <<= 1;
                h_exp--;
            }
            h_exp++;
            h_sig &= ~0x0400;
            uint f_exp = (127 - 15 + 1 + h_exp) << 23;
            uint f_sig = h_sig << 13;
            uint res = sign | f_exp | f_sig;
            return as_float(res);
        }
    } else if (h_exp == 0x1F) {
        uint f_exp = 0xFF << 23;
        uint f_sig = h_sig << 13;
        uint res = sign | f_exp | f_sig;
        return as_float(res);
    } else {
        uint f_exp = (h_exp + (127 - 15)) << 23;
        uint f_sig = h_sig << 13;
        uint res = sign | f_exp | f_sig;
        return as_float(res);
    }
}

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

// ------------------------------------------------------------------------------
// REFERÊNCIA FASE D: 1 Workgroup único (256 threads) com loop de stride
// ------------------------------------------------------------------------------
__kernel void k_matmul_q8_phase_d_ref(
    __global float* y,
    __global const float* x,
    __global const uchar* weights_vram,
    ulong byte_offset,
    int out_dim,
    int in_dim
) {
    int tid = get_local_id(0); // 0 .. 255
    ulong row_bytes = (ulong)(in_dim / 32) * 34ul;

    for (int r = tid; r < out_dim; r += 256) {
        ulong off = byte_offset + (ulong)r * row_bytes;
        y[r] = dot_q8_row(weights_vram, off, x, in_dim);
    }
}

// ------------------------------------------------------------------------------
// REFERÊNCIA FASE C: 1 thread por linha (global_size = out_dim)
// ------------------------------------------------------------------------------
__kernel void k_matmul_q8_phase_c_ref(
    __global float* y,
    __global const float* x,
    __global const uchar* weights_vram,
    ulong byte_offset,
    int out_dim,
    int in_dim
) {
    int gid = get_global_id(0);
    if (gid >= out_dim) return;

    ulong row_bytes = (ulong)(in_dim / 32) * 34ul;
    ulong off = byte_offset + (ulong)gid * row_bytes;
    y[gid] = dot_q8_row(weights_vram, off, x, in_dim);
}

// ------------------------------------------------------------------------------
// FASE E1: Multi-Workgroup com Grid-Stride (distribuído em N Workgroups)
// Suporta dimensionamento arbitrário (14, 28, 32, 64 workgroups)
// ------------------------------------------------------------------------------
__kernel void k_matmul_q8_phase_e_grid(
    __global float* y,
    __global const float* x,
    __global const uchar* weights_vram,
    ulong byte_offset,
    int out_dim,
    int in_dim
) {
    int gid = get_global_id(0);
    int gsize = get_global_size(0);
    ulong row_bytes = (ulong)(in_dim / 32) * 34ul;

    for (int r = gid; r < out_dim; r += gsize) {
        ulong off = byte_offset + (ulong)r * row_bytes;
        y[r] = dot_q8_row(weights_vram, off, x, in_dim);
    }
}

// ------------------------------------------------------------------------------
// FASE E1 (Otimizado): Multi-Workgroup Cooperativo com Wave32 por Linha
// Cada Wavefront (32 threads) calcula cooperativamente 1 linha da matriz.
// 8 Wavefronts por Workgroup (256 threads) -> cada Workgroup calcula 8 linhas.
// ------------------------------------------------------------------------------
__kernel void k_matmul_q8_phase_e_wave(
    __global float* y,
    __global const float* x,
    __global const uchar* weights_vram,
    ulong byte_offset,
    int out_dim,
    int in_dim
) {
    int tid = get_local_id(0);
    int wave_in_wg = tid / 32;       // 0 .. 7
    int lane_id    = tid % 32;       // 0 .. 31
    int total_waves = get_global_size(0) / 32;
    int global_wave_id = get_global_id(0) / 32;

    ulong row_bytes = (ulong)(in_dim / 32) * 34ul;
    int blocks_per_row = in_dim / 32; // ex: 64 para dim 2048

    __local float l_wave_sum[8][32];

    for (int r = global_wave_id; r < out_dim; r += total_waves) {
        ulong row_off = byte_offset + (ulong)r * row_bytes;
        __global const uchar* row_ptr = weights_vram + row_off;

        float my_partial = 0.0f;
        // As 32 threads da wave repartem os blocos Q8_0
        for (int b = lane_id; b < blocks_per_row; b += 32) {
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
            my_partial += d * dot;
        }

        l_wave_sum[wave_in_wg][lane_id] = my_partial;
        barrier(CLK_LOCAL_MEM_FENCE);

        // Redução dentro da wavefront (em LDS local)
        #pragma unroll
        for (int s = 16; s > 0; s >>= 1) {
            if (lane_id < s) {
                l_wave_sum[wave_in_wg][lane_id] += l_wave_sum[wave_in_wg][lane_id + s];
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }

        if (lane_id == 0) {
            y[r] = l_wave_sum[wave_in_wg][0];
        }
    }
}
