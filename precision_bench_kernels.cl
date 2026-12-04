// ==============================================================================
// KERNELS OPENCL PARA BENCHMARK EMPÍRICO DE PRECISÃO & DESEMPENHO NO SILÍCIO
// AMD Radeon RX 6600 (RDNA2 - gfx1032, Wave32)
// 1-Bit (Sign) vs 1.58-Bit (Ternary I2_S) vs 2-Bit vs 8-Bit (Q8_0) vs FP32
// ==============================================================================

// 1. REFERÊNCIA FP32 (Full Precision)
__kernel void k_matmul_fp32(
    __global float* y,
    __global const float* x,
    __global const float* w,
    int out_dim,
    int in_dim
) {
    int r = get_global_id(0);
    if (r >= out_dim) return;

    float acc = 0.0f;
    int row_offset = r * in_dim;
    for (int c = 0; c < in_dim; c++) {
        acc += w[row_offset + c] * x[c];
    }
    y[r] = acc;
}

// 2. KERNEL 1-BIT EM 64 BITS (64 pesos binários por ulong: bit 1 = +d, bit 0 = -d)
__kernel void k_matmul_1bit_64(
    __global float* y,
    __global const float* x,
    __global const ulong* weights_bits,
    __global const float* scales,
    int out_dim,
    int in_dim
) {
    int r = get_global_id(0);
    if (r >= out_dim) return;

    int blocks_per_row = in_dim / 64;
    float row_sum = 0.0f;

    for (int b = 0; b < blocks_per_row; b++) {
        int block_idx = r * blocks_per_row + b;
        ulong bits = weights_bits[block_idx];
        float d = scales[block_idx];
        int x_base = b * 64;

        float block_sum = 0.0f;
        #pragma unroll 8
        for (int i = 0; i < 64; i++) {
            float sign = ((bits >> i) & 1ul) ? 1.0f : -1.0f;
            block_sum += sign * x[x_base + i];
        }
        row_sum += d * block_sum;
    }
    y[r] = row_sum;
}

// 3. KERNEL 1.58-BIT TERNÁRIO (I2_S BitNet: {-1, 0, +1}, 16 pesos por uint)
__kernel void k_matmul_158bit_ternary(
    __global float* y,
    __global const float* x,
    __global const uint* weights_bits,
    __global const float* scales,
    int out_dim,
    int in_dim
) {
    int r = get_global_id(0);
    if (r >= out_dim) return;

    int blocks_per_row = in_dim / 32; // Bloco de 32 pesos (2 uints de 16 pesos)
    float row_sum = 0.0f;

    for (int b = 0; b < blocks_per_row; b++) {
        int scale_idx = r * blocks_per_row + b;
        float d = scales[scale_idx];
        int x_base = b * 32;

        float block_sum = 0.0f;
        // 2 uints de 32 bits = 32 pesos ternários (2 bits cada)
        int uint_offset = (r * blocks_per_row + b) * 2;
        
        for (int u = 0; u < 2; u++) {
            uint packed = weights_bits[uint_offset + u];
            int x_sub = x_base + u * 16;
            #pragma unroll 8
            for (int i = 0; i < 16; i++) {
                uint code = (packed >> (i * 2)) & 3u;
                // 0 = 0.0, 1 = +1.0, 2 = -1.0
                float val = (code == 1u) ? 1.0f : ((code == 2u) ? -1.0f : 0.0f);
                block_sum += val * x[x_sub + i];
            }
        }
        row_sum += d * block_sum;
    }
    y[r] = row_sum;
}

// 4. KERNEL 2-BIT (4 níveis: {-1.5, -0.5, +0.5, +1.5} * d, 32 pesos por ulong)
__kernel void k_matmul_2bit_64(
    __global float* y,
    __global const float* x,
    __global const ulong* weights_bits,
    __global const float* scales,
    int out_dim,
    int in_dim
) {
    int r = get_global_id(0);
    if (r >= out_dim) return;

    int blocks_per_row = in_dim / 32;
    float row_sum = 0.0f;

    for (int b = 0; b < blocks_per_row; b++) {
        int block_idx = r * blocks_per_row + b;
        ulong bits = weights_bits[block_idx];
        float d = scales[block_idx];
        int x_base = b * 32;

        float block_sum = 0.0f;
        #pragma unroll 8
        for (int i = 0; i < 32; i++) {
            ulong q = (bits >> (i * 2)) & 3ul;
            float val = (float)q - 1.5f;
            block_sum += val * x[x_base + i];
        }
        row_sum += d * block_sum;
    }
    y[r] = row_sum;
}

// 5. KERNEL 8-BIT (Q8_0: int8 por peso, blocos de 32 pesos)
__kernel void k_matmul_8bit(
    __global float* y,
    __global const float* x,
    __global const char* weights_i8,
    __global const float* scales,
    int out_dim,
    int in_dim
) {
    int r = get_global_id(0);
    if (r >= out_dim) return;

    int blocks_per_row = in_dim / 32;
    float row_sum = 0.0f;

    for (int b = 0; b < blocks_per_row; b++) {
        int block_idx = r * blocks_per_row + b;
        float d = scales[block_idx];
        int x_base = b * 32;
        int w_base = block_idx * 32;

        float block_sum = 0.0f;
        #pragma unroll 8
        for (int i = 0; i < 32; i++) {
            block_sum += (float)weights_i8[w_base + i] * x[x_base + i];
        }
        row_sum += d * block_sum;
    }
    y[r] = row_sum;
}
