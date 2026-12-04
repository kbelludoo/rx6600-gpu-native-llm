// ==============================================================================
// BENCHMARK DE DESEMPENHO: 1-BIT vs 2-BITS vs 4-BITS vs 8-BITS EM 64 BITS
// Otimizado para os Compute Units da AMD Radeon RX 6600 (RDNA2)
// Todos os kernels são 100% livres de desvios condicionais (Branchless)
// ==============================================================================

// 1. KERNEL 1-BIT EM 64 BITS (64 pesos por ulong)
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
            // Branchless: bit 0 vira -1.0f, bit 1 vira +1.0f
            int bit = (int)((bits >> i) & 1ul);
            float sign = (float)(bit * 2 - 1);
            block_sum += sign * x[x_base + i];
        }
        row_sum += d * block_sum;
    }
    y[r] = row_sum;
}

// 2. KERNEL 2-BITS EM 64 BITS (32 pesos por ulong)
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
            int q = (int)((bits >> (i * 2)) & 3ul);
            float val = (float)q - 1.5f; // {-1.5, -0.5, +0.5, +1.5}
            block_sum += val * x[x_base + i];
        }
        row_sum += d * block_sum;
    }
    y[r] = row_sum;
}

// 3. KERNEL 4-BITS EM 64 BITS (16 pesos por ulong)
__kernel void k_matmul_4bit_64(
    __global float* y,
    __global const float* x,
    __global const ulong* weights_bits,
    __global const float* scales,
    int out_dim,
    int in_dim
) {
    int r = get_global_id(0);
    if (r >= out_dim) return;

    int blocks_per_row = in_dim / 16;
    float row_sum = 0.0f;

    for (int b = 0; b < blocks_per_row; b++) {
        int block_idx = r * blocks_per_row + b;
        ulong bits = weights_bits[block_idx];
        float d = scales[block_idx];
        int x_base = b * 16;

        float block_sum = 0.0f;
        #pragma unroll 8
        for (int i = 0; i < 16; i++) {
            int q = (int)((bits >> (i * 4)) & 15ul);
            float val = (float)q - 7.5f; // Centralizado em zero
            block_sum += val * x[x_base + i];
        }
        row_sum += d * block_sum;
    }
    y[r] = row_sum;
}

// 4. KERNEL 8-BITS EM 64 BITS (8 pesos por ulong / 8 bytes)
__kernel void k_matmul_8bit_64(
    __global float* y,
    __global const float* x,
    __global const ulong* weights_bits,
    __global const float* scales,
    int out_dim,
    int in_dim
) {
    int r = get_global_id(0);
    if (r >= out_dim) return;

    int blocks_per_row = in_dim / 8;
    float row_sum = 0.0f;

    for (int b = 0; b < blocks_per_row; b++) {
        int block_idx = r * blocks_per_row + b;
        ulong bits = weights_bits[block_idx];
        float d = scales[block_idx];
        int x_base = b * 8;

        float block_sum = 0.0f;
        #pragma unroll 8
        for (int i = 0; i < 8; i++) {
            char q = (char)((bits >> (i * 8)) & 0xFFul);
            block_sum += (float)q * x[x_base + i];
        }
        row_sum += d * block_sum;
    }
    y[r] = row_sum;
}
