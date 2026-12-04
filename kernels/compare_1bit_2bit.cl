// ==============================================================================
// COMPARATIVO: KERNEL 1-BIT EM 64 BITS vs KERNEL 2-BITS EM 64 BITS
// Execução paralela nativa nos Compute Units da AMD Radeon RX 6600
// ==============================================================================

// ------------------------------------------------------------------------------
// 1. KERNEL 1-BIT EM 64 BITS
// Cada palavra ulong (64 bits) armazena EXATAMENTE 64 PESOS NEURAIS!
// Cada peso é binário: bit=1 -> +d, bit=0 -> -d
// ZERO MULTIPLICAÇÕES NO LOOP! Apenas adições e subtrações!
// ------------------------------------------------------------------------------
__kernel void k_matmul_1bit_64(
    __global float* y,
    __global const float* x,
    __global const ulong* weights_bits, // Array de blocos de 64 bits
    __global const float* scales,       // 1 escala float por bloco de 64 pesos
    int out_dim,
    int in_dim
) {
    int r = get_global_id(0);
    if (r >= out_dim) return;

    int blocks_per_row = in_dim / 64; // Cada bloco processa 64 pesos
    float row_sum = 0.0f;

    for (int b = 0; b < blocks_per_row; b++) {
        int block_idx = r * blocks_per_row + b;
        ulong bits = weights_bits[block_idx];
        float d = scales[block_idx];
        int x_base = b * 64;

        float block_sum = 0.0f;
        #pragma unroll 8
        for (int i = 0; i < 64; i++) {
            // Se o bit i for 1 -> soma x[i], se for 0 -> subtrai x[i]
            float sign = ((bits >> i) & 1ul) ? 1.0f : -1.0f;
            block_sum += sign * x[x_base + i];
        }
        row_sum += d * block_sum;
    }

    y[r] = row_sum;
}

// ------------------------------------------------------------------------------
// 2. KERNEL 2-BITS EM 64 BITS
// Cada palavra ulong (64 bits) armazena EXATAMENTE 32 PESOS NEURAIS DE 2 BITS!
// Estados possíveis de cada peso: {00, 01, 10, 11} -> {-1.5, -0.5, +0.5, +1.5} * d
// ------------------------------------------------------------------------------
__kernel void k_matmul_2bit_64(
    __global float* y,
    __global const float* x,
    __global const ulong* weights_bits, // Array de 64 bits (32 pesos cada)
    __global const float* scales,       // 1 escala float por bloco de 32 pesos
    int out_dim,
    int in_dim
) {
    int r = get_global_id(0);
    if (r >= out_dim) return;

    int blocks_per_row = in_dim / 32; // Cada bloco processa 32 pesos de 2 bits
    float row_sum = 0.0f;

    for (int b = 0; b < blocks_per_row; b++) {
        int block_idx = r * blocks_per_row + b;
        ulong bits = weights_bits[block_idx];
        float d = scales[block_idx];
        int x_base = b * 32;

        float block_sum = 0.0f;
        #pragma unroll 8
        for (int i = 0; i < 32; i++) {
            // Extrai 2 bits: 0..3
            ulong q = (bits >> (i * 2)) & 3ul;
            // Centraliza em zero: 0 -> -1.5, 1 -> -0.5, 2 -> +0.5, 3 -> +1.5
            float val = (float)q - 1.5f;
            block_sum += val * x[x_base + i];
        }
        row_sum += d * block_sum;
    }

    y[r] = row_sum;
}
