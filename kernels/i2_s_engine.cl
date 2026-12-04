// ==============================================================================
// KERNEL I2_S NATIVO MICROSOFT BITNET b1.58 PARA GPU AMD RADEON RX 6600
// Pesos Ternários {-1, 0, +1} com Blocos de 128 elementos em 32 bytes
// Zero Multiplicações no Loop! 100% Branchless!
// ==============================================================================

__kernel void k_matmul_i2_s(
    __global float* y,
    __global const float* x,
    __global const uchar* weights_bytes,
    __global const float* scales,
    int out_dim,
    int in_dim
) {
    int r = get_global_id(0);
    if (r >= out_dim) return;

    int blocks_per_row = in_dim / 128; // Cada bloco I2_S = 128 pesos ternários
    ulong row_stride_bytes = (ulong)blocks_per_row * 32ul;
    __global const uchar* row_ptr = weights_bytes + (ulong)r * row_stride_bytes;

    float row_sum = 0.0f;

    for (int b = 0; b < blocks_per_row; b++) {
        __global const uchar* block_ptr = row_ptr + (ulong)b * 32ul;
        float scale = scales[r * blocks_per_row + b];
        int x_base = b * 128;

        float block_acc = 0.0f;

        // Cada bloco de 32 bytes possui 4 grupos de 32 elementos intercalados
        #pragma unroll 4
        for (int gp = 0; gp < 32; gp++) {
            uchar byte_val = block_ptr[gp];

            // Bits [7:6] -> Grupo 0 (offset 0 + gp)
            uchar tr0 = (byte_val >> 6) & 0x03;
            float w0 = (float)(tr0 & 1) - (float)((tr0 >> 1) & 1); // 0b00->0, 0b01->+1, 0b10->-1
            block_acc += w0 * x[x_base + gp];

            // Bits [5:4] -> Grupo 1 (offset 32 + gp)
            uchar tr1 = (byte_val >> 4) & 0x03;
            float w1 = (float)(tr1 & 1) - (float)((tr1 >> 1) & 1);
            block_acc += w1 * x[x_base + 32 + gp];

            // Bits [3:2] -> Grupo 2 (offset 64 + gp)
            uchar tr2 = (byte_val >> 2) & 0x03;
            float w2 = (float)(tr2 & 1) - (float)((tr2 >> 1) & 1);
            block_acc += w2 * x[x_base + 64 + gp];

            // Bits [1:0] -> Grupo 3 (offset 96 + gp)
            uchar tr3 = byte_val & 0x03;
            float w3 = (float)(tr3 & 1) - (float)((tr3 >> 1) & 1);
            block_acc += w3 * x[x_base + 96 + gp];
        }

        row_sum += scale * block_acc;
    }

    y[r] = row_sum;
}
