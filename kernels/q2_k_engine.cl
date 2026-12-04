// ==============================================================================
// KERNEL OPENCL DE QUANTIZAÇÃO 2-BITS (Q2_K) COM BLOCOS DE 512 BITS (64 BYTES)
// Otimizado para os Compute Units da AMD Radeon RX 6600 (RDNA2)
// Cada super-bloco tem 256 pesos neurais compactados em apenas 84 bytes (2.625 bpw)
// ==============================================================================

inline float half_to_float(ushort h) {
    uint sign = ((uint)h & 0x8000u) << 16;
    uint exp  = ((uint)h & 0x7C00u) >> 10;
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
    return as_float(sign | (exp << 23) | (mant << 13));
}

// Estrutura Q2_K do GGML:
// - scales: 16 bytes (16 escalas de 4 bits + 16 mínimos de 4 bits empacotados)
// - qs: 64 bytes (512 BITS! 256 pesos de 2 bits cada)
// - d: ushort (escala global fp16)
// - dmin: ushort (mínimo global fp16)
// Total por 256 pesos = 16 + 64 + 2 + 2 = 84 bytes

__kernel void k_matmul_q2_k(
    __global float* y,
    __global const float* x,
    __global const uchar* weights_vram,
    ulong byte_offset,
    int out_dim,
    int in_dim
) {
    int r = get_global_id(0);
    if (r >= out_dim) return;

    int blocks_per_row = in_dim / 256;
    ulong row_stride_bytes = (ulong)blocks_per_row * 84ul;
    __global const uchar* row_ptr = weights_vram + byte_offset + (ulong)r * row_stride_bytes;

    float row_sum = 0.0f;

    for (int b = 0; b < blocks_per_row; b++) {
        __global const uchar* block_ptr = row_ptr + (ulong)b * 84ul;

        // 1. Carrega d e dmin (2 fp16 nos últimos 4 bytes do bloco)
        ushort d_raw    = (ushort)block_ptr[80] | ((ushort)block_ptr[81] << 8);
        ushort dmin_raw = (ushort)block_ptr[82] | ((ushort)block_ptr[83] << 8);
        float d    = half_to_float(d_raw);
        float dmin = half_to_float(dmin_raw);

        // 2. Ponteiros para scales e qs (os 512 bits)
        __global const uchar* scales_ptr = block_ptr;
        __global const uchar* qs_ptr     = block_ptr + 16;
        int x_base = b * 256;

        // O bloco de 256 pesos é dividido em 16 sub-blocos de 16 pesos
        for (int sb = 0; sb < 16; sb++) {
            // Extrai escala (4 bits) e min (4 bits) para o sub-bloco
            uchar sc_byte = scales_ptr[sb];
            float dl = d * (float)(sc_byte & 0x0F);
            float ml = dmin * (float)(sc_byte >> 4);

            int x_sb_base = x_base + sb * 16;
            int qs_offset = sb * 4; // 16 pesos * 2 bits = 32 bits = 4 bytes

            // Desempacota 4 bytes = 16 pesos de 2 bits
            float sub_dot = 0.0f;
            #pragma unroll
            for (int k = 0; k < 4; k++) {
                uchar q_byte = qs_ptr[qs_offset + k];
                int x_idx = x_sb_base + k * 4;

                // 4 pesos de 2 bits por byte
                float q0 = (float)(q_byte & 0x03);
                float q1 = (float)((q_byte >> 2) & 0x03);
                float q2 = (float)((q_byte >> 4) & 0x03);
                float q3 = (float)((q_byte >> 6) & 0x03);

                // w_i = q_i * dl - ml
                sub_dot += (q0 * dl - ml) * x[x_idx];
                sub_dot += (q1 * dl - ml) * x[x_idx + 1];
                sub_dot += (q2 * dl - ml) * x[x_idx + 2];
                sub_dot += (q3 * dl - ml) * x[x_idx + 3];
            }
            row_sum += sub_dot;
        }
    }

    y[r] = row_sum;
}
