// ==============================================================================
// KERNEL WAVE32 COOPERATIVE GEMV PARA AMD RDNA2 (RX 6600)
// 32 Threads por Wavefront colaborando em paralelo para cada linha da matriz!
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

// MatMul Q2_K Wave32 Otimizado
// Cada Work-Group de 32 threads calcula 1 linha completa de saida (ou 2 linhas com 64 threads)
__kernel __attribute__((reqd_work_group_size(32, 1, 1)))
void k_matmul_q2_k_wave32(
    __global float* y,
    __global const float* x,
    __global const uchar* weights_vram,
    ulong byte_offset,
    int out_dim,
    int in_dim
) {
    int row = get_group_id(0);
    if (row >= out_dim) return;

    int tid = get_local_id(0); // 0 .. 31
    int blocks_per_row = in_dim / 256;
    ulong row_stride_bytes = (ulong)blocks_per_row * 84ul;
    __global const uchar* row_ptr = weights_vram + byte_offset + (ulong)row * row_stride_bytes;

    float my_sum = 0.0f;

    // As 32 threads dividem os blocos e sub-blocos
    for (int b = 0; b < blocks_per_row; b++) {
        __global const uchar* block_ptr = row_ptr + (ulong)b * 84ul;

        ushort d_raw    = (ushort)block_ptr[80] | ((ushort)block_ptr[81] << 8);
        ushort dmin_raw = (ushort)block_ptr[82] | ((ushort)block_ptr[83] << 8);
        float d    = half_to_float(d_raw);
        float dmin = half_to_float(dmin_raw);

        __global const uchar* scales_ptr = block_ptr;
        __global const uchar* qs_ptr     = block_ptr + 16;
        int x_base = b * 256;

        // Cada thread de 0 a 15 cuida de 1 sub-bloco de 16 pesos (threads 16..31 ajudam)
        if (tid < 16) {
            int is = tid;
            uchar sc_byte = scales_ptr[is];
            float d1 = d * (float)(sc_byte & 0x0F);
            float m1 = dmin * (float)(sc_byte >> 4);

            int qs_offset = is * 4;
            int x_offset  = x_base + is * 16;

            for (int l = 0; l < 4; l++) {
                uchar q = qs_ptr[qs_offset + l];
                my_sum += (d1 * (float)(q & 0x03) - m1) * x[x_offset + l * 4 + 0];
                my_sum += (d1 * (float)((q >> 2) & 0x03) - m1) * x[x_offset + l * 4 + 1];
                my_sum += (d1 * (float)((q >> 4) & 0x03) - m1) * x[x_offset + l * 4 + 2];
                my_sum += (d1 * (float)((q >> 6) & 0x03) - m1) * x[x_offset + l * 4 + 3];
            }
        }
    }

    // Redução rápida de 16 threads em memória local
    __local float lmem[32];
    lmem[tid] = my_sum;
    barrier(CLK_LOCAL_MEM_FENCE);

    if (tid < 8)  lmem[tid] += lmem[tid + 8];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (tid < 4)  lmem[tid] += lmem[tid + 4];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (tid < 2)  lmem[tid] += lmem[tid + 2];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (tid == 0) {
        y[row] = lmem[0] + lmem[1];
    }
}
