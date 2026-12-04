// ==============================================================================
// MOTOR OPENCL GEMMA 4 E2B COM FUSAO DE KERNELS (Q2_K, Q3_K, Q4_K)
// Otimizado para AMD Radeon RX 6600 (RDNA2) - Reducao de 420 para 140 dispatches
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

// 1. RMSNorm Paralelo
__kernel void k_rmsnorm(
    __global float* out,
    __global const float* in,
    __global const uchar* weights_vram,
    ulong byte_offset,
    int dim
) {
    int gid = get_global_id(0);
    if (gid >= dim) return;

    __global const float* w = (__global const float*)(weights_vram + byte_offset);

    float sum_sq = 0.0f;
    for (int i = 0; i < dim; i++) {
        sum_sq += in[i] * in[i];
    }
    float scale = rsqrt((sum_sq / (float)dim) + 1e-6f);

    out[gid] = in[gid] * scale * (1.0f + w[gid]);
}

// 2. Fused Q + K + V Projection (1 Unico Disparo para todas as projecoes de Atencao)
// Global Size: 2560 (2048 para Q, 256 para K, 256 para V)
__kernel void k_fused_qkv(
    __global float* q,
    __global float* k,
    __global float* v,
    __global const float* norm_x,
    __global const uchar* weights_vram,
    ulong off_q,
    ulong off_k,
    ulong off_v,
    int in_dim // 1536
) {
    int gid = get_global_id(0);
    if (gid >= 2560) return;

    int blocks_per_row = in_dim / 256;

    if (gid < 2048) {
        // Q Projection (Q2_K: 1536 -> 2048)
        int r = gid;
        ulong row_stride_bytes = (ulong)blocks_per_row * 84ul;
        __global const uchar* block_ptr = weights_vram + off_q + (ulong)r * row_stride_bytes;
        float row_sum = 0.0f;
        for (int b = 0; b < blocks_per_row; b++, block_ptr += 84) {
            ushort d_raw    = (ushort)block_ptr[80] | ((ushort)block_ptr[81] << 8);
            ushort dmin_raw = (ushort)block_ptr[82] | ((ushort)block_ptr[83] << 8);
            float d    = half_to_float(d_raw);
            float dmin = half_to_float(dmin_raw);
            __global const uchar* scales_ptr = block_ptr;
            __global const uchar* qs_ptr     = block_ptr + 16;
            int x_base = b * 256;
            for (int is = 0; is < 16; is++) {
                uchar sc_byte = scales_ptr[is];
                float d1 = d * (float)(sc_byte & 0x0F);
                float m1 = dmin * (float)(sc_byte >> 4);
                int qs_offset = is * 4;
                int x_offset  = x_base + is * 16;
                for (int l = 0; l < 4; l++) {
                    uchar qb = qs_ptr[qs_offset + l];
                    row_sum += (d1 * (float)(qb & 0x03) - m1) * norm_x[x_offset + l * 4 + 0];
                    row_sum += (d1 * (float)((qb >> 2) & 0x03) - m1) * norm_x[x_offset + l * 4 + 1];
                    row_sum += (d1 * (float)((qb >> 4) & 0x03) - m1) * norm_x[x_offset + l * 4 + 2];
                    row_sum += (d1 * (float)((qb >> 6) & 0x03) - m1) * norm_x[x_offset + l * 4 + 3];
                }
            }
        }
        q[r] = row_sum;
    } else if (gid < 2304) {
        // K Projection (Q2_K: 1536 -> 256)
        int r = gid - 2048;
        ulong row_stride_bytes = (ulong)blocks_per_row * 84ul;
        __global const uchar* block_ptr = weights_vram + off_k + (ulong)r * row_stride_bytes;
        float row_sum = 0.0f;
        for (int b = 0; b < blocks_per_row; b++, block_ptr += 84) {
            ushort d_raw    = (ushort)block_ptr[80] | ((ushort)block_ptr[81] << 8);
            ushort dmin_raw = (ushort)block_ptr[82] | ((ushort)block_ptr[83] << 8);
            float d    = half_to_float(d_raw);
            float dmin = half_to_float(dmin_raw);
            __global const uchar* scales_ptr = block_ptr;
            __global const uchar* qs_ptr     = block_ptr + 16;
            int x_base = b * 256;
            for (int is = 0; is < 16; is++) {
                uchar sc_byte = scales_ptr[is];
                float d1 = d * (float)(sc_byte & 0x0F);
                float m1 = dmin * (float)(sc_byte >> 4);
                int qs_offset = is * 4;
                int x_offset  = x_base + is * 16;
                for (int l = 0; l < 4; l++) {
                    uchar qb = qs_ptr[qs_offset + l];
                    row_sum += (d1 * (float)(qb & 0x03) - m1) * norm_x[x_offset + l * 4 + 0];
                    row_sum += (d1 * (float)((qb >> 2) & 0x03) - m1) * norm_x[x_offset + l * 4 + 1];
                    row_sum += (d1 * (float)((qb >> 4) & 0x03) - m1) * norm_x[x_offset + l * 4 + 2];
                    row_sum += (d1 * (float)((qb >> 6) & 0x03) - m1) * norm_x[x_offset + l * 4 + 3];
                }
            }
        }
        k[r] = row_sum;
    } else {
        // V Projection (Q4_K: 1536 -> 256)
        int r = gid - 2304;
        ulong row_stride_bytes = (ulong)blocks_per_row * 144ul;
        __global const uchar* block_ptr = weights_vram + off_v + (ulong)r * row_stride_bytes;
        float row_sum = 0.0f;
        for (int b = 0; b < blocks_per_row; b++, block_ptr += 144) {
            ushort d_raw    = (ushort)block_ptr[0] | ((ushort)block_ptr[1] << 8);
            ushort dmin_raw = (ushort)block_ptr[2] | ((ushort)block_ptr[3] << 8);
            float d    = half_to_float(d_raw);
            float dmin = half_to_float(dmin_raw);
            __global const uchar* scales_ptr = block_ptr + 4;
            __global const uchar* qs_ptr     = block_ptr + 16;
            int x_base = b * 256;
            for (int j = 0; j < 8; j++) {
                uchar sc = (j < 4) ? (scales_ptr[j] & 63) : ((scales_ptr[j + 4] & 0x0F) | ((scales_ptr[j - 4] >> 6) << 4));
                uchar m  = (j < 4) ? (scales_ptr[j + 4] & 63) : ((scales_ptr[j + 4] >> 4) | ((scales_ptr[j] >> 6) << 4));
                float d1 = d * (float)sc;
                float m1 = dmin * (float)m;
                int qs_off = j * 16;
                int x_off  = x_base + j * 32;
                for (int l = 0; l < 16; l++) {
                    uchar qb = qs_ptr[qs_off + l];
                    row_sum += (d1 * (float)(qb & 0x0F) - m1) * norm_x[x_off + l * 2 + 0];
                    row_sum += (d1 * (float)(qb >> 4) - m1) * norm_x[x_off + l * 2 + 1];
                }
            }
        }
        v[r] = row_sum;
    }
}

// 3. Fused FFN Gate + Up + SwiGLU (1 Unico Disparo para o FFN inteiro, sem buffers temporarios)
// Global Size: 6144
__kernel void k_fused_gate_up_swiglu(
    __global float* act,
    __global const float* norm_x,
    __global const uchar* weights_vram,
    ulong off_gate,
    ulong off_up,
    int in_dim // 1536
) {
    int r = get_global_id(0);
    if (r >= 6144) return;

    int blocks_per_row = in_dim / 256;
    ulong row_stride_bytes = (ulong)blocks_per_row * 84ul;
    __global const uchar* gate_row = weights_vram + off_gate + (ulong)r * row_stride_bytes;
    __global const uchar* up_row   = weights_vram + off_up   + (ulong)r * row_stride_bytes;

    float gate_acc = 0.0f;
    float up_acc   = 0.0f;

    for (int b = 0; b < blocks_per_row; b++) {
        __global const uchar* gb = gate_row + (ulong)b * 84ul;
        __global const uchar* ub = up_row   + (ulong)b * 84ul;

        float gd    = half_to_float((ushort)gb[80] | ((ushort)gb[81] << 8));
        float gdmin = half_to_float((ushort)gb[82] | ((ushort)gb[83] << 8));
        float ud    = half_to_float((ushort)ub[80] | ((ushort)ub[81] << 8));
        float udmin = half_to_float((ushort)ub[82] | ((ushort)ub[83] << 8));

        int x_base = b * 256;

        for (int is = 0; is < 16; is++) {
            uchar g_sc = gb[is];
            float g_d1 = gd * (float)(g_sc & 0x0F);
            float g_m1 = gdmin * (float)(g_sc >> 4);

            uchar u_sc = ub[is];
            float u_d1 = ud * (float)(u_sc & 0x0F);
            float u_m1 = udmin * (float)(u_sc >> 4);

            int qs_off = 16 + is * 4;
            int x_off  = x_base + is * 16;

            for (int l = 0; l < 4; l++) {
                uchar gq = gb[qs_off + l];
                uchar uq = ub[qs_off + l];

                float x0 = norm_x[x_off + l * 4 + 0];
                float x1 = norm_x[x_off + l * 4 + 1];
                float x2 = norm_x[x_off + l * 4 + 2];
                float x3 = norm_x[x_off + l * 4 + 3];

                gate_acc += (g_d1 * (float)(gq & 0x03) - g_m1) * x0;
                gate_acc += (g_d1 * (float)((gq >> 2) & 0x03) - g_m1) * x1;
                gate_acc += (g_d1 * (float)((gq >> 4) & 0x03) - g_m1) * x2;
                gate_acc += (g_d1 * (float)((gq >> 6) & 0x03) - g_m1) * x3;

                up_acc += (u_d1 * (float)(uq & 0x03) - u_m1) * x0;
                up_acc += (u_d1 * (float)((uq >> 2) & 0x03) - u_m1) * x1;
                up_acc += (u_d1 * (float)((uq >> 4) & 0x03) - u_m1) * x2;
                up_acc += (u_d1 * (float)((uq >> 6) & 0x03) - u_m1) * x3;
            }
        }
    }

    // SwiGLU: act = (gate / (1 + exp(-gate))) * up
    float sw = gate_acc / (1.0f + native_exp(-gate_acc));
    act[r] = sw * up_acc;
}

// 4. Fused Q3_K MatMul com Soma Residual Direta (Sem Buffer Intermediario)
// Usado tanto para Attn Output quanto para FFN Down
__kernel void k_matmul_q3_k_residual_add(
    __global float* x_residual,
    __global const float* act_in,
    __global const uchar* weights_vram,
    ulong byte_offset,
    int out_dim,
    int in_dim
) {
    int r = get_global_id(0);
    if (r >= out_dim) return;

    int blocks_per_row = in_dim / 256;
    ulong row_stride_bytes = (ulong)blocks_per_row * 110ul;
    __global const uchar* row_ptr = weights_vram + byte_offset + (ulong)r * row_stride_bytes;

    float row_sum = 0.0f;

    for (int b = 0; b < blocks_per_row; b++) {
        __global const uchar* block_ptr = row_ptr + (ulong)b * 110ul;

        ushort d_raw = (ushort)block_ptr[108] | ((ushort)block_ptr[109] << 8);
        float d = half_to_float(d_raw);

        __global const uchar* hmask  = block_ptr;
        __global const uchar* qs     = block_ptr + 32;
        __global const uchar* scales = block_ptr + 96;
        int x_base = b * 256;

        for (int is = 0; is < 16; is++) {
            int byte_idx = (is * 6) / 8;
            int bit_off  = (is * 6) % 8;
            ushort two_bytes = (ushort)scales[byte_idx] | ((ushort)scales[min(byte_idx + 1, 11)] << 8);
            int sc_int = ((two_bytes >> bit_off) & 0x3F) - 32;
            float dl = d * (float)sc_int;

            int qs_off = is * 4;
            int x_off  = x_base + is * 16;

            for (int l = 0; l < 4; l++) {
                uchar q = qs[qs_off + l];
                int weight_idx = is * 16 + l * 4;

                uchar hm0 = (hmask[(weight_idx + 0) / 8] >> ((weight_idx + 0) % 8)) & 1;
                uchar hm1 = (hmask[(weight_idx + 1) / 8] >> ((weight_idx + 1) % 8)) & 1;
                uchar hm2 = (hmask[(weight_idx + 2) / 8] >> ((weight_idx + 2) % 8)) & 1;
                uchar hm3 = (hmask[(weight_idx + 3) / 8] >> ((weight_idx + 3) % 8)) & 1;

                float w0 = dl * (float)(((int)(q & 0x03) | ((int)hm0 << 2)) - 4);
                float w1 = dl * (float)(((int)((q >> 2) & 0x03) | ((int)hm1 << 2)) - 4);
                float w2 = dl * (float)(((int)((q >> 4) & 0x03) | ((int)hm2 << 2)) - 4);
                float w3 = dl * (float)(((int)((q >> 6) & 0x03) | ((int)hm3 << 2)) - 4);

                row_sum += w0 * act_in[x_off + l * 4 + 0];
                row_sum += w1 * act_in[x_off + l * 4 + 1];
                row_sum += w2 * act_in[x_off + l * 4 + 2];
                row_sum += w3 * act_in[x_off + l * 4 + 3];
            }
        }
    }
    // Fusao direta no vetor residual x!
    x_residual[r] += row_sum;
}
