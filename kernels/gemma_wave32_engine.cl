// ==============================================================================
// MOTOR OPENCL GEMMA 4 E2B DEFINITIVO (ROCm / WAVE32 FUSED ENGINE)
// AMD Radeon RX 6600 (RDNA2 - gfx1032) - Zero CPU Overhead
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

// 1. MatMul Q2_K Wave32 Coalescido com Cargas uint32
__kernel __attribute__((reqd_work_group_size(32, 1, 1)))
void k_matmul_q2_k_coalesced(
    __global float* y,
    __global const float* x,
    __global const uchar* weights_vram,
    ulong byte_offset,
    int out_dim,
    int in_dim
) {
    int row = get_group_id(0);
    if (row >= out_dim) return;

    int tid   = get_local_id(0); // 0 .. 31
    int b_sub = tid >> 4;        // 0 (threads 0..15), 1 (threads 16..31)
    int is    = tid & 15;        // 0 .. 15

    int blocks_per_row = in_dim / 256;
    ulong row_stride = (ulong)blocks_per_row * 84ul;
    __global const uchar* row_ptr = weights_vram + byte_offset + (ulong)row * row_stride;

    float my_sum = 0.0f;

    for (int b = 0; b < blocks_per_row; b += 2) {
        int cur_b = b + b_sub;
        if (cur_b < blocks_per_row) {
            __global const uchar* block_ptr = row_ptr + (ulong)cur_b * 84ul;

            ushort d_raw    = (ushort)block_ptr[80] | ((ushort)block_ptr[81] << 8);
            ushort dmin_raw = (ushort)block_ptr[82] | ((ushort)block_ptr[83] << 8);
            float d    = half_to_float(d_raw);
            float dmin = half_to_float(dmin_raw);

            uchar sc_byte = block_ptr[is];
            float dl = d * (float)(sc_byte & 0x0F);
            float ml = dmin * (float)(sc_byte >> 4);

            __global const uint* qs32 = (__global const uint*)(block_ptr + 16);
            uint q_val = qs32[is];

            int x_offset = cur_b * 256 + is * 16;

            #pragma unroll 4
            for (int k = 0; k < 4; k++) {
                uchar q_byte = (uchar)((q_val >> (k * 8)) & 0xFF);
                my_sum += (dl * (float)(q_byte & 0x03) - ml) * x[x_offset + k * 4 + 0];
                my_sum += (dl * (float)((q_byte >> 2) & 0x03) - ml) * x[x_offset + k * 4 + 1];
                my_sum += (dl * (float)((q_byte >> 4) & 0x03) - ml) * x[x_offset + k * 4 + 2];
                my_sum += (dl * (float)((q_byte >> 6) & 0x03) - ml) * x[x_offset + k * 4 + 3];
            }
        }
    }

    __local float lmem[32];
    lmem[tid] = my_sum;
    barrier(CLK_LOCAL_MEM_FENCE);

    if (tid < 16) lmem[tid] += lmem[tid + 16];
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

// 1.1 MatMul Fundido Q + K Wave32 (0..q_rows-1 -> q_out, q_rows..total-1 -> k_out)
__kernel __attribute__((reqd_work_group_size(32, 1, 1)))
void k_matmul_qk_fused(
    __global float* q_out,
    __global float* k_out,
    __global const float* x,
    __global const uchar* weights_vram,
    ulong q_offset,
    ulong k_offset,
    int q_rows,
    int k_rows,
    int in_dim
) {
    int gid = get_group_id(0);
    if (gid >= (q_rows + k_rows)) return;

    int tid   = get_local_id(0);
    int b_sub = tid >> 4;
    int is    = tid & 15;

    int blocks_per_row = in_dim / 256;
    ulong row_stride = (ulong)blocks_per_row * 84ul;

    ulong cur_offset;
    int cur_row;
    bool is_q = (gid < q_rows);

    if (is_q) {
        cur_offset = q_offset;
        cur_row    = gid;
    } else {
        cur_offset = k_offset;
        cur_row    = gid - q_rows;
    }

    __global const uchar* row_ptr = weights_vram + cur_offset + (ulong)cur_row * row_stride;

    float my_sum = 0.0f;

    for (int b = 0; b < blocks_per_row; b += 2) {
        int cur_b = b + b_sub;
        if (cur_b < blocks_per_row) {
            __global const uchar* block_ptr = row_ptr + (ulong)cur_b * 84ul;

            ushort d_raw    = (ushort)block_ptr[80] | ((ushort)block_ptr[81] << 8);
            ushort dmin_raw = (ushort)block_ptr[82] | ((ushort)block_ptr[83] << 8);
            float d    = half_to_float(d_raw);
            float dmin = half_to_float(dmin_raw);

            uchar sc_byte = block_ptr[is];
            float dl = d * (float)(sc_byte & 0x0F);
            float ml = dmin * (float)(sc_byte >> 4);

            __global const uint* qs32 = (__global const uint*)(block_ptr + 16);
            uint q_val = qs32[is];

            int x_offset = cur_b * 256 + is * 16;

            #pragma unroll 4
            for (int k = 0; k < 4; k++) {
                uchar q_byte = (uchar)((q_val >> (k * 8)) & 0xFF);
                my_sum += (dl * (float)(q_byte & 0x03) - ml) * x[x_offset + k * 4 + 0];
                my_sum += (dl * (float)((q_byte >> 2) & 0x03) - ml) * x[x_offset + k * 4 + 1];
                my_sum += (dl * (float)((q_byte >> 4) & 0x03) - ml) * x[x_offset + k * 4 + 2];
                my_sum += (dl * (float)((q_byte >> 6) & 0x03) - ml) * x[x_offset + k * 4 + 3];
            }
        }
    }

    __local float lmem[32];
    lmem[tid] = my_sum;
    barrier(CLK_LOCAL_MEM_FENCE);

    if (tid < 16) lmem[tid] += lmem[tid + 16];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (tid < 8)  lmem[tid] += lmem[tid + 8];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (tid < 4)  lmem[tid] += lmem[tid + 4];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (tid < 2)  lmem[tid] += lmem[tid + 2];
    barrier(CLK_LOCAL_MEM_FENCE);

    if (tid == 0) {
        float res = lmem[0] + lmem[1];
        if (is_q) {
            q_out[cur_row] = res;
        } else {
            k_out[cur_row] = res;
        }
    }
}

// 2. MatMul Q3_K com Acumulacao Residual Direta (Funde MatMul + x[row] += out)
__kernel __attribute__((reqd_work_group_size(32, 1, 1)))
void k_matmul_q3_k_accum(
    __global float* accum_x,
    __global const float* x,
    __global const uchar* weights_vram,
    ulong byte_offset,
    int out_dim,
    int in_dim
) {
    int row = get_group_id(0);
    if (row >= out_dim) return;

    int tid = get_local_id(0);
    int is       = tid >> 1; // 0 .. 15
    int sub_part = tid & 1;  // 0 ou 1

    int blocks_per_row = in_dim / 256;
    ulong row_stride_bytes = (ulong)blocks_per_row * 110ul;
    __global const uchar* row_ptr = weights_vram + byte_offset + (ulong)row * row_stride_bytes;

    float my_sum = 0.0f;

    for (int b = 0; b < blocks_per_row; b++) {
        __global const uchar* block_ptr = row_ptr + (ulong)b * 110ul;

        ushort d_raw = (ushort)block_ptr[108] | ((ushort)block_ptr[109] << 8);
        float d = half_to_float(d_raw);

        __global const uchar* hmask  = block_ptr;
        __global const uchar* qs     = block_ptr + 32;
        __global const uchar* scales = block_ptr + 96;
        int x_base = b * 256;

        int byte_idx = (is * 6) / 8;
        int bit_off  = (is * 6) % 8;
        ushort two_bytes = (ushort)scales[byte_idx] | ((ushort)scales[min(byte_idx + 1, 11)] << 8);
        int sc_int = ((two_bytes >> bit_off) & 0x3F) - 32;
        float dl = d * (float)sc_int;

        int qs_off = is * 4 + sub_part * 2;
        int x_off  = x_base + is * 16 + sub_part * 8;
        int base_weight = is * 16 + sub_part * 8;

        #pragma unroll 2
        for (int l = 0; l < 2; l++) {
            uchar q = qs[qs_off + l];
            int weight_idx = base_weight + l * 4;

            uchar hm0 = (hmask[(weight_idx + 0) / 8] >> ((weight_idx + 0) % 8)) & 1;
            uchar hm1 = (hmask[(weight_idx + 1) / 8] >> ((weight_idx + 1) % 8)) & 1;
            uchar hm2 = (hmask[(weight_idx + 2) / 8] >> ((weight_idx + 2) % 8)) & 1;
            uchar hm3 = (hmask[(weight_idx + 3) / 8] >> ((weight_idx + 3) % 8)) & 1;

            float w0 = dl * (float)(((int)(q & 0x03) | ((int)hm0 << 2)) - 4);
            float w1 = dl * (float)(((int)((q >> 2) & 0x03) | ((int)hm1 << 2)) - 4);
            float w2 = dl * (float)(((int)((q >> 4) & 0x03) | ((int)hm2 << 2)) - 4);
            float w3 = dl * (float)(((int)((q >> 6) & 0x03) | ((int)hm3 << 2)) - 4);

            my_sum += w0 * x[x_off + l * 4 + 0];
            my_sum += w1 * x[x_off + l * 4 + 1];
            my_sum += w2 * x[x_off + l * 4 + 2];
            my_sum += w3 * x[x_off + l * 4 + 3];
        }
    }

    __local float lmem[32];
    lmem[tid] = my_sum;
    barrier(CLK_LOCAL_MEM_FENCE);

    if (tid < 16) lmem[tid] += lmem[tid + 16];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (tid < 8)  lmem[tid] += lmem[tid + 8];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (tid < 4)  lmem[tid] += lmem[tid + 4];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (tid < 2)  lmem[tid] += lmem[tid + 2];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (tid == 0) {
        accum_x[row] += (lmem[0] + lmem[1]);
    }
}

// 3. MatMul Q4_K Wave32 Pleno (V Projection: 1536 -> 256)
__kernel __attribute__((reqd_work_group_size(32, 1, 1)))
void k_matmul_q4_k_wave32(
    __global float* y,
    __global const float* x,
    __global const uchar* weights_vram,
    ulong byte_offset,
    int out_dim,
    int in_dim
) {
    int row = get_group_id(0);
    if (row >= out_dim) return;

    int tid = get_local_id(0);
    int j    = tid >> 2; // 0 .. 7
    int part = tid & 3;  // 0 .. 3

    int blocks_per_row = in_dim / 256;
    ulong row_stride_bytes = (ulong)blocks_per_row * 144ul;
    __global const uchar* row_ptr = weights_vram + byte_offset + (ulong)row * row_stride_bytes;

    float my_sum = 0.0f;

    for (int b = 0; b < blocks_per_row; b++) {
        __global const uchar* block_ptr = row_ptr + (ulong)b * 144ul;

        ushort d_raw    = (ushort)block_ptr[0] | ((ushort)block_ptr[1] << 8);
        ushort dmin_raw = (ushort)block_ptr[2] | ((ushort)block_ptr[3] << 8);
        float d    = half_to_float(d_raw);
        float dmin = half_to_float(dmin_raw);

        __global const uchar* scales_ptr = block_ptr + 4;
        __global const uchar* qs_ptr     = block_ptr + 16;
        int x_base = b * 256;

        uchar sc = (j < 4) ? (scales_ptr[j] & 63) : ((scales_ptr[j + 4] & 0x0F) | ((scales_ptr[j - 4] >> 6) << 4));
        uchar m  = (j < 4) ? (scales_ptr[j + 4] & 63) : ((scales_ptr[j + 4] >> 4) | ((scales_ptr[j] >> 6) << 4));
        float d1 = d * (float)sc;
        float m1 = dmin * (float)m;

        int qs_off = j * 16 + part * 4;
        int x_off  = x_base + j * 32 + part * 8;

        #pragma unroll 4
        for (int l = 0; l < 4; l++) {
            uchar q = qs_ptr[qs_off + l];
            my_sum += (d1 * (float)(q & 0x0F) - m1) * x[x_off + l * 2 + 0];
            my_sum += (d1 * (float)(q >> 4) - m1) * x[x_off + l * 2 + 1];
        }
    }

    __local float lmem[32];
    lmem[tid] = my_sum;
    barrier(CLK_LOCAL_MEM_FENCE);

    if (tid < 16) lmem[tid] += lmem[tid + 16];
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

// 4. Kernel Fundido Wave32: FFN Gate + Up + SwiGLU em 1 Único Despacho
__kernel __attribute__((reqd_work_group_size(32, 1, 1)))
void k_fused_gate_up_swiglu(
    __global float* act_out,
    __global const float* x,
    __global const uchar* weights_vram,
    ulong gate_offset,
    ulong up_offset,
    int out_dim,
    int in_dim
) {
    int row = get_group_id(0);
    if (row >= out_dim) return;

    int tid   = get_local_id(0); // 0 .. 31
    int b_sub = tid >> 4;        // 0 ou 1
    int is    = tid & 15;        // 0 .. 15

    int blocks_per_row = in_dim / 256;
    ulong row_stride = (ulong)blocks_per_row * 84ul;
    __global const uchar* g_row_ptr = weights_vram + gate_offset + (ulong)row * row_stride;
    __global const uchar* u_row_ptr = weights_vram + up_offset   + (ulong)row * row_stride;

    float sum_g = 0.0f;
    float sum_u = 0.0f;

    for (int b = 0; b < blocks_per_row; b += 2) {
        int cur_b = b + b_sub;
        if (cur_b < blocks_per_row) {
            __global const uchar* g_blk = g_row_ptr + (ulong)cur_b * 84ul;
            __global const uchar* u_blk = u_row_ptr + (ulong)cur_b * 84ul;

            ushort gd_raw  = (ushort)g_blk[80] | ((ushort)g_blk[81] << 8);
            ushort gm_raw  = (ushort)g_blk[82] | ((ushort)g_blk[83] << 8);
            float gd       = half_to_float(gd_raw);
            float gm       = half_to_float(gm_raw);
            uchar g_sc     = g_blk[is];
            float g_dl     = gd * (float)(g_sc & 0x0F);
            float g_ml     = gm * (float)(g_sc >> 4);

            ushort ud_raw  = (ushort)u_blk[80] | ((ushort)u_blk[81] << 8);
            ushort um_raw  = (ushort)u_blk[82] | ((ushort)u_blk[83] << 8);
            float ud       = half_to_float(ud_raw);
            float um       = half_to_float(um_raw);
            uchar u_sc     = u_blk[is];
            float u_dl     = ud * (float)(u_sc & 0x0F);
            float u_ml     = um * (float)(u_sc >> 4);

            uint g_qval = ((__global const uint*)(g_blk + 16))[is];
            uint u_qval = ((__global const uint*)(u_blk + 16))[is];

            int x_offset = cur_b * 256 + is * 16;

            #pragma unroll 4
            for (int k = 0; k < 4; k++) {
                uchar gq = (uchar)((g_qval >> (k * 8)) & 0xFF);
                uchar uq = (uchar)((u_qval >> (k * 8)) & 0xFF);

                float x0 = x[x_offset + k * 4 + 0];
                float x1 = x[x_offset + k * 4 + 1];
                float x2 = x[x_offset + k * 4 + 2];
                float x3 = x[x_offset + k * 4 + 3];

                sum_g += (g_dl * (float)(gq & 0x03) - g_ml) * x0;
                sum_g += (g_dl * (float)((gq >> 2) & 0x03) - g_ml) * x1;
                sum_g += (g_dl * (float)((gq >> 4) & 0x03) - g_ml) * x2;
                sum_g += (g_dl * (float)((gq >> 6) & 0x03) - g_ml) * x3;

                sum_u += (u_dl * (float)(uq & 0x03) - u_ml) * x0;
                sum_u += (u_dl * (float)((uq >> 2) & 0x03) - u_ml) * x1;
                sum_u += (u_dl * (float)((uq >> 4) & 0x03) - u_ml) * x2;
                sum_u += (u_dl * (float)((uq >> 6) & 0x03) - u_ml) * x3;
            }
        }
    }

    __local float lmem_g[32];
    __local float lmem_u[32];
    lmem_g[tid] = sum_g;
    lmem_u[tid] = sum_u;
    barrier(CLK_LOCAL_MEM_FENCE);

    if (tid < 16) {
        lmem_g[tid] += lmem_g[tid + 16];
        lmem_u[tid] += lmem_u[tid + 16];
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (tid < 8) {
        lmem_g[tid] += lmem_g[tid + 8];
        lmem_u[tid] += lmem_u[tid + 8];
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (tid < 4) {
        lmem_g[tid] += lmem_g[tid + 4];
        lmem_u[tid] += lmem_u[tid + 4];
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (tid < 2) {
        lmem_g[tid] += lmem_g[tid + 2];
        lmem_u[tid] += lmem_u[tid + 2];
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (tid == 0) {
        float final_g = lmem_g[0] + lmem_g[1];
        float final_u = lmem_u[0] + lmem_u[1];
        float sw = final_g / (1.0f + native_exp(-final_g));
        act_out[row] = sw * final_u;
    }
}

// 5. Gemma RMSNorm Wave32 Cooperativo
__kernel __attribute__((reqd_work_group_size(32, 1, 1)))
void k_rmsnorm(
    __global float* out,
    __global const float* in,
    __global const uchar* weights_vram,
    ulong byte_offset,
    int dim
) {
    int tid = get_local_id(0); // 0 .. 31
    __global const float* w = (__global const float*)(weights_vram + byte_offset);

    int items_per_thread = dim / 32;
    int base_idx = tid * items_per_thread;

    float local_sum_sq = 0.0f;
    for (int i = 0; i < items_per_thread; i++) {
        float val = in[base_idx + i];
        local_sum_sq += val * val;
    }

    __local float lmem[32];
    lmem[tid] = local_sum_sq;
    barrier(CLK_LOCAL_MEM_FENCE);

    if (tid < 16) lmem[tid] += lmem[tid + 16];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (tid < 8)  lmem[tid] += lmem[tid + 8];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (tid < 4)  lmem[tid] += lmem[tid + 4];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (tid < 2)  lmem[tid] += lmem[tid + 2];
    barrier(CLK_LOCAL_MEM_FENCE);

    __local float scale;
    if (tid == 0) {
        float total_sq = lmem[0] + lmem[1];
        scale = rsqrt((total_sq / (float)dim) + 1e-6f);
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    float s = scale;
    for (int i = 0; i < items_per_thread; i++) {
        int idx = base_idx + i;
        out[idx] = in[idx] * s * (1.0f + w[idx]);
    }
}
