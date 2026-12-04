// ==============================================================================
// GPU-LLM-005 FASE E2: OPERADORES FUNDIDOS MULTI-WORKGROUP (AMD RDNA2 gfx1032)
// QKV Fused + Gate-Up-SwiGLU Fused com Baixa Pressão de VGPR e Sincronização por Fases
// ==============================================================================

// Conversão IEEE 754 Float16 para Float32 com expoente com sinal (evita underflow em subnormais)
inline float half_to_float(ushort h) {
    uint sign = ((uint)h & 0x8000u) << 16;
    int exp   = ((int)h & 0x7C00) >> 10;
    uint mant = ((uint)h & 0x03FFu);
    if (exp == 0) {
        if (mant == 0) return as_float(sign);
        while ((mant & 0x0400u) == 0) { 
            mant <<= 1; 
            exp--; 
        }
        exp++;
        mant &= ~0x0400u;
    } else if (exp == 31) {
        return as_float(sign | 0x7F800000u | (mant << 13));
    }
    exp = exp + (127 - 15);
    return as_float(sign | ((uint)exp << 23) | (mant << 13));
}

// Produto escalar Q8_0 por linha desenrolado (32 bytes por bloco)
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

// ==============================================================================
// 1. QKV FUSED MULTI-WORKGROUP (E2)
// Total de linhas: 2048 (Q) + 256 (K) + 256 (V) = 2560 linhas
// ==============================================================================

// Variante A: Grid-Stride (permite grids fixos como 14 WG x 256 th ou 28 WG x 128 th)
__kernel void k_matmul_qkv_fused_e2_grid(
    __global float* q_out,
    __global float* k_out,
    __global float* v_out,
    __global const float* x,
    __global const uchar* weights_vram,
    ulong off_q,
    ulong off_k,
    ulong off_v,
    int in_dim
) {
    int gid = get_global_id(0);
    int gsize = get_global_size(0);
    ulong row_bytes = (ulong)(in_dim / 32) * 34ul;

    for (int row = gid; row < 2560; row += gsize) {
        if (row < 2048) {
            ulong off = off_q + (ulong)row * row_bytes;
            q_out[row] = dot_q8_row(weights_vram, off, x, in_dim);
        } else if (row < 2304) {
            int k_idx = row - 2048;
            ulong off = off_k + (ulong)k_idx * row_bytes;
            k_out[k_idx] = dot_q8_row(weights_vram, off, x, in_dim);
        } else {
            int v_idx = row - 2304;
            ulong off = off_v + (ulong)v_idx * row_bytes;
            v_out[v_idx] = dot_q8_row(weights_vram, off, x, in_dim);
        }
    }
}

// Variante B: 1 thread por linha direta (2560 threads) com Workgroup configurável (64, 128, 256)
__kernel void k_matmul_qkv_fused_e2_exact(
    __global float* q_out,
    __global float* k_out,
    __global float* v_out,
    __global const float* x,
    __global const uchar* weights_vram,
    ulong off_q,
    ulong off_k,
    ulong off_v,
    int in_dim
) {
    int gid = get_global_id(0);
    if (gid >= 2560) return;

    ulong row_bytes = (ulong)(in_dim / 32) * 34ul;
    if (gid < 2048) {
        ulong off = off_q + (ulong)gid * row_bytes;
        q_out[gid] = dot_q8_row(weights_vram, off, x, in_dim);
    } else if (gid < 2304) {
        int k_idx = gid - 2048;
        ulong off = off_k + (ulong)k_idx * row_bytes;
        k_out[k_idx] = dot_q8_row(weights_vram, off, x, in_dim);
    } else {
        int v_idx = gid - 2304;
        ulong off = off_v + (ulong)v_idx * row_bytes;
        v_out[v_idx] = dot_q8_row(weights_vram, off, x, in_dim);
    }
}

// ==============================================================================
// 2. GATE-UP-SWIGLU FUSED MULTI-WORKGROUP (E2)
// Total de linhas: 5632
// Otimização: Reutilização sequencial de registradores (VGPR reuse) para evitar
// a queda de ocupação detectada no DEF-001 da Fase C.
// ==============================================================================

// Variante A: Grid-Stride com reúso de registradores
__kernel void k_fused_gate_up_swiglu_e2_grid(
    __global float* ffn_act,
    __global const float* x,
    __global const uchar* weights_vram,
    ulong off_gate,
    ulong off_up,
    int in_dim,
    int hidden_dim
) {
    int gid = get_global_id(0);
    int gsize = get_global_size(0);
    ulong row_bytes = (ulong)(in_dim / 32) * 34ul;

    for (int row = gid; row < hidden_dim; row += gsize) {
        // Passo 1: Calcular Gate
        ulong off_g = off_gate + (ulong)row * row_bytes;
        float g_val = dot_q8_row(weights_vram, off_g, x, in_dim);
        float sw = g_val / (1.0f + native_exp(-g_val));

        // Passo 2: Calcular Up com registradores reciclados
        ulong off_u = off_up + (ulong)row * row_bytes;
        float u_val = dot_q8_row(weights_vram, off_u, x, in_dim);

        // Passo 3: Produto SwiGLU
        ffn_act[row] = sw * u_val;
    }
}

// Variante B: 1 thread por linha direta (5632 threads) com reúso de registradores
__kernel void k_fused_gate_up_swiglu_e2_exact(
    __global float* ffn_act,
    __global const float* x,
    __global const uchar* weights_vram,
    ulong off_gate,
    ulong off_up,
    int in_dim,
    int hidden_dim
) {
    int row = get_global_id(0);
    if (row >= hidden_dim) return;

    ulong row_bytes = (ulong)(in_dim / 32) * 34ul;

    // Passo 1: Gate
    ulong off_g = off_gate + (ulong)row * row_bytes;
    float g_val = dot_q8_row(weights_vram, off_g, x, in_dim);
    float sw = g_val / (1.0f + native_exp(-g_val));

    // Passo 2: Up
    ulong off_u = off_up + (ulong)row * row_bytes;
    float u_val = dot_q8_row(weights_vram, off_u, x, in_dim);

    // Passo 3: Produto final
    ffn_act[row] = sw * u_val;
}
