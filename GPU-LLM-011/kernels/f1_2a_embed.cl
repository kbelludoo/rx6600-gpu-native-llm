// OpenCL C 2.0 Kernels para F1.2A: Embedding Real disparado via Device-Side Enqueue
// Alvo: AMD Radeon RX 6600 (OpenCL C 2.0, driver 3652.0)
// Compilado obrigatoriamente com: -cl-std=CL2.0

#define DIM 2048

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

// Operador Real de Embedding
kernel void op_embed_real(
    global float* x,
    global const uchar* weights_vram,
    ulong embed_offset,
    global const int* token_id_ptr
) {
    int gid = get_global_id(0);
    if (gid >= DIM) return;

    int token_id = *token_id_ptr;
    int block_idx = gid / 32;
    int sub_idx   = gid % 32;

    ulong row_bytes = (ulong)(DIM / 32) * 34ul;
    ulong block_offset = embed_offset + ((ulong)token_id * row_bytes) + ((ulong)block_idx * 34ul);
    global const uchar* bptr = weights_vram + block_offset;
    ushort d_raw = (ushort)bptr[0] | ((ushort)bptr[1] << 8);
    float d = half_to_float(d_raw);
    global const char* qs = (global const char*)(bptr + 2);

    x[gid] = d * (float)qs[sub_idx];
}

// Controlador GPU que dispara o Embedding Real
kernel void parent_embed_start(
    global float* x,
    global const uchar* weights_vram,
    ulong embed_offset,
    global const int* token_id_ptr,
    global int* status_out
) {
    if (get_global_id(0) == 0) {
        queue_t q = get_default_queue();
        ndrange_t r = ndrange_1D(DIM, 64); // 2048 work-items, workgroup 64
        
        int err = enqueue_kernel(q, CLK_ENQUEUE_FLAGS_WAIT_KERNEL, r,
            ^{ op_embed_real(x, weights_vram, embed_offset, token_id_ptr); });
            
        status_out[0] = err;
    }
}
