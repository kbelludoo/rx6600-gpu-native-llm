// OpenCL C 2.0 Kernels para F1.2B: RMSNorm Real via Device-Side Enqueue
// Alvo: AMD Radeon RX 6600 (Driver 3652.0)
// Compilado com -cl-std=CL2.0

// Operador Real de RMSNorm
kernel void op_rmsnorm_real(
    global float* out,
    global const float* in,
    global const uchar* weights_vram,
    ulong byte_offset,
    int dim
) {
    int gid = get_global_id(0);
    if (gid >= dim) return;

    global const float* w = (global const float*)(weights_vram + byte_offset);

    float sum_sq = 0.0f;
    for (int i = 0; i < dim; i++) {
        sum_sq += in[i] * in[i];
    }
    float scale = rsqrt((sum_sq / (float)dim) + 1e-5f);

    out[gid] = in[gid] * scale * w[gid];
}

// Controlador GPU que dispara o RMSNorm Real
kernel void parent_rmsnorm_start(
    global float* out,
    global const float* in,
    global const uchar* weights_vram,
    ulong byte_offset,
    int dim,
    global int* status_out
) {
    if (get_global_id(0) == 0) {
        queue_t q = get_default_queue();
        ndrange_t r = ndrange_1D(dim, 64);
        
        int err = enqueue_kernel(q, CLK_ENQUEUE_FLAGS_WAIT_KERNEL, r,
            ^{ op_rmsnorm_real(out, in, weights_vram, byte_offset, dim); });
            
        status_out[0] = err;
    }
}
