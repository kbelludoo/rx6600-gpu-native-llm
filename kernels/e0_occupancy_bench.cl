// ==============================================================================
// E0: KERNEL DE MICRO-BENCHMARK DE CONCORRÊNCIA E OCUPAÇÃO DE CUs / WGPs
// Hardware: AMD Radeon RX 6600 (RDNA2 gfx1032, 28 CUs reportadas)
// ==============================================================================

// Cada workgroup executa exatamente a mesma quantidade de trabalho aritmético
// isolado (FP32 FMA / ALU intensivo) sobre memória local (LDS) e registradores.
// Se N workgroups executarem simultaneamente em CUs físicas distintas,
// a latência total T(N) para N <= 28 será quase constante em relação a T(1),
// comprovando paralelismo físico real de hardware.

__kernel void k_cu_concurrency_stress(
    __global float* output_vram,
    int iterations
) {
    int gid = get_global_id(0);
    int lid = get_local_id(0);
    int wid = get_group_id(0);

    __local float l_accum[256];
    
    // Inicialização da LDS
    float a = (float)(lid + 1) * 0.001f;
    float b = (float)(wid + 1) * 0.002f;
    float c = 0.5f;

    // Loop intensivo de FMA para ocupar ALUs do SIMD
    #pragma unroll 4
    for (int it = 0; it < iterations; it++) {
        a = mad(a, b, c);
        b = mad(b, c, a);
        c = mad(c, a, b);
    }

    l_accum[lid] = a + b + c;
    barrier(CLK_LOCAL_MEM_FENCE);

    // Redução local simples
    if (lid == 0) {
        float sum = 0.0f;
        for (int i = 0; i < 256; i++) {
            sum += l_accum[i];
        }
        output_vram[wid] = sum;
    }
}
