// ==============================================================================
// CONFRONTO FINAL: CARGA COMPLETA PARALELIZADA DE FORMA REAL NA GPU
// ==============================================================================

#define DB_SIZE 100000
#define AI_DIM 64
#define AI_CYCLES 100

// Ingestão Paralela nos Compute Units da GPU
__kernel void pipeline_step1_db_ingest(
    __global uint* db_keys,
    __global float* db_values,
    __global float* partial_sums
) {
    uint gid = get_global_id(0);
    uint lid = get_local_id(0);
    uint group_id = get_group_id(0);

    __local float local_acc[256];
    local_acc[lid] = 0.0f;

    if (gid < DB_SIZE) {
        db_keys[gid] = gid + 1000;
        float v = (float)(gid % 100) * 1.5f;
        db_values[gid] = v;
        if (v > 50.0f && v < 75.0f) {
            local_acc[lid] = v;
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    for (uint s = 128; s > 0; s >>= 1) {
        if (lid < s) local_acc[lid] += local_acc[lid + s];
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (lid == 0) {
        partial_sums[group_id] = local_acc[0];
    }
}

// Pipeline de IA Paralelo (64 threads calculando a camada neural em paralelo)
__kernel void pipeline_step2_ai_neural(
    __global float* current_state,
    __global float* next_state,
    __global const float* ai_weights,
    __global const float* ai_bias
) {
    uint o = get_global_id(0);
    if (o >= AI_DIM) return;

    for (int cycle = 0; cycle < AI_CYCLES; cycle++) {
        float sum = ai_bias[o];
        int w_offset = o * AI_DIM;
        for (int i = 0; i < AI_DIM; i++) {
            sum += current_state[i] * ai_weights[w_offset + i];
        }
        // GELU
        float x = sum;
        next_state[o] = 0.5f * x * (1.0f + tanh(0.79788456f * (x + 0.044715f * x * x * x)));
        barrier(CLK_GLOBAL_MEM_FENCE);

        current_state[o] = next_state[o] * 0.99f + 0.01f;
        barrier(CLK_GLOBAL_MEM_FENCE);
    }
}

// Commit no VFS em VRAM
__kernel void pipeline_step3_vfs_commit(
    __global const float* current_state,
    __global float* vram_fs_blocks
) {
    uint gid = get_global_id(0);
    if (gid >= 256) return;
    vram_fs_blocks[gid] = current_state[gid % AI_DIM] * (float)(gid + 1);
}
