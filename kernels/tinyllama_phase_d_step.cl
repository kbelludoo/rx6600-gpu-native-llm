// ==============================================================================
// KERNEL EXPERIMENTAL FASE D: PROTÓTIPO AUTOREGRESSIVO PERSISTENTE NA GPU
// D1 & D2: Execução com Barreira de Hardware Garantida dentro do Workgroup
// ==============================================================================

typedef struct {
    int current_step;
    int max_steps;
    int current_token;
    int eos_token;
    int total_tokens_generated;
} GpuAutoregressiveState;

__kernel void test_d1_d2_autoregressive_loop(
    __global GpuAutoregressiveState* state,
    __global int* token_history,          // [max_steps]
    __global float* synthetic_logits,      // [vocab_size]
    volatile __global int* barrier_count, // reservado
    volatile __global int* barrier_phase, // reservado
    int vocab_size,
    int num_groups
) {
    int gid = get_global_id(0);
    int lid = get_local_id(0);
    int local_size = get_local_size(0);

    __local float local_max_val[256];
    __local int   local_max_idx[256];

    // Thread 0 inicializa o histórico com o token de entrada
    if (gid == 0) {
        token_history[0] = state->current_token;
        state->total_tokens_generated = 0;
    }
    barrier(CLK_GLOBAL_MEM_FENCE | CLK_LOCAL_MEM_FENCE);

    int step = 0;
    int max_s = state->max_steps;
    int current_tok = state->current_token;

    // LAÇO AUTOREGRESSIVO PERSISTENTE NA GPU COM 1 DISPATCH
    while (step < max_s) {
        // 1. Simulação de computação paralela de logits (D1)
        for (int i = lid; i < vocab_size; i += local_size) {
            float v = sin((float)(i * 17 + current_tok * 31 + step * 13)) * 10.0f;
            if (i == (current_tok * 7 + step * 3 + 1) % vocab_size) {
                v += 50.0f;
            }
            synthetic_logits[i] = v;
        }

        // Barreira de hardware no CU: sincroniza 100% das threads
        barrier(CLK_GLOBAL_MEM_FENCE | CLK_LOCAL_MEM_FENCE);

        // 2. ArgMax Paralelo com Redução em LDS (D2)
        float my_max = -1.0e30f;
        int   my_idx = 0;
        for (int i = lid; i < vocab_size; i += local_size) {
            float val = synthetic_logits[i];
            if (val > my_max) {
                my_max = val;
                my_idx = i;
            }
        }

        local_max_val[lid] = my_max;
        local_max_idx[lid] = my_idx;
        barrier(CLK_LOCAL_MEM_FENCE);

        // Redução em árvore dentro do workgroup
        for (int s = local_size / 2; s > 0; s >>= 1) {
            if (lid < s) {
                if (local_max_val[lid + s] > local_max_val[lid]) {
                    local_max_val[lid] = local_max_val[lid + s];
                    local_max_idx[lid] = local_max_idx[lid + s];
                }
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }

        // Thread 0 atualiza a memória global
        if (lid == 0) {
            int next_token = local_max_idx[0];
            token_history[step + 1] = next_token;
            state->current_step = step + 1;
            state->current_token = next_token;
            state->total_tokens_generated = step + 1;
        }

        // Todas as threads leem o próximo token do LDS compartilhado
        current_tok = local_max_idx[0];
        step++;

        barrier(CLK_GLOBAL_MEM_FENCE | CLK_LOCAL_MEM_FENCE);

        // Todas as threads avaliam a mesma condição de parada uniformemente
        if (current_tok == state->eos_token) {
            break;
        }
    }
}
