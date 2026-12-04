// OpenCL C 2.0 Kernels para F1.0: Cadeia Descendente Filho-para-Filho (True Child-to-Child Enqueue)
// Cada filho despacha o proximo filho com base no estado em VRAM, sem retorno a CPU
// Compilado obrigatoriamente com: -cl-std=CL2.0

// Estrutura de estado em VRAM
typedef struct {
    int current_stage;
    int max_stages;
    int stop_flag;
    int total_dispatches;
} ChainState;

// Declaracao antecipada do bloco de trabalho do filho recursivo/descendente
kernel void recursive_child(global ChainState* state, global int* sentinels, int current_depth);

// Kernel de trabalho do filho
kernel void recursive_child(global ChainState* state, global int* sentinels, int current_depth) {
    if (get_global_id(0) == 0) {
        // 1. Grava sentinela identificavel da etapa atual: sentinels[depth] = (depth + 1) * 111
        sentinels[current_depth] = (current_depth + 1) * 111;
        
        // 2. Atualiza estado na VRAM
        state->current_stage = current_depth + 1;
        atomic_inc(&state->total_dispatches);

        // 3. Avalia condicao de continuacao ou parada diretamente na GPU
        if (state->current_stage < state->max_stages && state->stop_flag == 0) {
            queue_t q = get_default_queue();
            ndrange_t r = ndrange_1D(1, 1);
            int next_depth = current_depth + 1;
            
            // O PROPRIO FILHO ENFILEIRA O PROXIMO FILHO!
            int err = enqueue_kernel(q, CLK_ENQUEUE_FLAGS_WAIT_KERNEL, r,
                ^{ recursive_child(state, sentinels, next_depth); });
                
            if (err != CLK_SUCCESS) {
                state->stop_flag = err; // Registra erro caso ocorra falha de fila
            }
        }
    }
}

// Kernel Pai Start (disparado uma unica vez pela CPU)
kernel void parent_chain_start(global ChainState* state, global int* sentinels) {
    if (get_global_id(0) == 0) {
        queue_t q = get_default_queue();
        ndrange_t r = ndrange_1D(1, 1);
        
        // Dispara o primeiro filho (depth = 0)
        int err = enqueue_kernel(q, CLK_ENQUEUE_FLAGS_WAIT_KERNEL, r,
            ^{ recursive_child(state, sentinels, 0); });
            
        if (err != CLK_SUCCESS) {
            state->stop_flag = err;
        }
    }
}
