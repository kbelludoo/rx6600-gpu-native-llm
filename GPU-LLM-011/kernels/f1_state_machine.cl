// OpenCL C 2.0 Kernels para F1.1: Maquina de Estados Autoregressiva Reduzida Resident na GPU
// Controla operadores por estagios (Embedding, Layers, RMSNorm, Logits/ArgMax, EOS check)
// Compilado com -cl-std=CL2.0

typedef struct {
    int current_token;
    int token_position;
    int max_tokens;
    int eos_token;
    int generation_finished;
    int dispatch_stage;      // 0: Embedding, 1: Layers, 2: ArgMax/Eval
    int total_gpu_dispatches;
} GpuAutoregressiveState;

// Declaracao antecipada
kernel void autoregressive_controller(global GpuAutoregressiveState* state, global int* token_history, global float* simulated_logits);

// Operador 1: Embedding artificial (gera representacao com base no current_token)
kernel void op_embedding(global GpuAutoregressiveState* state, global float* simulated_logits) {
    if (get_global_id(0) == 0) {
        simulated_logits[0] = (float)(state->current_token) * 1.5f;
    }
}

// Operador 2: Layers artificiais (transforma a representacao)
kernel void op_layers(global GpuAutoregressiveState* state, global float* simulated_logits) {
    if (get_global_id(0) == 0) {
        simulated_logits[0] = simulated_logits[0] + 10.0f;
    }
}

// Operador 3: ArgMax e Decisao de Proximo Token
kernel void op_argmax_decide(global GpuAutoregressiveState* state, global int* token_history, global float* simulated_logits) {
    if (get_global_id(0) == 0) {
        // Gera proximo token: simulando uma regra deterministica
        // Exemplo: se token atual for 42 e pos == 5, gera EOS (2), senao proximo = current_token + 1
        int next_tok = state->current_token + 1;
        if (state->token_position >= state->max_tokens - 1) {
            next_tok = state->eos_token;
        }

        // Atualiza historico e estado
        token_history[state->token_position] = next_tok;
        state->current_token = next_tok;
        state->token_position++;

        // Checa condicao de parada por EOS ou max_tokens
        if (next_tok == state->eos_token || state->token_position >= state->max_tokens) {
            state->generation_finished = 1;
        }
    }
}

// Controlador Principal: roda na GPU e agenda a proxima etapa ou o proximo token
kernel void autoregressive_controller(global GpuAutoregressiveState* state, global int* token_history, global float* simulated_logits) {
    if (get_global_id(0) == 0) {
        atomic_inc(&state->total_gpu_dispatches);

        if (state->generation_finished != 0) {
            return; // Termina execucao sem enfileirar novos filhos
        }

        queue_t q = get_default_queue();
        ndrange_t r = ndrange_1D(1, 1);

        if (state->dispatch_stage == 0) {
            // Estagio 0: Executa embedding e avanca para stage 1
            state->dispatch_stage = 1;
            enqueue_kernel(q, CLK_ENQUEUE_FLAGS_WAIT_KERNEL, r,
                ^{ op_embedding(state, simulated_logits); });
            // Re-enfileira controlador
            enqueue_kernel(q, CLK_ENQUEUE_FLAGS_WAIT_KERNEL, r,
                ^{ autoregressive_controller(state, token_history, simulated_logits); });
        }
        else if (state->dispatch_stage == 1) {
            // Estagio 1: Executa layers e avanca para stage 2
            state->dispatch_stage = 2;
            enqueue_kernel(q, CLK_ENQUEUE_FLAGS_WAIT_KERNEL, r,
                ^{ op_layers(state, simulated_logits); });
            // Re-enfileira controlador
            enqueue_kernel(q, CLK_ENQUEUE_FLAGS_WAIT_KERNEL, r,
                ^{ autoregressive_controller(state, token_history, simulated_logits); });
        }
        else if (state->dispatch_stage == 2) {
            // Estagio 2: Executa argmax, decide proximo token e reinicia para stage 0
            state->dispatch_stage = 0;
            enqueue_kernel(q, CLK_ENQUEUE_FLAGS_WAIT_KERNEL, r,
                ^{ op_argmax_decide(state, token_history, simulated_logits); });
            // Re-enfileira controlador para proximo token
            enqueue_kernel(q, CLK_ENQUEUE_FLAGS_WAIT_KERNEL, r,
                ^{ autoregressive_controller(state, token_history, simulated_logits); });
        }
    }
}

// Kernel Pai Start disparado 1 unica vez pela CPU
kernel void parent_autoregressive_start(global GpuAutoregressiveState* state, global int* token_history, global float* simulated_logits) {
    if (get_global_id(0) == 0) {
        queue_t q = get_default_queue();
        ndrange_t r = ndrange_1D(1, 1);
        enqueue_kernel(q, CLK_ENQUEUE_FLAGS_WAIT_KERNEL, r,
            ^{ autoregressive_controller(state, token_history, simulated_logits); });
    }
}
