// ==============================================================================
// BENCHMARK DE IA: REDE NEURAL + LOOP DE FERRAMENTAS
// ==============================================================================

#define DIM 128
#define HIDDEN_DIM 256
#define NUM_TOOLS 4

// Camada Neural Densa: Y = GELU(W * X + B)
void neural_dense_layer(
    __global const float* input,
    __global const float* weights,
    __global const float* bias,
    __global float* output,
    int in_dim,
    int out_dim
) {
    for (int o = 0; o < out_dim; o++) {
        float sum = bias[o];
        int w_offset = o * in_dim;
        for (int i = 0; i < in_dim; i++) {
            sum += input[i] * weights[w_offset + i];
        }
        // Ativação GELU aproximada
        float x = sum;
        output[o] = 0.5f * x * (1.0f + tanh(0.79788456f * (x + 0.044715f * x * x * x)));
    }
}

// Decisão Argmax / Softmax para escolher a ferramenta
int neural_decision_layer(__global const float* hidden, int dim) {
    int best_tool = 0;
    float max_val = hidden[0];
    for (int i = 1; i < NUM_TOOLS; i++) {
        if (hidden[i] > max_val) {
            max_val = hidden[i];
            best_tool = i;
        }
    }
    return best_tool;
}

// Ferramentas executadas internamente na GPU
void execute_tool_on_gpu(int tool_id, __global float* state, int dim) {
    switch(tool_id) {
        case 0: // Ferramenta de Otimização Numérica
            for (int i = 0; i < dim; i++) state[i] = state[i] * 1.01f + 0.02f;
            break;
        case 1: // Ferramenta de Normalização de Vetor
            {
                float norm = 0.0f;
                for (int i = 0; i < dim; i++) norm += state[i] * state[i];
                float inv_norm = rsqrt(norm + 1e-5f);
                for (int i = 0; i < dim; i++) state[i] *= inv_norm;
            }
            break;
        case 2: // Ferramenta de Transformação Não-Linear
            for (int i = 0; i < dim; i++) state[i] = sin(state[i]) * 1.5f;
            break;
        case 3: // Ferramenta de Amortecimento / Decay
            for (int i = 0; i < dim; i++) state[i] *= 0.98f;
            break;
    }
}

// ------------------------------------------------------------------------------
// MODO 1 (HOJE - CONVENCIONAL): Passo único na GPU, depois volta para a CPU
// ------------------------------------------------------------------------------
__kernel void step_conventional(
    __global const float* input,
    __global const float* w1,
    __global const float* b1,
    __global float* hidden,
    __global int* decision_out
) {
    if (get_global_id(0) != 0) return;
    neural_dense_layer(input, w1, b1, hidden, DIM, HIDDEN_DIM);
    decision_out[0] = neural_decision_layer(hidden, NUM_TOOLS);
}

// ------------------------------------------------------------------------------
// MODO 2 (VISÃO 100% GPU - NOVO): Todo o loop de IA + Ferramentas fecha na VRAM
// ------------------------------------------------------------------------------
__kernel void run_autonomous_gpu_loop(
    __global float* state,
    __global const float* w1,
    __global const float* b1,
    __global float* hidden,
    int total_iterations,
    __global int* decisions_log
) {
    if (get_global_id(0) != 0) return;

    for (int iter = 0; iter < total_iterations; iter++) {
        // 1. Rede neural infere a decisão diretamente na VRAM
        neural_dense_layer(state, w1, b1, hidden, DIM, HIDDEN_DIM);
        
        // 2. A própria GPU avalia a ferramenta vencedora
        int tool = neural_decision_layer(hidden, NUM_TOOLS);
        decisions_log[iter] = tool;

        // 3. A ferramenta roda na VRAM e atualiza o estado imediatamente
        execute_tool_on_gpu(tool, state, DIM);
        // Sem barramento, sem CPU, sem sincronização do host!
    }
}
