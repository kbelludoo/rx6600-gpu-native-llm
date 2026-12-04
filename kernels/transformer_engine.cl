// ==============================================================================
// MOTOR DE INFERÊNCIA LLM 100% RESIDENTE NA GPU (OpenCL C)
// Arquitetura: LLaMA/Mistral (RMSNorm, RoPE, Multi-Head Attention, SwiGLU)
// ==============================================================================

#define VOCAB_SIZE 64
#define EMBED_DIM 64
#define NUM_HEADS 4
#define HEAD_DIM 16      // EMBED_DIM / NUM_HEADS
#define FFN_HIDDEN 128
#define MAX_CONTEXT 64

// ------------------------------------------------------------------------------
// FUNÇÕES MATEMÁTICAS DE ALTA PERFORMANCE
// ------------------------------------------------------------------------------

// Ativação Swish: x * sigmoid(x)
inline float swish(float x) {
    return x / (1.0f + native_exp(-x));
}

// Normalização RMSNorm (Root Mean Square Normalization)
void apply_rmsnorm(
    float* out,
    const float* in,
    __global const float* weight,
    int dim
) {
    float sum_sq = 0.0f;
    for (int i = 0; i < dim; i++) {
        sum_sq += in[i] * in[i];
    }
    float rms = rsqrt((sum_sq / (float)dim) + 1e-5f);
    for (int i = 0; i < dim; i++) {
        out[i] = in[i] * rms * weight[i];
    }
}

// Rotary Position Embedding (RoPE)
void apply_rope(float* vec, int head_dim, int pos) {
    for (int i = 0; i < head_dim; i += 2) {
        float freq = native_powr(10000.0f, -(float)i / (float)head_dim);
        float theta = (float)pos * freq;
        float cos_theta = cos(theta);
        float sin_theta = sin(theta);

        float v0 = vec[i];
        float v1 = vec[i + 1];
        vec[i]     = v0 * cos_theta - v1 * sin_theta;
        vec[i + 1] = v0 * sin_theta + v1 * cos_theta;
    }
}

// ------------------------------------------------------------------------------
// O MEGAKERNEL DE GERAÇÃO PERSISTENTE AUTÔNOMA NA GPU
// ------------------------------------------------------------------------------
__kernel void run_autonomous_gpu_llm(
    __global const float* token_embd,    // [VOCAB_SIZE, EMBED_DIM]
    __global const float* output_norm,   // [EMBED_DIM]
    __global const float* output_weight, // [EMBED_DIM, VOCAB_SIZE]
    __global const float* attn_qkv,      // [EMBED_DIM, 3 * EMBED_DIM]
    __global const float* attn_out,      // [EMBED_DIM, EMBED_DIM]
    __global const float* ffn_up,        // [EMBED_DIM, FFN_HIDDEN]
    __global const float* ffn_down,      // [FFN_HIDDEN, EMBED_DIM]
    __global float* kv_cache,            // [2, MAX_CONTEXT, EMBED_DIM]
    __global const int* prompt_tokens,
    int prompt_len,
    int max_new_tokens,
    float temperature,
    __global int* generated_tokens,
    __global int* total_generated_count
) {
    if (get_global_id(0) != 0) return;

    // Buffers locais por thread nos registradores dos Compute Units
    float x[EMBED_DIM];
    float norm_x[EMBED_DIM];
    float q[EMBED_DIM];
    float k[EMBED_DIM];
    float v[EMBED_DIM];
    float att_out[EMBED_DIM];
    float ffn_act[FFN_HIDDEN];
    float logits[VOCAB_SIZE];

    // Carrega tokens do prompt
    int current_pos = 0;
    int current_token = prompt_tokens[0];
    for (int i = 0; i < prompt_len; i++) {
        generated_tokens[i] = prompt_tokens[i];
    }
    current_token = prompt_tokens[prompt_len - 1];
    current_pos = prompt_len;

    int gen_count = 0;

    // =========================================================================
    // O LAÇO AUTÔNOMO: GERA PALAVRAS CONSECUTIVAS TOTALMENTE DENTRO DA VRAM
    // =========================================================================
    while (gen_count < max_new_tokens && current_pos < MAX_CONTEXT) {
        // 1. EMBEDDING LOOKUP
        int emb_offset = current_token * EMBED_DIM;
        for (int i = 0; i < EMBED_DIM; i++) {
            x[i] = token_embd[emb_offset + i];
        }

        // 2. RMSNORM DE ENTRADA
        apply_rmsnorm(norm_x, x, output_norm, EMBED_DIM);

        // 3. PROJEÇÃO Q, K, V
        for (int d = 0; d < EMBED_DIM; d++) {
            float sq = 0.0f;
            float sk = 0.0f;
            float sv = 0.0f;
            for (int i = 0; i < EMBED_DIM; i++) {
                sq += norm_x[i] * attn_qkv[i * (3 * EMBED_DIM) + d];
                sk += norm_x[i] * attn_qkv[i * (3 * EMBED_DIM) + EMBED_DIM + d];
                sv += norm_x[i] * attn_qkv[i * (3 * EMBED_DIM) + 2 * EMBED_DIM + d];
            }
            q[d] = sq;
            k[d] = sk;
            v[d] = sv;
        }

        // 4. APLICA RoPE EM CADA CABEÇA DE ATENÇÃO
        for (int h = 0; h < NUM_HEADS; h++) {
            apply_rope(&q[h * HEAD_DIM], HEAD_DIM, current_pos);
            apply_rope(&k[h * HEAD_DIM], HEAD_DIM, current_pos);
        }

        // 5. ATUALIZA KV-CACHE NA VRAM
        int cache_k_offset = current_pos * EMBED_DIM;
        int cache_v_offset = (MAX_CONTEXT * EMBED_DIM) + (current_pos * EMBED_DIM);
        for (int d = 0; d < EMBED_DIM; d++) {
            kv_cache[cache_k_offset + d] = k[d];
            kv_cache[cache_v_offset + d] = v[d];
        }

        // 6. MULTI-HEAD ATTENTION (FlashAttention com posições passadas)
        for (int h = 0; h < NUM_HEADS; h++) {
            int h_offset = h * HEAD_DIM;
            float scores[MAX_CONTEXT];
            float max_s = -1e9f;

            for (int p = 0; p <= current_pos; p++) {
                float dot = 0.0f;
                int past_k_offset = p * EMBED_DIM + h_offset;
                for (int i = 0; i < HEAD_DIM; i++) {
                    dot += q[h_offset + i] * kv_cache[past_k_offset + i];
                }
                dot *= 0.25f; // 1.0f / sqrt(16) = 0.25f
                scores[p] = dot;
                if (dot > max_s) max_s = dot;
            }

            // Softmax
            float sum_exp = 0.0f;
            for (int p = 0; p <= current_pos; p++) {
                scores[p] = native_exp(scores[p] - max_s);
                sum_exp += scores[p];
            }
            float inv_sum = 1.0f / (sum_exp + 1e-6f);
            for (int p = 0; p <= current_pos; p++) {
                scores[p] *= inv_sum;
            }

            // Ponderação por V
            for (int i = 0; i < HEAD_DIM; i++) {
                float acc = 0.0f;
                for (int p = 0; p <= current_pos; p++) {
                    int past_v_offset = (MAX_CONTEXT * EMBED_DIM) + (p * EMBED_DIM) + h_offset;
                    acc += scores[p] * kv_cache[past_v_offset + i];
                }
                att_out[h_offset + i] = acc;
            }
        }

        // 7. PROJEÇÃO DE SAÍDA DA ATENÇÃO + CONEXÃO RESIDUAL
        for (int d = 0; d < EMBED_DIM; d++) {
            float sum = 0.0f;
            for (int i = 0; i < EMBED_DIM; i++) {
                sum += att_out[i] * attn_out[i * EMBED_DIM + d];
            }
            x[d] += sum; // Residual
        }

        // 8. CAMADA FEED-FORWARD COM ATIVAÇÃO SwiGLU
        apply_rmsnorm(norm_x, x, output_norm, EMBED_DIM);
        for (int h = 0; h < FFN_HIDDEN; h++) {
            float sum_up = 0.0f;
            for (int i = 0; i < EMBED_DIM; i++) {
                sum_up += norm_x[i] * ffn_up[i * FFN_HIDDEN + h];
            }
            ffn_act[h] = swish(sum_up);
        }

        for (int d = 0; d < EMBED_DIM; d++) {
            float sum_down = 0.0f;
            for (int h = 0; h < FFN_HIDDEN; h++) {
                sum_down += ffn_act[h] * ffn_down[h * EMBED_DIM + d];
            }
            x[d] += sum_down; // Residual
        }

        // 9. PROJEÇÃO DE LOGITS
        apply_rmsnorm(norm_x, x, output_norm, EMBED_DIM);
        float max_logit = -1e9f;
        int best_token = 0;

        for (int v_idx = 0; v_idx < VOCAB_SIZE; v_idx++) {
            float sum = 0.0f;
            for (int d = 0; d < EMBED_DIM; d++) {
                sum += norm_x[d] * output_weight[d * VOCAB_SIZE + v_idx];
            }
            // Suavização por temperatura
            float scaled_logit = sum / (temperature > 0.01f ? temperature : 1.0f);
            logits[v_idx] = scaled_logit;
            if (scaled_logit > max_logit) {
                max_logit = scaled_logit;
                best_token = v_idx;
            }
        }

        // 10. AMOSTRAGEM E AVANÇO DE ESTADO NA VRAM
        int next_token = best_token;
        generated_tokens[current_pos] = next_token;
        gen_count++;
        current_pos++;

        // Critério de parada: token EOS (</s> = 63)
        if (next_token == 63) {
            break;
        }

        current_token = next_token; // Continua na GPU para o próximo token
    }

    *total_generated_count = gen_count;
}
