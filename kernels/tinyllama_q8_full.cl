// ==============================================================================
// MOTOR TINYLLAMA-1.1B (Q8_0) EM VRAM GLOBAL (ZERO STACK OVERFLOW)
// ==============================================================================

#define DIM 2048
#define HIDDEN_DIM 5632
#define NUM_HEADS 32
#define NUM_KV_HEADS 4
#define HEAD_DIM 64
#define VOCAB_SIZE 32000
#define NUM_LAYERS 22
#define MAX_CONTEXT 64

inline float half_to_float(ushort h) {
    uint sign = ((uint)h & 0x8000u) << 16;
    uint exp  = ((uint)h & 0x7C00u) >> 10;
    uint mant = ((uint)h & 0x03FFu);
    if (exp == 0) {
        if (mant == 0) return as_float(sign);
        while ((mant & 0x0400u) == 0) { mant <<= 1; exp--; }
        exp++;
        mant &= ~0x0400u;
    } else if (exp == 31) {
        return as_float(sign | 0x7F800000u | (mant << 13));
    }
    exp = exp + (127 - 15);
    return as_float(sign | (exp << 23) | (mant << 13));
}

// MatMul Q8_0 usando ponteiros globais de VRAM
void matmul_q8_0(
    __global float* y,
    __global const float* x,
    __global const uchar* w_bytes,
    ulong byte_offset,
    int out_dim,
    int in_dim
) {
    int blocks_per_row = in_dim / 32;
    ulong row_stride_bytes = (ulong)blocks_per_row * 34ul;

    for (int r = 0; r < out_dim; r++) {
        __global const uchar* row_ptr = w_bytes + byte_offset + (ulong)r * row_stride_bytes;
        float row_sum = 0.0f;

        for (int b = 0; b < blocks_per_row; b++) {
            __global const uchar* block_ptr = row_ptr + (ulong)b * 34ul;
            ushort d_raw = (ushort)block_ptr[0] | ((ushort)block_ptr[1] << 8);
            float d = half_to_float(d_raw);
            __global const char* qs = (__global const char*)(block_ptr + 2);
            int x_base = b * 32;

            float dot = 0.0f;
            #pragma unroll 4
            for (int j = 0; j < 32; j++) {
                dot += (float)qs[j] * x[x_base + j];
            }
            row_sum += d * dot;
        }
        y[r] = row_sum;
    }
}

void rmsnorm(
    __global float* out,
    __global const float* in,
    __global const float* weight,
    ulong float_offset,
    int dim
) {
    __global const float* w = weight + float_offset;
    float sum_sq = 0.0f;
    for (int i = 0; i < dim; i++) {
        sum_sq += in[i] * in[i];
    }
    float scale = rsqrt((sum_sq / (float)dim) + 1e-5f);
    for (int i = 0; i < dim; i++) {
        out[i] = in[i] * scale * w[i];
    }
}

void apply_rope(__global float* vec, int head_dim, int pos) {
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

inline float swish(float x) {
    return x / (1.0f + native_exp(-x));
}

typedef struct {
    ulong embd_off;
    ulong out_norm_off;
    ulong out_head_off;
    ulong attn_norm_off[NUM_LAYERS];
    ulong attn_q_off[NUM_LAYERS];
    ulong attn_k_off[NUM_LAYERS];
    ulong attn_v_off[NUM_LAYERS];
    ulong attn_out_off[NUM_LAYERS];
    ulong ffn_norm_off[NUM_LAYERS];
    ulong ffn_gate_off[NUM_LAYERS];
    ulong ffn_up_off[NUM_LAYERS];
    ulong ffn_down_off[NUM_LAYERS];
} LayerOffsets;

__kernel void run_tinyllama_inference(
    __global const uchar* weights_vram,    // 0: Pesos
    __global const LayerOffsets* offs,     // 1: Offsets
    __global float* kv_cache,              // 2: Cache KV
    __global float* acts,                  // 3: Buffers de ativacao em VRAM
    __global const int* prompt_tokens,     // 4: Tokens do prompt
    int prompt_len,                        // 5
    int max_tokens,                        // 6
    float temperature,                     // 7
    __global int* output_tokens,           // 8: Buffer de saida
    __global int* tokens_generated_out     // 9: Contador
) {
    if (get_global_id(0) != 0) return;

    // Mapeamento dos buffers dentro da VRAM (Zero memoria de stack local)
    __global float* x         = acts;                    // [0 .. 2047]
    __global float* norm_x    = acts + 2048;             // [2048 .. 4095]
    __global float* q         = acts + 4096;             // [4096 .. 6143]
    __global float* k         = acts + 6144;             // [6144 .. 6399]
    __global float* v         = acts + 6400;             // [6400 .. 6655]
    __global float* att_out   = acts + 6656;             // [6656 .. 8703]
    __global float* ffn_gate  = acts + 8704;             // [8704 .. 14335]
    __global float* ffn_up    = acts + 14336;            // [14336 .. 19967]
    __global float* ffn_act   = acts + 19968;            // [19968 .. 25599]
    __global float* attn_proj = acts + 25600;            // [25600 .. 27647]
    __global float* ffn_down  = acts + 27648;            // [27648 .. 29695]

    for (int i = 0; i < prompt_len; i++) {
        output_tokens[i] = prompt_tokens[i];
    }

    int current_token = prompt_tokens[prompt_len - 1];
    int current_pos = prompt_len;
    int gen_count = 0;

    while (gen_count < max_tokens && current_pos < MAX_CONTEXT) {
        // 1. EMBEDDINGS LOOKUP (Q8_0)
        ulong emb_stride = (ulong)(DIM / 32) * 34ul;
        __global const uchar* emb_row = weights_vram + offs->embd_off + (ulong)current_token * emb_stride;
        for (int b = 0; b < DIM / 32; b++) {
            __global const uchar* b_ptr = emb_row + (ulong)b * 34ul;
            ushort d_raw = (ushort)b_ptr[0] | ((ushort)b_ptr[1] << 8);
            float d = half_to_float(d_raw);
            __global const char* qs = (__global const char*)(b_ptr + 2);
            for (int j = 0; j < 32; j++) {
                x[b * 32 + j] = d * (float)qs[j];
            }
        }

        // 2. PASSAGEM PELAS 22 CAMADAS
        for (int l = 0; l < NUM_LAYERS; l++) {
            // A. Attention RMSNorm
            rmsnorm(norm_x, x, (__global const float*)weights_vram, offs->attn_norm_off[l] / 4ul, DIM);

            // B. Q, K, V
            matmul_q8_0(q, norm_x, weights_vram, offs->attn_q_off[l], DIM, DIM);
            matmul_q8_0(k, norm_x, weights_vram, offs->attn_k_off[l], NUM_KV_HEADS * HEAD_DIM, DIM);
            matmul_q8_0(v, norm_x, weights_vram, offs->attn_v_off[l], NUM_KV_HEADS * HEAD_DIM, DIM);

            // C. RoPE
            for (int h = 0; h < NUM_HEADS; h++) {
                apply_rope(q + (h * HEAD_DIM), HEAD_DIM, current_pos);
            }
            for (int h = 0; h < NUM_KV_HEADS; h++) {
                apply_rope(k + (h * HEAD_DIM), HEAD_DIM, current_pos);
            }

            // D. Armazena no KV-Cache da camada
            ulong layer_cache_stride = (ulong)MAX_CONTEXT * (ulong)DIM;
            ulong k_cache_off = ((ulong)l * 2ul * layer_cache_stride) + ((ulong)current_pos * (ulong)(NUM_KV_HEADS * HEAD_DIM));
            ulong v_cache_off = ((ulong)l * 2ul * layer_cache_stride) + layer_cache_stride + ((ulong)current_pos * (ulong)(NUM_KV_HEADS * HEAD_DIM));

            for (int i = 0; i < NUM_KV_HEADS * HEAD_DIM; i++) {
                kv_cache[k_cache_off + (ulong)i] = k[i];
                kv_cache[v_cache_off + (ulong)i] = v[i];
            }

            // E. Grouped-Query Attention (GQA)
            for (int hq = 0; hq < NUM_HEADS; hq++) {
                int hkv = hq / 8;
                int q_off = hq * HEAD_DIM;
                int kv_head_off = hkv * HEAD_DIM;

                float max_s = -1e9f;
                float scores[MAX_CONTEXT];

                for (int p = 0; p <= current_pos; p++) {
                    float dot = 0.0f;
                    ulong past_k_off = ((ulong)l * 2ul * layer_cache_stride) + ((ulong)p * (ulong)(NUM_KV_HEADS * HEAD_DIM)) + (ulong)kv_head_off;
                    for (int i = 0; i < HEAD_DIM; i++) {
                        dot += q[q_off + i] * kv_cache[past_k_off + (ulong)i];
                    }
                    dot *= 0.125f;
                    scores[p] = dot;
                    if (dot > max_s) max_s = dot;
                }

                float sum_exp = 0.0f;
                for (int p = 0; p <= current_pos; p++) {
                    scores[p] = native_exp(scores[p] - max_s);
                    sum_exp += scores[p];
                }
                float inv_sum = 1.0f / (sum_exp + 1e-6f);
                for (int p = 0; p <= current_pos; p++) scores[p] *= inv_sum;

                for (int i = 0; i < HEAD_DIM; i++) {
                    float acc = 0.0f;
                    for (int p = 0; p <= current_pos; p++) {
                        ulong past_v_off = ((ulong)l * 2ul * layer_cache_stride) + layer_cache_stride + ((ulong)p * (ulong)(NUM_KV_HEADS * HEAD_DIM)) + (ulong)kv_head_off;
                        acc += scores[p] * kv_cache[past_v_off + (ulong)i];
                    }
                    att_out[q_off + i] = acc;
                }
            }

            // F. Attention Projection + Residual
            matmul_q8_0(attn_proj, att_out, weights_vram, offs->attn_out_off[l], DIM, DIM);
            for (int i = 0; i < DIM; i++) x[i] += attn_proj[i];

            // G. Feed-Forward RMSNorm
            rmsnorm(norm_x, x, (__global const float*)weights_vram, offs->ffn_norm_off[l] / 4ul, DIM);

            // H. SwiGLU: (swish(gate) * up) * down
            matmul_q8_0(ffn_gate, norm_x, weights_vram, offs->ffn_gate_off[l], HIDDEN_DIM, DIM);
            matmul_q8_0(ffn_up,   norm_x, weights_vram, offs->ffn_up_off[l],   HIDDEN_DIM, DIM);

            for (int i = 0; i < HIDDEN_DIM; i++) {
                ffn_act[i] = swish(ffn_gate[i]) * ffn_up[i];
            }

            matmul_q8_0(ffn_down, ffn_act, weights_vram, offs->ffn_down_off[l], DIM, HIDDEN_DIM);
            for (int i = 0; i < DIM; i++) x[i] += ffn_down[i];
        }

        // 3. RMSNorm Final
        rmsnorm(norm_x, x, (__global const float*)weights_vram, offs->out_norm_off / 4ul, DIM);

        // 4. Logits Head & Sampling
        float max_logit = -1e9f;
        int best_token = 2;

        for (int tok = 0; tok < 2048; tok++) {
            ulong row_stride = (ulong)(DIM / 32) * 34ul;
            __global const uchar* row = weights_vram + offs->out_head_off + (ulong)tok * row_stride;
            float sum = 0.0f;
            for (int b = 0; b < DIM / 32; b++) {
                __global const uchar* b_ptr = row + (ulong)b * 34ul;
                ushort d_raw = (ushort)b_ptr[0] | ((ushort)b_ptr[1] << 8);
                float d = half_to_float(d_raw);
                __global const char* qs = (__global const char*)(b_ptr + 2);
                int x_base = b * 32;
                float dot = 0.0f;
                for (int j = 0; j < 32; j++) dot += (float)qs[j] * norm_x[x_base + j];
                sum += d * dot;
            }
            float l = sum / (temperature > 0.05f ? temperature : 1.0f);
            if (l > max_logit) {
                max_logit = l;
                best_token = tok;
            }
        }

        output_tokens[current_pos] = best_token;
        gen_count++;
        current_pos++;

        if (best_token == 2 && gen_count > 1) {
            break;
        }
        current_token = best_token;
    }

    *tokens_generated_out = gen_count;
}
