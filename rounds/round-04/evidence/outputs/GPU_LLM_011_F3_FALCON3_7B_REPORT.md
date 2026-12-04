# GPU-LLM-011 — Relatorio Falcon3-7B-Instruct 1.58-bit (`I2_S`) Autonomo & Turbo

**Data:** 2026-12-03  
**Hardware:** AMD Radeon RX 6600 (`gfx1032`, 8 GB VRAM, 28 CUs, Wave32, Driver `3652.0 (PAL,LC)`, OpenCL C 2.0)  
**Modelo:** `models/falcon3-7b-instruct.i2_s.gguf` (`Falcon3-7B-Instruct-1.58bit`, 3126.8 MB, 28 camadas, Dim `3072`, FFN `23040`, 12 Q / 4 KV Heads, Vocabulario `131.080`)  
**Veredito:** **PASS TOTAL**

---

## 1. Correcoes Matematicas Descobertas vs Prototipo Legado

O prototipo anterior (`kernels/falcon3_engine.cl`) falhava em gerar texto coerente por quatro divergencias criticas corrigidas nesta fase:

1. **Decodificacao Real do Formato Ternario `I2_S` (`type=36`):**
   - Cada bloco de 32 bytes armazena 128 pesos intercalados `[gp, 32+gp, 64+gp, 96+gp]` com codificacao simetrica `{-1, 0, +1} = (trit - 1.0f)` (`00 -> -1`, `01 -> 0`, `10 -> +1`) e escala real `float32` por tensor localizada ao final do bloco de dados em `dataOffset + tensor.offset + elems / 4`. O prototipo antigo usava decodificacao `(q & 1) - (q >> 1)` e escala fixa `0.015f`.
2. **Hiperparametros Reais do GGUF (`llama.*`):**
   - `rope.freq_base = 1000042.0f` (antes `10000.0f`), `rms_norm_rms_epsilon = 1e-6f` (antes `1e-5f`), `eos_token_id = 11` (`<|endoftext|>`).
3. **RoPE Consecutivo (`LLAMA_ROPE_TYPE_NORM`) e Tokenizador BPE GPT-2 Real:**
   - Emparelhamento consecutivo `(i, i+1)` validado diretamente em inferencia multi-sentenca vs NeoX, somado ao carregador BPE completo (`tokenizer.ggml.tokens` + `128.810` `merges` GPT-2 + template `<|system|>/<|user|>/<|assistant|>`).

---

## 2. Arquitetura F2 (`GPU-LLM-011/kernels/falcon3_f2_autonomous.cl`)

- **Coalescencia `uint` 32-bit & Reuso `float4` (2 linhas/par):** Kernels `op_qkv_f3`, `op_ffn_swiglu_f3` e `op_matmul_res_f3` leem 4 bytes por transacao `uint` por sub-lane com `float4` para ativacoes sem inflar LDS (ocupancia maxima em RDNA2).
- **LM Head `F16` Vetorizado (`op_lm_head_f16_f3`):** Leituras `ushort8` + `float8` sobre 131.080 linhas (2 linhas/par, 16 linhas/WG).
- **Orquestrador Autonomo de 2 Estagios por Camada (`stage_attn_f3`, `stage_ffn_f3`, `stage_post_layers_f3`):** Mantem `<= 8` sitios de `enqueue_kernel` por kernel (abaixo do limite AMD PAL), executando *prompt prefill*, geracao autoregressiva e parada por `EOS = 11` em **1 unico lancamento de CPU (`clEnqueueNDRangeKernel`)**.

---

## 3. Resultados Verificados (`GPU-LLM-011/metrics/falcon3_f2_metrics.json`)

| Metrica | Valor Medido | Criterio |
| --- | --- | --- |
| **Paridade `L_inf` (131.080 logits vs Escalar)** | `0.00006008` (`< 1e-4`) | Pass |
| **Paridade `MAE` (131.080 logits vs Escalar)** | `0.00001467` (`< 2e-5`) | Pass |
| **NaNs / Infs** | `0` | Pass |
| **Top Token (`"The capital of France is"`)** | `9259` (`ĠParis`) == Ref | Pass |
| **Modo Autonomo (1 CPU Launch, Chat E2E + EOS=11)** | `12.477` despachos GPU, `0` falhas, `22` prompt + `34` gen (`55` passos) em `4572.90 ms` (`12.0 step/s`) | Pass |
| **Modo Turbo Zero-Sync Burst (32 tokens decode)** | `761.13 ms` (**23.79 ms/tok = 42.04 tok/s**) | Pass |
| **Modo Turbo Zero-Sync Burst (64 tokens decode)** | `1536.77 ms` (**24.01 ms/tok = 41.65 tok/s**) | Pass |

Resposta verificada no modo autonomo (`1 CPU Launch`):
> *"An AMD GPU is a component of a computer that processes graphics and video data. It is responsible for rendering images and handling complex computations required for gaming and multimedia applications."*
