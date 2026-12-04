# GPU-LLM-011 — Relatorio de Otimizacao Fase F2 (Autonomous & Turbo)

**Data:** 2026-12-03  
**Hardware:** AMD Radeon RX 6600 (`gfx1032`, 8 GB VRAM, 28 CUs, Wave32, Driver `3652.0 (PAL,LC)`, OpenCL C 2.0)  
**Modelo:** TinyLlama-1.1B-Chat-v1.0 Q8_0 (`models/tinyllama-1.1b-chat-v1.0.Q8_0.gguf`)  
**Veredito:** **PASS TOTAL**

---

## 1. Arquitetura F2 (`GPU-LLM-011/kernels/f2_autonomous_optimized.cl`)

A Fase F2 elimina o gargalo de 180 despachos separados da `F1.2G-R2` preservando a execucao **100% autonoma na GPU em 1 unico lancamento de CPU (`clEnqueueNDRangeKernel`)** e o isolamento da linha de base congelada `E6`:

1. **Vetorizacao RDNA2 (`vload16` / `vload4`):**
   - Kernels MatMul (`op_qkv_norm_f2`, `op_attn_out_f2`, `op_ffn_swiglu_norm_f2`, `op_ffn_down_f2`, `op_rmsnorm_lmhead_f2`) leem blocos Q8_0 com `vload16` e ativacoes em registradores `float4` (`vload4`), processando 2 linhas por par de sub-lanes (16 threads por par, grupos de 128 threads alinhados a Wave32).
2. **Fusao de Operadores & LDS RMSNorm:**
   - RMSNorm paralelo em Local Data Share (`local float l_nx[2048]`, `local float l_red[256]`) fundido diretamente na entrada de QKV, FFN (`Gate + Up + SwiGLU`) e LM Head, evitando round-trips na VRAM entre normalizacao e projecoes.
3. **Empacotamento 5-Argumentos + 1 Estagio por Camada:**
   - Respeitando o limite do driver AMD PAL (`<= 11` sitios de `enqueue_kernel` por kernel), o controlador `gpu_autonomous_generation_controller_f2` utiliza uma assinatura compacta (`state, arena, weights_vram, layout, tokens_io`) e reduz cada camada Transformer a `stage_layer_f2` (5 despachos GPU internos), seguido por `stage_post_layers_f2`.
4. **Prompt Prefill + Geracao Autoregressiva 100% GPU:**
   - Em `pos < prompt_len - 1`, `stage_post_layers_f2` pula LM Head e ArgMax e injeta `tokens_io[pos + 1]`, executando o prefill completo e a geracao ate `EOS = 2` (ou `max_tokens`) em **1 unico launch da CPU**.
5. **Modo F2-Turbo (Host Burst Zero-Sync):**
   - Usa os mesmos kernels otimizados F2 disparados em rajada pela CPU na fila OpenCL sem leituras intermediarias ate o fim da sequencia.

---

## 2. Resultados Medidos (`GPU-LLM-011/metrics/f2_optimized_metrics.json`)

| Metrica | Valor Medido | Criterio / Observacao |
| --- | --- | --- |
| **Paridade `L_inf` (32.000 logits vs E6)** | `0.00007582` (`< 1e-4`) | Pass |
| **Paridade `MAE` (32.000 logits vs E6)** | `0.00001118` (`< 2e-5`) | Pass (reducao paralela FP32) |
| **NaNs / Infs** | `0` | Pass |
| **Token 1 (BOS=1)** | `529` (`<`) | Paridade exata contra E6 |
| **F2-Autonomous (BOS -> EOS=2, 1 CPU Launch)** | `119.953 ms` (**17.14 ms/tok = 58.36 tok/s**) | 7 tokens `[529, 29989, 5205, 29989, 29958, 13, 2]`, `Failed=0` |
| **F2-Autonomous Chat Prefill + Gen (1 CPU Launch)** | `2043.047 ms` (**26.43 tok/s** agregado) | 47 tokens prompt + 8 tokens gerados (`54` passos) -> `"The capital of France is Paris."` |
| **F2-Turbo Zero-Sync Burst (32 tokens)** | `299.643 ms` (**9.36 ms/tok = 106.79 tok/s**) | Mesma sequencia exata da E6 |
| **F2-Turbo Zero-Sync Burst (64 tokens)** | `600.841 ms` (**9.39 ms/tok = 106.52 tok/s**) | `> 100 tok/s` sustentado em 100% GPU-resident |

---

## 3. Comparacao Contra Baselines (E6 Congelada & F1.2G-R2)

| Arquitetura | Lancamentos de CPU | Latencia por Token (Decode) | Throughput |
| --- | --- | --- | --- |
| **E6 (Baseline Congelada)** | Pre-enfileirado CPU | `15.36 ms/tok` | `65.1 tok/s` |
| **F1.2G-R2 (Autonomo 180-op estrito)** | `1` (100% GPU) | `33.56 ms/tok` (`234.89 ms` / 7 tok) | `29.8 tok/s` |
| **F2-Autonomous (Kernels Otimizados)** | `1` (100% GPU) | **`17.14 ms/tok`** (`119.95 ms` / 7 tok) | **`58.4 tok/s`** (**1.96x** sobre F1.2G-R2) |
| **F2-Turbo (Zero-Sync Burst F2)** | Burst assincrono GPU-resident | **`9.39 ms/tok`** (`600.84 ms` / 64 tok) | **`106.5 tok/s`** (**1.64x** sobre E6) |

---

## 4. Conclusao

A Fase F2 comprova que a AMD Radeon RX 6600 executa um LLM real de 1.1B parametros em OpenCL C 2.0 tanto no modo **100% autonomo em 1 lancamento de CPU com prefill + chat + parada por EOS (`58.4 tok/s`)**, quanto no modo **GPU-resident burst de alta vazao (`106.5 tok/s`)**, preservando paridade matematica com a linha de base imutavel E6.
