# GPU-LLM-011 — Relatório Subgate F1.2E: SwiGLU Fused + FFN Down + Residual via Device-Side Enqueue

> **Status:** SUBGATE F1.2E = PASS TOTAL (Identidade Exata com Fase E6)
> **Data de Execução:** 2026-11-28T13:25:27-03:00
> **Dispositivo:** AMD Radeon RX 6600 (`gfx1032`, Driver 3652.0, OpenCL C 2.0)

## 1. Descrição do Subgate
Integração encadeada via Device-Side Enqueue do bloco FFN: SwiGLU Fused (`blk.0.ffn_gate`, `blk.0.ffn_up` de DIM=2048 para HIDDEN_DIM=5632), Projeção Linear FFN Down (`blk.0.ffn_down`, HIDDEN_DIM=5632 para DIM=2048) e Conexão Residual In-Place (`x += x_proj`).

## 2. Resultados Numéricos de Paridade contra a Fase E6
| Operador Encadeado | Status Enqueue | $L_\infty$ (Max Diff) | MAE | NaNs/Infs | Latência | Veredito |
|---|---|---|---|---|---|---|
| SwiGLU + Down + Residual | `0` / `0` / `0` | `0.000000` | `0.00000000` | 0 | 6.00 ms | **PASS (Exato)** |

## 3. Hashes Criptográficos SHA-256 dos Artefatos de F1.2E
| Arquivo | SHA-256 |
|---|---|
| `GPU-LLM-011/kernels/f1_2e_swiglu_res.cl` | `A3BB544693E44ED12D12290D1CF65EDB4D19F03C4C8E1484389AA4D405E84223` |
| `GPU-LLM-011/tests/test_f1_2e_swiglu_res.nim` | `16410F44352C4ED38DC8193A2E07BA5E33ACE76A9C29D22FE8E4D55EB45429B7` |
| `GPU-LLM-011/metrics/f1_2e_swiglu_res_metrics.json` | `A306E019DD580B9E1272EC242A263776789403E3491F06193B07E8B32449BA29` |
