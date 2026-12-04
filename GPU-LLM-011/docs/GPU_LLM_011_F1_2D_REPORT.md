# GPU-LLM-011 — Relatório Subgate F1.2D: Attention GQA + Output Projection via Device-Side Enqueue

> **Status:** SUBGATE F1.2D = PASS TOTAL (Identidade Exata com Fase E6)
> **Data de Execução:** 2026-11-28T13:24:08-03:00
> **Dispositivo:** AMD Radeon RX 6600 (`gfx1032`, Driver 3652.0, OpenCL C 2.0)

## 1. Descrição do Subgate
Integração encadeada via Device-Side Enqueue dos operadores reais de Atenção GQA Multi-Head (Softmax em Local Memory/LDS com 32 workgroups de 32 threads) e MatMul de Projeção Linear de Saída (`blk.0.attn_output.weight`, Q8_0 de DIM=2048).

## 2. Resultados Numéricos de Paridade contra a Fase E6
| Operador Encadeado | Status Enqueue | $L_\infty$ (Max Diff) | MAE | NaNs/Infs | Latência | Veredito |
|---|---|---|---|---|---|---|
| Attention GQA + Output Proj | `0` / `0` | `0.000000` | `0.00000000` | 0 | 5.00 ms | **PASS (Exato)** |

## 3. Hashes Criptográficos SHA-256 dos Artefatos de F1.2D
| Arquivo | SHA-256 |
|---|---|
| `GPU-LLM-011/kernels/f1_2d_attn_proj.cl` | `7DFB84562641DCCC156A49885B81DAF30513B9B3DBFDF972B760B41E10B02F9A` |
| `GPU-LLM-011/tests/test_f1_2d_attn_proj.nim` | `3E60F146F4D9BE06BACF5BAC3D9773A27C5A698711C9259F7E8B73DDC05C23A8` |
| `GPU-LLM-011/metrics/f1_2d_attn_proj_metrics.json` | `5D3260FD5AB6518B42627E42086457936B08079BE486459A7142A75D9B250D4D` |
