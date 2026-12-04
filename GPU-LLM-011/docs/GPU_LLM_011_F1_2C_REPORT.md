# GPU-LLM-011 — Relatório Subgate F1.2C: QKV Fused + RoPE via Device-Side Enqueue

> **Status:** SUBGATE F1.2C = PASS TOTAL (Identidade Exata com Fase E6)
> **Data de Execução:** 2026-11-28T13:22:46-03:00
> **Dispositivo:** AMD Radeon RX 6600 (`gfx1032`, Driver 3652.0, OpenCL C 2.0)

## 1. Descrição do Subgate
Integração encadeada via Device-Side Enqueue dos operadores reais de Projeção QKV Fused (pesos `blk.0.attn_q`, `blk.0.attn_k`, `blk.0.attn_v`) e Transformação Rotacional RoPE com atualização de KV Cache na VRAM.

## 2. Resultados Numéricos de Paridade contra a Fase E6
| Operador Encadeado | Status Enqueue | $L_\infty$ (Max Diff) | MAE | NaNs/Infs | Latência | Veredito |
|---|---|---|---|---|---|---|
| QKV Fused + RoPE | `0` / `0` | `0.000000` | `0.00000000` | 0 | 7.00 ms | **PASS (Exato)** |

## 3. Hashes Criptográficos SHA-256 dos Artefatos de F1.2C
| Arquivo | SHA-256 |
|---|---|
| `GPU-LLM-011/kernels/f1_2c_qkv_rope.cl` | `1B8E406480C88D2D837D1395208E7C3C22838961AC35A3489296200D9F1F7119` |
| `GPU-LLM-011/tests/test_f1_2c_qkv_rope.nim` | `7E80EF21305A8785DADA0B31B3507AF905C922C096FA4EB22832E097816B845C` |
| `GPU-LLM-011/metrics/f1_2c_qkv_rope_metrics.json` | `61F64A5FF3C7F39CE32EF43758C6DE4D672B8FECE951C3179A4A475A77F6C8EB` |
