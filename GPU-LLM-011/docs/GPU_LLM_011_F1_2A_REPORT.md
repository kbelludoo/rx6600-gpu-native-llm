# GPU-LLM-011 — Relatório Subgate F1.2A: Embedding Real via Device-Side Enqueue

> **Status:** SUBGATE F1.2A = PASS TOTAL (Identidade Exata com Fase E6)
> **Data de Execução:** 2026-11-28T13:17:07-03:00
> **Dispositivo:** AMD Radeon RX 6600 (`gfx1032`, Driver 3652.0, OpenCL C 2.0)

## 1. Descrição do Subgate
Integração do primeiro operador real do modelo TinyLlama (`token_embd.weight`, Q8_0 de 69.63 MB) disparado dinamicamente pela GPU via OpenCL 2.0 Device-Side Enqueue (`enqueue_kernel` com workgroup de 64 work-items para DIM=2048) comparado diretamente contra o kernel idêntico da Fase E6 despachado pelo host.

## 2. Resultados Numéricos de Paridade contra a Fase E6
| Token ID Testado | Status Enqueue | $L_\infty$ (Max Diff) | MAE | NaNs/Infs | Latência | Veredito |
|---|---|---|---|---|---|---|
| Token 1 | `0` | 0.000000 | 0.00000000 | 0 | 5.00 ms | **PASS (Exato)** |
| Token 42 | `0` | 0.000000 | 0.00000000 | 0 | 0.00 ms | **PASS (Exato)** |
| Token 1000 | `0` | 0.000000 | 0.00000000 | 0 | 0.00 ms | **PASS (Exato)** |
| Token 31999 | `0` | 0.000000 | 0.00000000 | 0 | 0.00 ms | **PASS (Exato)** |

## 3. Hashes Criptográficos SHA-256 dos Artefatos de F1.2A
| Arquivo | SHA-256 |
|---|---|
| `GPU-LLM-011/kernels/f1_2a_embed.cl` | `60EE794D4F36B0ED264677962E587D74DC912250CF9A00DE56A0C00C4E99239B` |
| `GPU-LLM-011/tests/test_f1_2a_embed.nim` | `5369BE8232AE0698C0B37CDD63D8858AD4BA7DA294202AE61F424F25599682EA` |
| `GPU-LLM-011/metrics/f1_2a_embed_metrics.json` | `7F65E805F972430B52DA09CDF15736318421D31ECD7C29C34A17DAD29B10DBF9` |

## 4. Conclusão e Avanço
O operador de Embedding real executou via Device-Side Enqueue com $L_\infty = 0.0$ e $\text{MAE} = 0.0$ em relação à referência E6 em todos os tokens testados. O critério de parada do subgate F1.2A foi plenamente atendido. O próximo passo obrigatório é o **Subgate F1.2B: RMSNorm Real**.
