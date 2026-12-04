# GPU-LLM-011 — Relatório F1.0 & F1.1: Controle Dinâmico e Máquina de Estados Autoregressiva na GPU

> **Status:** GATES F1.0 & F1.1 = PASS TOTAL (Controle Dinâmico Demonstrado no Hardware Físico)
> **Data de Execução:** 2026-11-28T13:11:34-03:00
> **Alvo:** AMD Radeon RX 6600 (`gfx1032`, Driver 3652.0, OpenCL C 2.0)

## 1. Sumário Arquitetural
Esta etapa concluiu a transição fundamental exigida para a Fase F:
- **Em F1.0**, provou-se a **verdadeira descendência recursiva de kernels**: um único lançamento pela CPU (`parent_chain_start`), onde cada filho enfileira o próximo filho (`recursive_child -> recursive_child`), decidindo a continuação estritamente com base no estado em VRAM, sem intervenção, leitura ou sincronização intermediária da CPU.
- **Em F1.1**, implementou-se a **Máquina de Estados Autoregressiva Resident na GPU**: o controlador GPU (`autoregressive_controller`) gerencia os operadores por estágios (`op_embedding`, `op_layers`, `op_argmax_decide`), atualiza o histórico de tokens em VRAM e avalia as condições de parada (limite de tokens ou detecção de EOS) autonomamente.

## 2. Resultados F1.0: Cadeia Descendente Filho-para-Filho
| Profundidade Alvo | Dispatches GPU | Estágio Final | Sentinelas VRAM | Latência Total | Veredito |
|---|---|---|---|---|---|
| Profundidade 2 | 2 | 2 | 100% Corretas (`depth * 111`) | 5.00 ms | **PASS** |
| Profundidade 4 | 4 | 4 | 100% Corretas (`depth * 111`) | 1.00 ms | **PASS** |
| Profundidade 8 | 8 | 8 | 100% Corretas (`depth * 111`) | 1.00 ms | **PASS** |
| Profundidade 16 | 16 | 16 | 100% Corretas (`depth * 111`) | 1.00 ms | **PASS** |

## 3. Resultados F1.1: Máquina de Estados Autoregressiva na GPU
| Tokens Solicitados | Tokens Gerados | Total Dispatches GPU | Flag Parada | Último Token | Latência Total | Veredito |
|---|---|---|---|---|---|---|
| 3 tokens | 3 | 10 | 1 (Finished) | 2 (EOS=2) | 6.00 ms | **PASS** |
| 5 tokens | 5 | 16 | 1 (Finished) | 2 (EOS=2) | 2.00 ms | **PASS** |
| 10 tokens | 10 | 31 | 1 (Finished) | 2 (EOS=2) | 3.00 ms | **PASS** |

## 4. Hashes Criptográficos SHA-256 dos Artefatos de F1.0 e F1.1
| Arquivo | SHA-256 |
|---|---|
| `GPU-LLM-011/kernels/f1_descendant_chain.cl` | `A9BAA7FF833C7B8439CCDD530D2955A2FADA38EAD18F1BD262053FF5945F328D` |
| `GPU-LLM-011/tests/test_f1_0_chain.nim` | `8F48072CCD4D6A008DDD79767057CC6CCE49F1E37AD92B798B9442F24510E9DA` |
| `GPU-LLM-011/metrics/f1_0_descendant_chain_metrics.json` | `A8F51347552038B17D0E2A0868C637FD7ED4360AC9A27A8EDB3B9CBBE770342F` |
| `GPU-LLM-011/kernels/f1_state_machine.cl` | `D7D50C22D80777E8409A1E03BB75DC035CA58F741AC35BA3A739010D685595FB` |
| `GPU-LLM-011/tests/test_f1_1_state_machine.nim` | `351F73BA881216C92466F23CB8590D073F1480FE8DD265FA114042BF94753A8F` |
| `GPU-LLM-011/metrics/f1_1_state_machine_metrics.json` | `38FC3AE0916AF672ED452EF47F68AED2E56DE1ED1317B74FDC21FC1F546ECBC2` |

## 5. Próximo Passo: Gate F1.2
Com os Gates F1.0 e F1.1 aprovados com PASS TOTAL, a fundação dinâmica está estabelecida. O próximo passo consiste na integração dos operadores reais do modelo TinyLlama (22 camadas, RMSNorm, Atenção Q/K/V, MatMul, RoPE, SwiGLU e ArgMax) à máquina de estados residente para validação numérica de logits contra a referência congelada da Fase E6.
