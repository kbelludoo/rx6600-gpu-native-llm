# GPU-LLM-006 — Fase E3: Validação de Uma Camada Transformer Completa na GPU

## 1. Resumo Executivo e Escopo Estrito

A Fase E3 tem como objetivo validar experimentalmente a execução de **uma única camada Transformer completa** (Camada 0) do modelo TinyLlama-1.1B Q8_0 na GPU AMD Radeon RX 6600 (RDNA2 `gfx1032`, OpenCL 2.0).

> [!IMPORTANT]
> **Delimitação de Escopo**: A Fase E3 comprova a execução correta, a residência de dados na VRAM e o desempenho de **uma camada Transformer isolada**. Ela **não** declara a execução completa de todas as 22 camadas, nem a geração autorregressiva autônoma de múltiplos tokens (que compete às etapas subsequentes E4 e E5).

Todos os pesos, ativações, tensores intermediários e o estado do KV-cache permaneceram **100% residentes na VRAM** durante a execução do pipeline de 10 operadores, sem nenhuma leitura intermediária pela CPU.

---

## 2. Preservação Rigorosa das Fases Anteriores

Nenhum arquivo das fases anteriores foi alterado ou sobrescrito. Os hashes SHA-256 foram verificados antes e depois da execução:

| Arquivo de Referência | Papel | Hash SHA-256 (Inalterado) |
| :--- | :--- | :--- |
| `kernels/tinyllama_phase_c.cl` | Original Fase C | `CB0B7BF3756C4A4B03E9536A9865D77EF4E132785E75D62DAC1828AC3CD95390` |
| `kernels/tinyllama_phase_d_megakernel.cl` | Original Fase D | `62F39520F8F4250E27E19E06F848C60B2E0F4BDABFE2E6D27F765DC45D5F6C44` |
| `kernels/tinyllama_phase_e.cl` | Original Fase E | `141FCCD313B0A87ABED74F62EEB4829F29828692260E40AA90D4DDE82185591F` |
| `kernels/tinyllama_phase_e2.cl` | Original Fase E2 | `66F391CE652BC3C9655A76425A1BA0B1D6C85E5E5D18DE1EC31716C2C0758FF2` |
| `src/tinyllama_phase_c_runner.nim` | Host Fase C | `EE1A886453E8BE0155C9095110BBD37B56A4A2244954A365FD303AACFBA4E4BC` |
| `src/tinyllama_phase_d_runner.nim` | Host Fase D | `4948FBF256CB4BFEFCD0013A0DEDCECAA7F6515662D90EE69FF3CEEED01E2051` |

Novos artefatos produzidos exclusivamente para a Fase E3:
- Kernel: [[kernels/tinyllama_phase_e3.cl](file:///c:/Users/kbell/Downloads/usar%20a%20placa%20como%20um%20sistema%20proprio/kernels/tinyllama_phase_e3.cl)] (SHA-256: `1D3512303D9803A63791379DA6E698465ADBD97282326952E32CF992D950F523`)
- Validador: [[test_e3_transformer_layer.nim](file:///c:/Users/kbell/Downloads/usar%20a%20placa%20como%20um%20sistema%20proprio/test_e3_transformer_layer.nim)] (SHA-256: `C0577166C96E37B45BE8A812084D48BE9F8832F8F3A8C7DB0C203094A0A00E2D`)
- Métricas: `metrics_e3.json` (SHA-256: `D2493062536478B6EB59500902678E69EB0D1948DCCA0111754F626BC7D6C3ED`)

---

## 3. Arquitetura do Pipeline de 10 Operadores na VRAM

A camada executa em sequência ordenada através de **fronteiras de despacho OpenCL**, garantindo sincronização global automática por hardware sem spinlocks:

```
[bufX (VRAM)]
     │
     ▼ (1. Attn RMSNorm)
[bufNormX (VRAM)]
     │
     ▼ (2. QKV Fused MatMul)
[bufQ, bufK, bufV (VRAM)]
     │
     ▼ (3. RoPE & 4. KV-Cache Update)
[bufQ, bufKvCache (VRAM)]
     │
     ▼ (5. GQA Attention Parallel com LDS)
[bufAttOut (VRAM)]
     │
     ▼ (6. Output Projection MatMul)
[bufXProj (VRAM)]
     │
     ▼ (7. Residual Add 1: bufX += bufXProj)
[bufX (VRAM)]
     │
     ▼ (8. FFN RMSNorm)
[bufNormX (VRAM)]
     │
     ▼ (9. Fused Gate-Up-SwiGLU com VGPR Reuse)
[bufFfnAct (VRAM)]
     │
     ▼ (10. FFN Down Projection MatMul)
[bufXProj (VRAM)]
     │
     ▼ (11. Residual Add 2: bufX += bufXProj)
[bufX Final (VRAM)]
```

### Isolamento de Memória:
- A Fase C Original e a Fase E3 utilizam **conjuntos totalmente separados de buffers na VRAM**. Não há reutilização cruzada de memória ou risco de sobrescrita acidental antes das checagens de paridade.
- Todos os 10 despachos são enfileirados em lote na fila de comandos. A CPU submete a sequência e só bloqueia em `clWaitForEvents` na conclusão do décimo evento.

---

## 4. Auditoria de Paridade Estágio a Estágio (Fail-Closed)

Cada estágio intermediário foi inspecionado comparando a saída da Fase E3 contra a execução da Fase C Original:

| Estágio Auditado | Dimensão do Tensor | Max Absolute Diff | Mean Absolute Diff | Status de Conformidade |
| :--- | :---: | :---: | :---: | :---: |
| **1. Attn RMSNorm** | 2048 floats | `0.00000012` | `0.00000000` | **PASS** ($\le 10^{-4}$) |
| **2a. Q (QKV Fused)** | 2048 floats | `0.00000000` | `0.00000000` | **PASS (Bit-exact)** |
| **2b. K (QKV Fused)** | 256 floats | `0.00000000` | `0.00000000` | **PASS (Bit-exact)** |
| **2c. V (QKV Fused)** | 256 floats | `0.00000000` | `0.00000000` | **PASS (Bit-exact)** |
| **3. GQA Attention** | 2048 floats | `0.00000004` | `0.00000000` | **PASS** ($\le 10^{-4}$) |
| **4. Attn Out Proj** | 2048 floats | `0.00000001` | `0.00000000` | **PASS** ($\le 10^{-4}$) |
| **5. FFN RMSNorm** | 2048 floats | `0.00000012` | `0.00000000` | **PASS** ($\le 10^{-4}$) |
| **6. Gate-Up-SwiGLU** | 5632 floats | `0.00000001` | `0.00000000` | **PASS** ($\le 10^{-4}$) |
| **7. FFN Down Proj** | 2048 floats | `0.00000001` | `0.00000000` | **PASS** ($\le 10^{-4}$) |
| **8. Saída Final $X$** | 2048 floats | **0.00000009** | **0.00000000** | **PASS** ($\le 10^{-4}$) |

- Contagem de `NaN`: **0**.
- Contagem de `Inf`: **0**.
- Limite de tolerância estrito: Todas as divergências permaneceram na faixa de $10^{-7}$ a $10^{-8}$, respeitando com folga a margem de $10^{-4}$.

---

## 5. Benchmark Estatístico de Latência (30 Repetições)

Medido no silício da GPU através de `CL_PROFILING_COMMAND_START` do primeiro evento até `CL_PROFILING_COMMAND_END` do décimo evento:

| Métrica | Fase C Original (10 despachos) | Fase E3 Otimizada (10 despachos) | Delta / Ganho |
| :--- | :---: | :---: | :---: |
| **Mediana** | **496,40 µs** | **429,60 µs** | **1,16x mais rápido (+13,5%)** |
| **Mínimo** | 472,92 µs | 417,08 µs | 1,13x mais rápido |
| **Máximo** | 819,44 µs | 717,16 µs | 1,14x mais rápido |
| **Desvio Padrão** | 66,99 µs | 64,44 µs | Estabilidade equivalente |

### Análise de Desempenho:
1. A redução no tempo total da camada (de 496,40 µs para 429,60 µs) reflete diretamente a otimização de VGPRs no kernel `k_fused_gate_up_swiglu_e3`, que compensa com folga a latência de operadores leves como RMSNorm.
2. Como todos os 10 comandos são submetidos em lote assíncrono ao driver OpenCL, o overhead de submissão do host é sobreposto pelo processamento dos primeiros kernels da fila.

---

## 6. Distinção Epistemológica

- **Fato Medido**: Uma camada Transformer completa executou com zero leituras intermediárias na VRAM e atingiu mediana de 429,60 µs na RX 6600, com divergência máxima final de $9 \times 10^{-8}$ em relação à Fase C Original.
- **Inferência**: O encadeamento de despachos com fronteiras de hardware OpenCL elimina os riscos de TDR e dispensa spinlocks globais para manter o fluxo na GPU.
- **Hipótese Não Comprovada**: Que o encadeamento de todas as 22 camadas sucessivas manterá exatamente o mesmo perfil de escalabilidade linear sem acúmulo de variabilidade de agendamento do driver. Essa hipótese será testada na Fase E4.
