# GPU-LLM-011: Estudo de Silício RX 6600, Quantização (1-bit a FP32) e Execução 100% GPU via Megakernel Cooperativo Persistente (F3)

## 1. Anatomia de Silício Medida na AMD Radeon RX 6600 (`gfx1032`)

Mediões diretas via driver OpenCL 2.0 na GPU instalada (`AMD Radeon RX 6600`, GFXIP `gfx1003` / RDNA2):

| Propriedade | Valor Verificado | Impacto de Engenharia |
| :--- | :--- | :--- |
| Arquitetura / ISA | RDNA2 `gfx1032` (`OpenCL C 2.0`) | `14 WGPs` (`28 CUs`), `4 SIMDs/CU` |
| Largura Nativa de Wavefront | **Wave32 (`32` threads)** | Workgroups múltiplos de `128` (`4 waves`) ocupam 4 SIMDs |
| Clock / VRAM / LDS | `2044 MHz`, `8176.0 MB`, `64 KB LDS/CU` | `32` bancos LDS; `32 MB` Infinity Cache no die |
| Subgroups OpenCL (`cl_khr_subgroups`) | `sub_group_size=32`, porém `sub_group_reduce_add(1..32)` retornou `136.0` (vs `528.0`) | **Restrição crítica do driver AMD 3652.0:** redução determinística deve usar `LDS l_red` + `barrier(CLK_LOCAL_MEM_FENCE)`, jamais `sub_group_reduce_add` |
| Device-Side Enqueue (`enqueue_kernel`) | **`38.08 us/enqueue`** (`200 ops = 7.616 ms`), `~200+ us/op` em cadeias LLM reais | ~180 operadores/token desperdiçam ~`30–40 ms` em fila on-device |
| **Barreira Cooperativa Global (`atomic`, `memory_scope_device`)** | **`1.38 us/barreira`** @ `56 WGs` (`1.58 us` @ `28 WGs`, `1.82 us` @ `112 WGs`) | **Redução de >95% no overhead de sincronização**, permitindo loop autoregressivo completo em **1 único CPU launch** (`0 enqueue_kernel`) |

---

## 2. Estudo Empírico de Largura de Bits (`1-bit` a `FP32`) na RX 6600

Benchmark em matriz `4096 × 4096` (`16,777,216` pesos, $\sigma = 0.04$, fonte: [`rx6600_silicon_bits_study.json`](file:///c:/Users/kbell/Downloads/usar%20a%20placa%20como%20um%20sistema%20proprio/GPU-LLM-011/metrics/rx6600_silicon_bits_study.json)):

| Formato | Bits/Peso | VRAM Matriz | Tempo Silício | Largura Banda | Throughput | Cosine Sim (PTQ $\mathcal{N}(0,0.04)$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **FP32** | 32.00 | 64.00 MB | 723.0 us | 92.8 GB/s | 23.2 GW/s | `1.000000` |
| **FP16** | 16.00 | 32.00 MB | 83.0 us | 404.2 GB/s | 202.1 GW/s | `1.000000` |
| **Q8_0 (TinyLlama)** | 8.50 | 17.00 MB | 39.0 us | **456.7 GB/s** | 429.8 GW/s | `0.999986` |
| **Q4_0** | 4.50 | 9.00 MB | 45.1 us | 209.1 GB/s | 371.8 GW/s | `0.995671` |
| **2-Bit Blk32** | 2.50 | 5.00 MB | 42.9 us | 122.1 GB/s | 390.7 GW/s | `0.912334` |
| **I2_S 1.58-bit (BitNet/Falcon3)** | **2.00** | **4.00 MB** | **24.0 us** | 175.1 GB/s | **700.5 GW/s** | `0.884537` *(PTQ; modelos treinados nativamente em 1.58-bit operam sem perda)* |
| **1-Bit Binary** | 1.25 | 2.50 MB | 85.5 us | 30.7 GB/s | 196.2 GW/s | `0.794679` |

**Conclusão arquitetural:**
- `I2_S` (`2` bits empacotados em bloco de `128` pesos = `32 bytes/bloco`, escala única por tensor) atinge **`700.5 GW/s` (`24.0 us`)**, **30.2× mais rápido que FP32**, **3.47× mais rápido que FP16** e **1.63× mais rápido que Q8_0**, reduzindo o footprint da matriz em **16×** vs FP32 (`4.0 MB` vs `64.0 MB`, cabendo com folga no Infinity Cache de `32 MB` da RX 6600).

---

## 3. Modelos Reais 100% na GPU via Megakernel Cooperativo Persistente (`1 CPU Launch`)

Todos os três modelos reais rodam **100% dentro da placa (prefill + camadas + LM Head + ArgMax + parada por EOS)** em **1 único `clEnqueueNDRangeKernel`** sem `enqueue_kernel`:

| Modelo & Quantização | Camadas / Dim | WGs Ótimos | Paridade (`L∞` / `MAE`) | 64-Tok (1 CPU Launch) | Chat End-to-End (1 CPU Launch) |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **TinyLlama-1.1B (`Q8_0`)** | 22L / 2048 | `56` | `7.58e-5` / `1.04e-5` (vs E6) | `638.33 ms` (**`100.3 tok/s`**) | `54 steps` em `511.68 ms` (**`105.5 step/s`**) — `"The capital of France is Paris."` |
| **BitNet-b1.58-2B-4T (`I2_S`)** | 30L / 2560 (`sub_norm` + `ReLU²`) | `84` | `4.83e-6` / `2.07e-10` (vs standalone) | `932.43 ms` (**`68.6 tok/s`**; `32t: 69.7 tok/s`) | EN-1 `56 steps` em `697.79 ms` (**`80.3 step/s`**, `EOS=<|eot_id|>`); EN-2 `58 steps` em `727.62 ms` (`79.7 step/s`) |
| **Falcon3-7B-Instruct (`I2_S`)** | 28L / 3072 | `84` | `9.54e-6` / `3.67e-10` (vs F2) | `1604.83 ms` (**`39.9 tok/s`**; `32t: 40.5 tok/s`) | EN `55 steps` em `1243.88 ms` (**`44.2 step/s`**, `EOS=11`); PT `86 steps` em `1891.21 ms` (**`45.5 step/s`**) |

### Correções Críticas Descobertas e Aplicadas durante F3
1. **Simetria de Barreira no `LM Head` (Falcon3-7B):** `VOCAB_SIZE / 2 = 65540` não é múltiplo de `8` (`65540 = 8192 * 8 + 4`), fazendo `row_pair 0..3` executarem uma iteração extra com `barrier(CLK_LOCAL_MEM_FENCE)` enquanto `row_pair 4..7` saíam do laço, desincronizando o hardware barrier na RDNA2 após o primeiro `LM Head`. O padding `padded_pairs = ((total_pairs + 7) / 8) * 8` com máscara `active_pair` zerou a divergência para **`L∞ = 9.54e-6`** e estabilizou **`40.5 tok/s` / `45.5 step/s`**.
2. **Arquitetura BitNet-b1.58-2B-4T Validada:** `token_embd.weight` (`F16`) compartilhada como LM Head (*tied embeddings*), `attn_sub_norm` e `ffn_sub_norm`, ativação `ReLU²(gate) * up`, multiplicação direta pela escala `I2_S`, RoPE consecutivo (`base = 500000.0`) e template Llama-3 (`<|start_header_id|>`, EOS `<|eot_id|>` = `128009` / `<|end_of_text|>` = `128001`). Observação factual: no decode greedy, o modelo 2B apresenta alta fluência em inglês e tendência a loop em português.

---

## 4. Runner Unificado (`src/gpu_master.nim`) e Artefatos

- CLI unificado sem dependências externas: [`src/gpu_master.nim`](file:///c:/Users/kbell/Downloads/usar%20a%20placa%20como%20um%20sistema%20proprio/src/gpu_master.nim)
  - `--study-bits` (estudo RX 6600 + 7 formatos)
  - `--model:tinyllama|bitnet|falcon3`
  - `--mode:persistent|dse` (`persistent` = 1 CPU launch cooperativo; `dse` = 1 CPU launch Device-Side Enqueue OpenCL 2.0)
  - `--bench`, `--prompt:"..."`, `--max-tokens:N`, `--wgs:N`
- Kernels persistentes F3:
  - [`f3_persistent_tinyllama.cl`](file:///c:/Users/kbell/Downloads/usar%20a%20placa%20como%20um%20sistema%20proprio/GPU-LLM-011/kernels/f3_persistent_tinyllama.cl)
  - [`f3_persistent_bitnet2b.cl`](file:///c:/Users/kbell/Downloads/usar%20a%20placa%20como%20um%20sistema%20proprio/GPU-LLM-011/kernels/f3_persistent_bitnet2b.cl)
  - [`f3_persistent_falcon3.cl`](file:///c:/Users/kbell/Downloads/usar%20a%20placa%20como%20um%20sistema%20proprio/GPU-LLM-011/kernels/f3_persistent_falcon3.cl)
