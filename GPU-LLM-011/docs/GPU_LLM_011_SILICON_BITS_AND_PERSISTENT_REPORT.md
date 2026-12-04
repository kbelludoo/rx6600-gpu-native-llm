# GPU-LLM-011: Estudo de Silício RX 6600, Quantização (1-bit a FP32), Oráculos Externos e Execução Cooperativa Persistente (F3)

## 1. Anatomia de Silício Medida na AMD Radeon RX 6600 (`gfx1032`)

Medições diretas via driver OpenCL 2.0 na GPU instalada (`AMD Radeon RX 6600`, `14 WGPs / 28 CUs`, Wave32):

| Propriedade | Valor Verificado | Impacto de Engenharia |
| :--- | :--- | :--- |
| Arquitetura / ISA | RDNA2 `gfx1032` (`OpenCL C 2.0`) | `14 WGPs` (`28 CUs`), `4 SIMDs/CU` |
| Largura Nativa de Wavefront | **Wave32 (`32` threads)** | Workgroups múltiplos de `128` (`4 waves`) ocupam 4 SIMDs |
| Clock / VRAM / Cache | `2044 MHz`, `8176.0 MB` GDDR6 (`224 GB/s` teóricos), `64 KB LDS/CU`, `32 MB` Infinity Cache | Pools `>= 512 MB` eliminam reuso no Infinity Cache de `32 MB` |
| Subgroups OpenCL (`cl_khr_subgroups`) | `sub_group_size=32`, porém `sub_group_reduce_add(1..32)` retornou `136.0` (vs `528.0`) | **Restrição do driver AMD 3652.0:** redução determinística usa `LDS l_red` + `barrier(CLK_LOCAL_MEM_FENCE)` |
| Device-Side Enqueue (`enqueue_kernel`) | **`38.08 us/enqueue`** (`200 ops = 7.616 ms`), `~200+ us/op` em cadeias LLM reais | ~180 operadores/token gastam `~30–40 ms` em fila on-device |
| **Barreira Cooperativa Global (`atomic`, `memory_scope_device`)** | **`1.38 us/barreira`** @ `56 WGs` (`1.58 us` @ `28 WGs`, `1.82 us` @ `112 WGs`) | Loop autoregressivo executado em **1 único CPU launch** (`0 enqueue_kernel`); assume co-residência dos WGs na GPU |

---

## 2. Estudo Empírico de Largura de Bits (`1-bit` a `FP32`) Sem Reuso de Cache (`16384 × 16384`)

Para eliminar o viés do Infinity Cache (`32 MB`) observado na versão inicial `4096 × 4096` (onde matrizes `<= 32 MB` atingiram até `453 GB/s` no cache enquanto `FP32` `64 MB` lia da VRAM, e `Q4_0`/`2-Bit`/`1-Bit` rodavam loops escalares), todos os 7 kernels foram **vetorizados uniformemente** (`vload4`/`vload8`/`vload16`) e executados sobre matrizes **`16384 × 16384` (`268,435,456` pesos)** rotacionando entre múltiplas cópias independentes (`>= 512 MB`–`2048 MB` por formato; fonte: [`rx6600_silicon_bits_study.json`](../metrics/rx6600_silicon_bits_study.json)):

| Formato | Bits/Peso | Matriz / Pool Rotativo | Tempo Silício | Banda Efetiva | Throughput | Speedup vs FP32 | Cosine Sim (vs CPU FP64) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **FP32** | 32.00 | 1024 MB (`x2 = 2048 MB`) | 8310.2 us | 129.2 GB/s | 32.3 GW/s | `1.00×` | `1.000000` |
| **FP16** | 16.00 | 512 MB (`x2 = 1024 MB`) | 4233.3 us | 126.8 GB/s | 63.4 GW/s | `1.96×` | `1.000000` |
| **Q8_0 (TinyLlama)** | 8.50 | 272 MB (`x2 = 544 MB`) | 3164.8 us | 90.1 GB/s | 84.8 GW/s | `2.63×` | `0.999986` |
| **Q4_0** | 4.50 | 144 MB (`x4 = 576 MB`) | 1608.1 us | 93.9 GB/s | 166.9 GW/s | `5.17×` | `0.995318` |
| **2-Bit Blk32** | 2.50 | 80 MB (`x7 = 560 MB`) | 1024.3 us | 81.9 GB/s | 262.1 GW/s | `8.11×` | `0.912154` |
| **I2_S 1.58-bit** | **2.00** | **64 MB (`x8 = 512 MB`)** | **800.3 us** | 83.9 GB/s | **335.4 GW/s** | **`10.38×`** | `0.887558` *(PTQ)* |
| **1-Bit Binary** | **1.25** | **40 MB (`x13 = 520 MB`)** | **577.0 us** | 72.7 GB/s | **465.2 GW/s** | **`14.40×`** | `0.804928` *(PTQ)* |

**Observações factuais:**
1. Fora do Infinity Cache, a banda efetiva medida fica dentro do teto físico GDDR6 da RX 6600 (`72.7–129.2 GB/s < 224 GB/s`).
2. Com vetorização uniforme e leitura fria em VRAM, o ganho escala monotonicamente conforme o tamanho em bits cai: **`I2_S`** alcança **`10.38×` sobre FP32** (`3.95×` sobre `Q8_0`), e **`1-Bit Binary`** alcança **`14.40×` sobre FP32**.

---

## 3. Validação por Oráculos Externos (Pré-Registrada em `references/`)

Os critérios foram registrados antes da execução em [`ORACLE_THRESHOLDS.md`](../../references/ORACLE_THRESHOLDS.md):

1. **Tokenizer & Ambiente (`llama-bin` `0.9.0-dev` b12340 CPU-only):**
   - Probe gravado em [`oracle_env_probe.txt`](../../references/oracle_env_probe.txt): apenas backend CPU AVX2 Haswell (0 GPUs Vulkan/HIP); carrega `TinyLlama Q8_0` e rejeita `I2_S` tipo `36` (`BitNet-2B` e `Falcon3-7B`).
   - `spEncode` validado `6/6` (100% IDs exatos vs `llama-tokenize.exe`), incluindo prompt de `187` tokens (`> 128`), `<|system|>`, `</s>`, `<|user|>`, `<|assistant|>` e numerais.
   - Varredura integral dos `131,080` tokens de `Falcon3-7B` ([`falcon3_vocab_scan.txt`](../../references/falcon3_vocab_scan.txt)): `<|user|>`, `<|assistant|>` e `<|system|>` não existem como tokens especiais (`type == 3`) no GGUF.

2. **Logits vs `llama.dll` CPU (`TinyLlama Q8_0`, ativações `Q8_0` na CPU):**
   - Relatório em [`oracle_tinyllama_llamacpp.txt`](../../references/oracle_tinyllama_llamacpp.txt):
     - `pos = 0`: `top1 = 529` exato, `top5 = 5/5`, Pearson `r = 0.999016`
     - `pos = 14`: `top1 = 13` exato, `top5 = 5/5`, Pearson `r = 0.999903`
     - `pos = 186 (> 128)`: `top1 = 14624` exato, `top5 = 5/5`, Pearson `r = 0.999925`

3. **Logits vs Referência Independente Pure-CPU `float64` ([`oracle_fp64_all3.nim`](../../references/oracle_fp64_all3.nim)):**
   - Relatório em [`oracle_fp64_all3.txt`](../../references/oracle_fp64_all3.txt) cobrindo `pos = 0`, `pos = 15` e `pos = 140 (> 128)`:
     - **TinyLlama-1.1B (`Q8_0`):** `100%` top-1, `5/5` top-5, `r = 1.0000000`, `L_inf <= 3.27e-5`
     - **BitNet-b1.58-2B (`I2_S`):** `100%` top-1, `5/5` top-5, `r = 1.0000000`, `L_inf <= 7.69e-6`
     - **Falcon3-7B (`I2_S`):** `100%` top-1, `5/5` top-5, `r = 1.0000000`, `L_inf <= 1.22e-5`

---

## 4. Desempenho End-to-End & Limitações Conhecidas (`src/gpu_master.nim`)

| Modelo | WGs | `32-tok` (1 Launch) | `64-tok` (1 Launch) | Chat E2E (`gpu_master`) |
| :--- | :---: | :---: | :---: | :--- |
| **TinyLlama-1.1B (`Q8_0`)** | `56` | `312.32 ms` (**`102.5 tok/s`**) | `631.75 ms` (**`101.3 tok/s`**) | `48 steps` em `449.21 ms` (**`106.9 step/s`**) |
| **BitNet-b1.58-2B (`I2_S`)** | `84` | `450.78 ms` (**`71.0 tok/s`**) | `916.21 ms` (**`69.9 tok/s`**) | `79 steps` em `1064.81 ms` (**`74.2 step/s`**) |
| **Falcon3-7B (`I2_S`)** | `84` | `787.78 ms` (**`40.6 tok/s`**) | `1599.75 ms` (**`40.0 tok/s`**) | `90 steps` em `2009.64 ms` (**`44.8 step/s`**) |

- Baseline CPU local (`llama-bench.exe`, 6 threads AVX2 Haswell): `TinyLlama Q8_0 pp128 = 95.65 tok/s`, `tg64 = 23.03 tok/s` ([`oracle_llamabench_cpu.txt`](../../references/oracle_llamabench_cpu.txt)). Não há backend GPU Vulkan/HIP no `llama-bin` local para comparação GPU-vs-GPU.
- **BitNet Template & Greedy Decoding:** alterado de formato Llama-3 (`<|start_header_id|>`, que ecoava prompts em inglês) para `--bitnet-tpl:user` (`User: ...<|eot_id|>Assistant:`, conforme issue #688 do `microsoft/BitNet`). Sob decode greedy sem repetition penalty, respostas em inglês são coerentes e respostas em português ainda podem entrar em loop de repetição.
- **Guard de Contexto:** [`src/gpu_master.nim`](../../src/gpu_master.nim) rejeita de modo fail-closed prompts com `>= 512` tokens (`KV cache MAX_SEQ=512`).
- **Kernels F3:** [`f3_persistent_tinyllama.cl`](../kernels/f3_persistent_tinyllama.cl), [`f3_persistent_bitnet2b.cl`](../kernels/f3_persistent_bitnet2b.cl), [`f3_persistent_falcon3.cl`](../kernels/f3_persistent_falcon3.cl).
