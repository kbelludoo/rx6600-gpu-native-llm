# rx6600-gpu-native-llm

**100% GPU-Autonomous LLM Inference & Silicon/Bit-Width Benchmark Suite** written in **pure Nim 2.2+ (`--mm:orc`, zero external dependencies)** + **OpenCL C 2.0** for **AMD Radeon RX 6600 (`gfx1032`, RDNA2 Wave32)**.

## Key Engineering Results (AMD Radeon RX 6600)

- **Silicon Architecture & Synchronization Breakthrough:**
  - OpenCL 2.0 Device-Side Enqueue (`enqueue_kernel`) costs `38.08 us` synthetic (`~200+ us/op` in real LLM chains).
  - Replaced `enqueue_kernel` chains with a **Persistent Cooperative Megakernel** using device-scope atomic barriers (`1.38 us/barrier` @ `56 WGs`), running prefill + transformer layers + LM Head + ArgMax + EOS stop inside **1 single CPU kernel launch**.
  - Resolved AMD Driver `3652.0` `sub_group_reduce_add` bug (`136.0` instead of `528.0`) by using deterministic LDS reductions, and fixed RDNA2 `barrier(CLK_LOCAL_MEM_FENCE)` divergence in Falcon3-7B `LM Head` (`VOCAB_SIZE/2 = 65540`) via multiple-of-8 loop padding.

- **Empirical Bit-Width Study (`4096 × 4096`, `16,777,216` weights):**
  - `FP32` (`32.00 bpw`, `64.00 MB`): `725.0 us` · `23.1 GW/s` · `Cos=1.000000`
  - `FP16` (`16.00 bpw`, `32.00 MB`): `83.6 us` · `200.6 GW/s` · `Cos=1.000000`
  - `Q8_0` (`8.50 bpw`, `17.00 MB`): `39.3 us` · `426.6 GW/s` (`453.3 GB/s`) · `Cos=0.999986`
  - `Q4_0` (`4.50 bpw`, `9.00 MB`): `45.1 us` · `371.6 GW/s` · `Cos=0.995671`
  - `2-Bit Blk32` (`2.50 bpw`, `5.00 MB`): `43.0 us` · `390.2 GW/s` · `Cos=0.912334`
  - **`I2_S 1.58-bit` (`2.00 bpw`, `4.00 MB`): `23.0 us` · `728.9 GW/s`** *(31.5x faster than FP32, 1.7x faster than Q8_0)*
  - `1-Bit Binary` (`1.25 bpw`, `2.50 MB`): `85.5 us` · `196.3 GW/s` · `Cos=0.794679`

- **Three Real Models Running 100% on GPU (`1 CPU Launch`, Strict Parity Verified):**

| Model | Format | Parity (`L∞` / `MAE`) | 64-Tok (1 Launch) | E2E Chat (`gpu_master`) |
| :--- | :---: | :---: | :---: | :--- |
| **TinyLlama-1.1B** | `Q8_0` | `7.58e-5` / `1.04e-5` | **`100.3 tok/s`** | **`102.2 tok/s`** (`32t`), **`102.0 step/s`** |
| **BitNet-b1.58-2B-4T** | `I2_S` | `4.83e-6` / `2.07e-10` | **`68.4 tok/s`** | **`71.0 tok/s`** (`32t`), **`82.2 step/s`** (EN, `EOS=<|eot_id|>`) |
| **Falcon3-7B-Instruct** | `I2_S` | `9.54e-6` / `3.67e-10` | **`39.7 tok/s`** | **`40.6 tok/s`** (`32t`), **`44.1 step/s`** (EN & PT, `EOS=11`) |

## Quick Start

Place compatible GGUF weights under `models/` (`tinyllama-1.1b-chat-v1.0.Q8_0.gguf`, `bitnet-b1.58-2B-4T.i2_s.gguf`, `falcon3-7b-instruct.i2_s.gguf`), compile with **Nim 2.2+**, and run:

```powershell
nim c -d:release --mm:orc -o:gpu_master.exe src\gpu_master.nim

.\gpu_master.exe --study-bits
.\gpu_master.exe --model:tinyllama --bench --prompt:"What is the capital of France?"
.\gpu_master.exe --model:bitnet --bench --prompt:"What is an AMD GPU in one short sentence?"
.\gpu_master.exe --model:falcon3 --bench --prompt:"Explique em uma frase curta o que e uma GPU AMD."
```

## Key Files
- Unified CLI Runner: [`src/gpu_master.nim`](src/gpu_master.nim)
- Persistent Cooperative Megakernels: [`GPU-LLM-011/kernels/`](GPU-LLM-011/kernels/)
- Verification & Benchmark Suites: [`GPU-LLM-011/tests/`](GPU-LLM-011/tests/)
- Full Silicon/Bits & Persistent Report: [`GPU-LLM-011/docs/GPU_LLM_011_SILICON_BITS_AND_PERSISTENT_REPORT.md`](GPU-LLM-011/docs/GPU_LLM_011_SILICON_BITS_AND_PERSISTENT_REPORT.md)
- Cryptographic Integrity Manifest (`86/86` verified): [`GPU-LLM-011/SHA256SUMS`](GPU-LLM-011/SHA256SUMS)
- Blind Review Trail: [`PROCESSO.md`](PROCESSO.md)

## Mini IA do motor (ajusta execução, não gera)

`src/mini_ia.nim`: mini IA especialista somente neste programa,
pesos ternários -1/0/+1 (1,58 bit, 5 por byte — o mesmo espírito
do I2_S medido neste repo). Lê medidas internas da inferência
(tokens do prompt, VRAM livre, tok/s medido, bits por peso,
tamanho do modelo) e sugere regime de execução dentro dos tetos
que o programa já usa: workgroups 28/56/84, chunk de prefill
32–512 e máximo de tokens até 512. Não conversa e **não toca no
megakernel nem nos pesos do modelo**. Aprende com o tok/s medido
via `aprender`. Teste sem GPU: `tests/test_mini_ia.nim`.
**Log da mini IA:** cada aprendizado anexa uma linha legível em `mini_ia.log` (`ts= entradas= ajuste= resultado= pesos=<hex ternário>`), pra IA/programador ler depois; ao abrir com `miniIaComLog()` ela retoma os pesos da última linha válida e não perde o que coletou. Zerar: apagar o arquivo ou `zerarLog()`.
**Ligada no loop:** `src/mini_ia_loop.nim` conecta a mini IA ao ciclo de geração do `gpu_master` (persistent e DSE, 3 modelos) — cada geração aprende com o tok/s medido no launch, bom/ruim pelo limiar de 90% do tok/s de 64 tokens publicado acima (TinyLlama 100,3; BitNet 68,4; Falcon3 39,7), e grava `mini_ia.log` em produção. Limites: VRAM livre entra neutra (não medida nesse ponto) e o ajuste ainda não muda wgs/maxTokens. Teste sem GPU: `tests/test_mini_ia_loop.nim`.
