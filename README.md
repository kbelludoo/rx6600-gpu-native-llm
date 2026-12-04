# rx6600-gpu-native-llm

**GPU-Resident LLM Inference & Uncached Bit-Width Benchmark Suite** written in **pure Nim 2.2+ (`--mm:orc`, zero external dependencies)** + **OpenCL C 2.0** for **AMD Radeon RX 6600 (`gfx1032`, RDNA2 Wave32)**.

## Key Engineering Results (AMD Radeon RX 6600)

- **Silicon Architecture & Synchronization:**
  - OpenCL 2.0 Device-Side Enqueue (`enqueue_kernel`) costs `38.08 us` synthetic (`~200+ us/op` in real LLM chains).
  - Replaced `enqueue_kernel` chains with a **Persistent Cooperative Megakernel** using device-scope atomic barriers (`1.38 us/barrier` @ `56 WGs`), running prefill + transformer layers + LM Head + ArgMax + EOS stop inside **1 single CPU kernel launch**.
  - Resolved AMD Driver `3652.0` `sub_group_reduce_add` bug (`136.0` instead of `528.0`) by using deterministic LDS reductions, and fixed RDNA2 `barrier(CLK_LOCAL_MEM_FENCE)` divergence in Falcon3-7B `LM Head` (`VOCAB_SIZE/2 = 65540`) via multiple-of-8 loop padding.

- **Uncached Multi-Buffer Bit-Width Study (`16384 x 16384`, `268,435,456` weights, cyclic `>= 512 MB` pools bypassing `32 MB` Infinity Cache, uniformly vectorized):**
  - `FP32` (`32.00 bpw`, `1024.00 MB x 2 = 2048 MB`): `8310.2 us` · `129.2 GB/s` · `32.3 GW/s` · `Cos=1.000000`
  - `FP16` (`16.00 bpw`, `512.00 MB x 2 = 1024 MB`): `4233.3 us` · `126.8 GB/s` · `63.4 GW/s` (`1.96x` vs FP32) · `Cos=1.000000`
  - `Q8_0` (`8.50 bpw`, `272.00 MB x 2 = 544 MB`): `3164.8 us` · `90.1 GB/s` · `84.8 GW/s` (`2.63x` vs FP32) · `Cos=0.999986`
  - `Q4_0` (`4.50 bpw`, `144.00 MB x 4 = 576 MB`): `1608.1 us` · `93.9 GB/s` · `166.9 GW/s` (`5.17x` vs FP32) · `Cos=0.995318`
  - `2-Bit Blk32` (`2.50 bpw`, `80.00 MB x 7 = 560 MB`): `1024.3 us` · `81.9 GB/s` · `262.1 GW/s` (`8.11x` vs FP32) · `Cos=0.912154`
  - **`I2_S 1.58-bit` (`2.00 bpw`, `64.00 MB x 8 = 512 MB`): `800.3 us` · `83.9 GB/s` · `335.4 GW/s`** *(10.38x faster than FP32, 3.95x faster than Q8_0)*
  - **`1-Bit Binary` (`1.25 bpw`, `40.00 MB x 13 = 520 MB`): `577.0 us` · `72.7 GB/s` · `465.2 GW/s`** *(14.40x faster than FP32)* · `Cos=0.804928`

  *(An earlier `4096 x 4096` measurement showed `453 GB/s` for Q8_0 and `31.5x` for I2_S because `<= 32 MB` weight buffers remained resident inside the RX 6600 `32 MB` Infinity Cache while FP32 spilled at `64 MB` and Q4/2-bit/1-bit used unvectorized loops. Cycling `>= 512 MB` pools with uniform vectorization isolates true GDDR6 VRAM streaming scaling.)*

- **External Oracles & Multi-Position (`> 128` tokens) Verification ([`references/`](references/)):**
  - **Upstream `llama.cpp` `0.9.0-dev` (`b12340`, CPU Haswell `ggml-cpu-haswell.dll`):** `6/6` exact token ID parity (`llama-tokenize.exe`, up to `187` tokens); logits on `TinyLlama Q8_0` at `pos=0`, `pos=14`, and `pos=186 (> 128)` achieve **`top-1` `100%`, `top-5` `5/5`, Pearson `r >= 0.9990`** ([`references/oracle_tinyllama_llamacpp.txt`](references/oracle_tinyllama_llamacpp.txt)). *(Note: this `llama-bin` build is CPU-only and rejects `I2_S` tensor type `36`; see [`references/oracle_env_probe.txt`](references/oracle_env_probe.txt).)*
  - **Independent Pure-CPU `float64` GGUF Evaluator ([`references/oracle_fp64_all3.nim`](references/oracle_fp64_all3.nim)):** Verified **TinyLlama-1.1B**, **BitNet-b1.58-2B**, and **Falcon3-7B** across `pos=0`, `pos=15`, and **`pos=140 (> 128)`**: **`top-1` `100%`, `top-5` `5/5`, Pearson `r = 1.0000000`, `L_inf <= 3.27e-5`** ([`references/oracle_fp64_all3.txt`](references/oracle_fp64_all3.txt)).

- **Real Models End-to-End on RX 6600 (`1 CPU Launch`):**

| Model | Format | Oracle Parity (`pos=0, 15, 140+`) | 64-Tok (1 Launch) | E2E Chat (`gpu_master`) |
| :--- | :---: | :---: | :---: | :--- |
| **TinyLlama-1.1B** | `Q8_0` | `r = 1.0000000` (FP64) / `r >= 0.9990` (`llama.cpp`) | **`101.3 tok/s`** | **`102.5 tok/s`** (`32t`), **`106.9 step/s`** |
| **BitNet-b1.58-2B-4T** | `I2_S` | `r = 1.0000000`, `L_inf <= 7.69e-6` (FP64) | **`69.9 tok/s`** | **`71.0 tok/s`** (`32t`), **`74.2 step/s`** (EN `User:...<|eot_id|>Assistant:`) |
| **Falcon3-7B-Instruct** | `I2_S` | `r = 1.0000000`, `L_inf <= 1.22e-5` (FP64) | **`40.0 tok/s`** | **`40.6 tok/s`** (`32t`), **`44.8 step/s`** |

## Known Limitations
1. **No GPU `llama-bench` / `bitnet.cpp` Baseline Installed:** Local `deps/llama-bin` only provides CPU Haswell execution (`tinyllama pp128 = 95.65 tok/s`, `tg64 = 23.03 tok/s` on 6 threads in [`references/oracle_llamabench_cpu.txt`](references/oracle_llamabench_cpu.txt)). Cross-engine GPU-vs-GPU throughput against `llama.cpp` Vulkan/HIP has not been benchmarked here.
2. **Co-Residency Assumption in Persistent Barriers:** Device-scope atomic spin barriers assume all launched workgroups (`56`–`84` WGs on RX 6600's `14 WGPs`) execute concurrently; OpenCL does not guarantee forward progress for non-resident persistent workgroups across arbitrary drivers/GPUs.
3. **Strict Context Bound & Greedy Decoding:** `MAX_CONTEXT = 512` is enforced fail-closed (`prompt_len >= 512` aborts cleanly). BitNet-b1.58-2B uses greedy `argmax` (`temp=0`), which answers coherently in English under `User:...<|eot_id|>Assistant:` (`--bitnet-tpl:user`, fixing Llama-3 prompt echoing) while still looping in Portuguese without sampling/repetition penalty.

## Quick Start

Place compatible GGUF weights under `models/` (`tinyllama-1.1b-chat-v1.0.Q8_0.gguf`, `bitnet-b1.58-2B-4T.i2_s.gguf`, `falcon3-7b-instruct.i2_s.gguf`), compile with **Nim 2.2+**, and run:

```powershell
nim c -d:release --mm:orc -o:gpu_master.exe src\gpu_master.nim

.\gpu_master.exe --study-bits
.\gpu_master.exe --model:tinyllama --bench --prompt:"What is the capital of France?"
.\gpu_master.exe --model:bitnet --bench --prompt:"Explain in two short sentences how a GPU works."
.\gpu_master.exe --model:falcon3 --bench --prompt:"Explain in two short sentences how a GPU works."
```

## Key Files
- Unified CLI Runner: [`src/gpu_master.nim`](src/gpu_master.nim)
- Persistent Cooperative Megakernels: [`GPU-LLM-011/kernels/`](GPU-LLM-011/kernels/)
- External Oracle Definitions, Thresholds & Captures: [`references/`](references/)
- Verification & Benchmark Suites: [`GPU-LLM-011/tests/`](GPU-LLM-011/tests/)
- Full Silicon/Bits & Persistent Report: [`GPU-LLM-011/docs/GPU_LLM_011_SILICON_BITS_AND_PERSISTENT_REPORT.md`](GPU-LLM-011/docs/GPU_LLM_011_SILICON_BITS_AND_PERSISTENT_REPORT.md)
- Cryptographic Integrity Manifest (`SHA256SUMS`): [`GPU-LLM-011/SHA256SUMS`](GPU-LLM-011/SHA256SUMS)
- License: [`LICENSE`](LICENSE)
