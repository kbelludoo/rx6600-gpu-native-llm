# Pre-Registered External Oracle Thresholds

Recorded **before** executing external oracle comparisons on branch `fix/oracle-and-cache-hardening`.
No threshold below may be relaxed after observing runtime outputs; any divergence outside these limits must be reported verbatim as a failure/divergence.

## 1. Tokenizer Parity (`TinyLlama Q8_0` vs `llama-tokenize.exe`)
- **External binary**: `deps/llama-bin/llama-tokenize.exe` (`llama.cpp` `0.9.0-dev` build `12340`, commit `8954f1948`).
- **Scope**: Representative single-turn, multi-line (`\n\n`), special-token (`<|system|>`, `</s>`, `<|user|>`, `<|assistant|>`), numeric/punctuation, and long (`> 128` tokens) prompts.
- **Threshold**: `100%` exact integer token ID sequence match (`spEncode` vs `llama-tokenize.exe`).
- **Note on `BitNet-b1.58-2B` and `Falcon3-7B`**: Upstream `llama-tokenize.exe` rejects GGUF files containing `I2_S` (`tensor type 36`, `TYPE_IQ4_NL_4_4 REMOVED`), so BitNet/Falcon3 tokenization is validated against GGUF `tokenizer.ggml.tokens` / `merges` / `token_type` (`== 3` special tokens and `\n\n` single-token merges) plus decode-roundtrip tests.

## 2. Logit Parity vs `llama.cpp` CPU (`TinyLlama Q8_0`)
- **External oracle**: Upstream `llama.cpp` CPU backend (`llama.dll` / `ggml-cpu-haswell.dll`, which quantizes activations to `Q8_0` on CPU).
- **Test positions**: Multiple positions including `pos = 0`, `pos = 15`, and `pos >= 140` (strictly `> 128` tokens to exercise the stride-128 attention KV loop).
- **Thresholds**:
  - `top-1` argmax match: `100%` (any near-tie < 0.02 logit gap reported explicitly).
  - `top-5` overlap: `>= 4 / 5` at every tested position.
  - Pearson correlation `r` (full 32,000-logit vector): `r >= 0.999` at every tested position.

## 3. Logit Parity vs Independent Pure-CPU FP64 Reference (`TinyLlama`, `BitNet-2B`, `Falcon3-7B`)
- **External oracle**: Standalone pure-Nim FP64 scalar CPU GGUF evaluator (`references/oracle_fp64_all3.nim`, zero OpenCL code shared with GPU kernels, no `Q8_0` activation quantization).
- **Test positions**: `pos = 0`, `pos = 15`, and `pos >= 140` (`> 128` tokens) on all 3 models.
- **Thresholds**:
  - `top-1` argmax match: `100%` at every tested position.
  - `top-5` overlap: `5 / 5` at every tested position.
  - Pearson correlation `r` (full vocabulary vector): `r >= 0.99999` at every tested position.
  - `L_inf` max absolute logit error: `< 5e-3` at every tested position.

## 4. Uncached Bit-Width Benchmark (`>= 256 MB` Cyclic Buffers > 32 MB Infinity Cache)
- **Requirement**: All 7 formats (`FP32`, `FP16`, `Q8_0`, `Q4_0`, `2-Bit`, `I2_S`, `1-Bit`) must use uniformly vectorized OpenCL `uint4`/`float4` loads/accumulators and rotate across multiple independent weight buffers totaling well above RX 6600's `32 MB` Infinity Cache on every measured dispatch, with cosine similarity verified against CPU float scalar dot products.
