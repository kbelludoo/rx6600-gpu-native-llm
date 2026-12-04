# GPU-LLM-009 — RELATÓRIO TÉCNICO: FASE E6
## ROBUSTEZ, ESCALABILIDADE E PARIDADE NUMÉRICA ESTRITA
### Relatório Regenerado Deterministicamente a partir de `metrics_e6.json` (`GPU-LLM-010`)

> **Nota de Rastreabilidade:** A versão pré-hardening deste relatório (escrita em `12:08:54`, antes da reexecução em `12:13:25`) e o JSON correspondente foram preservados integralmente em `archive/e6_pre_hardening/`. Este documento foi gerado automaticamente por `generate_e6_report.nim` diretamente a partir de `metrics_e6.json` (`timestamp`: `2026-11-28T12:34:15-03:00`).

---

## 1. Metadados da Execução e Veredito

- **Hardware:** gfx1032 (RDNA2 gfx1032, OpenCL 2.0)
- **Timestamp do JSON Fonte (`metrics_e6.json`):** `2026-11-28T12:34:15-03:00`
- **Endurecimento Aplicado:** `GPU-LLM-010`
- **Verificações OpenCL:** `ENABLED (100% checked, 0 descartes)` (`\bdiscard\b` em `test_e6_robustness.nim` = 0)
- **Veredito Registrado no JSON:** `PASS`
- **Veredito Consolidado após Checagem de Artefatos:** **PASS LIMITADO**

---

## 2. Garantia Estrutural de Residência na GPU (P0.3)

- **Método de Verificação:** `structural_code_inspection` (inspeção estática da estrutura do fluxo de geração; **sem interceptação dinâmica de API** — `false`).
- **Loop de Geração (`for step in 0 ..< numGenTokens`):**
  - Contém `clFinish`: `false`
  - Contém `clWaitForEvents`: `false`
  - Contém `clEnqueueReadBuffer`: `false`
- **Sincronização Pós-Loop:** `clWaitForEvents(1, addr lastEv)`
- **Leituras Pós-Loop:** `clEnqueueReadBuffer(bufHistory_E6)` e `clEnqueueReadBuffer(bufLogitsHist_E6)`

---

## 3. Definição Precisa dos Intervalos Temporais (P1.3)

As métricas abaixo são medidas em intervalos distintos e **não devem ser somadas quando há sobreposição temporal**:

- **`submit_time_ms` ($T_{submit}$):** Host wall time from start to end of the OpenCL enqueue loop (T_submit_end - T_submit_start)
- **`wait_time_ms` ($T_{wait}$):** Host wall time blocked in clWaitForEvents(lastEv) after enqueue loop finishes
- **`total_host_time_ms` ($T_{total}$):** Host wall time from start of enqueue loop to completion of clWaitForEvents(lastEv); non-overlapping sum of submit_time_ms + wait_time_ms
- **`silicon_time_ms` ($T_{silicon}$):** GPU device execution time from CL_PROFILING_COMMAND_START(firstEv) to CL_PROFILING_COMMAND_END(lastEv); overlaps temporally with submit_time_ms and wait_time_ms and must NOT be added to them

---

## 4. Auditoria de Paridade Completa de Logits (E6 vs Referência Fase C)

| Prompt | Tokens Entrada | Tokens Gerados | Logits Comparados | Divergência Máx ($L_\infty$) | Passo / Vocab | Erro Médio (MAE) | NaN / Inf | Paridade Tokens | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `The capital of France is` | 6 | 32 | 1024000 | `0.00002909` | Passo 25, Idx 9179 | `0.00000223` | 0 / 0 | `true` | **PASS** |
| `Once upon a time` | 5 | 32 | 1024000 | `0.00001240` | Passo 0, Idx 3722 | `0.00000155` | 0 / 0 | `true` | **PASS** |
| `Explain the difference between CPU and GPU in one sentence:` | 13 | 32 | 1024000 | `0.00001526` | Passo 20, Idx 27208 | `0.00000171` | 0 / 0 | `true` | **PASS** |

### Textos Gerados e Tokens de Entrada Reais (Tokenizer GGUF)
- **`The capital of France is`**:
  - Tokens de Entrada (6): `[1,450,7483,310,3444,338]`
  - Texto Gerado (32 tokens): `" Paris.<0x0A><0x0A>2. B. C. The capital of Canada is Ottawa.<0x0A><0x0A>3. A. C. The capital of Australia is Can"`
- **`Once upon a time`**:
  - Tokens de Entrada (5): `[1,9038,2501,263,931]`
  - Texto Gerado (32 tokens): `", there was a young woman named Lily. She lived in a small village, surrounded by fields and forests. Lily was a kind and gentle person"`
- **`Explain the difference between CPU and GPU in one sentence:`**:
  - Tokens de Entrada (13): `[1,12027,7420,278,4328,1546,10808,322,22796,297,697,10541,29901]`
  - Texto Gerado (32 tokens): `" CPU is the central processing unit that manages the processing of data and instructions, while GPU is the graphics processing unit that handles graphics and visualization tasks.</s>"`

---

## 5. Matriz de Escalabilidade & Telemetria Estatística (5, 32, 128 e 256 tokens)

| Escala | Prompt | Entrada / Contexto | Reps (Ok/Plan/Fail) | Determ. | $T_{submit}$ Med (Mín–Máx, DP) | $T_{silicon}$ Med (Mín–Máx, DP) | $T_{wait}$ Med | $T_{total}$ Med | Tput Silício Med | Tput Host Med |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 5 | `The capital of France is` | 6 / 10 (<= 512) | 30/30/0 | `true` | 1.30 ms (0.74–12.04, 2.040) | 75.09 ms (71.18–77.55, 2.096) | 74.94 ms | 76.37 ms | 66.64 tok/s | 65.73 tok/s |
| 5 | `Once upon a time` | 5 / 9 (<= 512) | 30/30/0 | `true` | 1.27 ms (0.71–2.08, 0.345) | 72.81 ms (70.90–76.83, 1.606) | 72.69 ms | 73.92 ms | 68.80 tok/s | 67.66 tok/s |
| 5 | `Explain the difference between CPU and GPU in one sentence:` | 13 / 17 (<= 512) | 30/30/0 | `true` | 0.95 ms (0.77–1.61, 0.244) | 74.53 ms (71.29–76.58, 1.734) | 74.93 ms | 76.24 ms | 67.77 tok/s | 66.01 tok/s |
| 32 | `The capital of France is` | 6 / 37 (<= 512) | 30/30/0 | `true` | 5.71 ms (5.02–9.21, 0.942) | 474.08 ms (460.23–493.98, 9.547) | 470.51 ms | 477.44 ms | 67.74 tok/s | 67.22 tok/s |
| 32 | `Once upon a time` | 5 / 36 (<= 512) | 30/30/0 | `true` | 6.92 ms (5.23–34.94, 7.811) | 475.12 ms (458.94–492.74, 8.992) | 477.46 ms | 486.75 ms | 67.74 tok/s | 65.75 tok/s |
| 32 | `Explain the difference between CPU and GPU in one sentence:` | 13 / 44 (<= 512) | 30/30/0 | `true` | 6.20 ms (4.99–16.18, 2.080) | 475.43 ms (458.04–496.85, 10.958) | 469.89 ms | 479.92 ms | 67.58 tok/s | 67.06 tok/s |
| 128 | `The capital of France is` | 6 / 133 (<= 512) | 10/10/0 | `true` | 27.64 ms (22.70–64.48, 12.120) | 1858.11 ms (1833.70–1895.38, 17.466) | 1850.08 ms | 1881.77 ms | 69.07 tok/s | 68.24 tok/s |
| 128 | `Once upon a time` | 5 / 132 (<= 512) | 10/10/0 | `true` | 22.55 ms (20.52–25.60, 1.635) | 1843.55 ms (1822.14–1923.73, 31.498) | 1838.33 ms | 1859.18 ms | 69.58 tok/s | 68.94 tok/s |
| 128 | `Explain the difference between CPU and GPU in one sentence:` | 13 / 140 (<= 512) | 10/10/0 | `true` | 23.25 ms (20.06–40.38, 5.955) | 1847.50 ms (1826.04–1880.57, 14.531) | 1836.10 ms | 1861.75 ms | 69.32 tok/s | 68.79 tok/s |
| 256 | `The capital of France is` | 6 / 261 (<= 512) | 5/5/0 | `true` | 47.47 ms (43.74–51.92, 2.671) | 3763.34 ms (3690.33–3802.55, 44.559) | 3737.59 ms | 3789.51 ms | 68.02 tok/s | 67.55 tok/s |
| 256 | `Once upon a time` | 5 / 260 (<= 512) | 5/5/0 | `true` | 46.39 ms (46.05–55.92, 3.839) | 3738.83 ms (3692.69–3741.75, 18.489) | 3712.32 ms | 3766.64 ms | 68.47 tok/s | 67.97 tok/s |
| 256 | `Explain the difference between CPU and GPU in one sentence:` | 13 / 268 (<= 512) | 5/5/0 | `true` | 42.89 ms (40.93–79.64, 14.929) | 3720.06 ms (3674.03–3779.98, 40.410) | 3706.78 ms | 3749.67 ms | 68.82 tok/s | 68.27 tok/s |

> **Nota sobre Amostragem (P1.4):** 30 repetições (+ 1 warmup) foram executadas para as escalas de 5 e 32 tokens; 10 repetições (+ 1 warmup) para 128 tokens; 5 repetições (+ 1 warmup) para 256 tokens devido ao tempo total de execução em silício (~3,7 s por execução de 256 tokens).

---

## 6. Ledger Criptográfico SHA-256 (Calculado em Disco)

### 6.1 Arquivos Históricos Preservados (Fases C–E5 + Kernel E6)
| Arquivo | Descrição | SHA-256 |
| :--- | :--- | :--- |
| `kernels/tinyllama_phase_c.cl` | Fase C (Referência) | `CB0B7BF3756C4A4B03E9536A9865D77EF4E132785E75D62DAC1828AC3CD95390` |
| `kernels/tinyllama_phase_d_megakernel.cl` | Fase D (Megakernel) | `62F39520F8F4250E27E19E06F848C60B2E0F4BDABFE2E6D27F765DC45D5F6C44` |
| `kernels/tinyllama_phase_e.cl` | Fase E / E0-E1 | `141FCCD313B0A87ABED74F62EEB4829F29828692260E40AA90D4DDE82185591F` |
| `kernels/tinyllama_phase_e2.cl` | Fase E2 | `66F391CE652BC3C9655A76425A1BA0B1D6C85E5E5D18DE1EC31716C2C0758FF2` |
| `kernels/tinyllama_phase_e3.cl` | Fase E3 | `1D3512303D9803A63791379DA6E698465ADBD97282326952E32CF992D950F523` |
| `kernels/tinyllama_phase_e4.cl` | Fase E4 | `5168722F7F6C1F584DF7200838712F159A7C141C5E8B11728DB08BCA287FD6B9` |
| `kernels/tinyllama_phase_e5.cl` | Fase E5 | `234486C2EE44515D0499B4FC587AB65EDB27C94ACCE9F330BF16243C64C15D39` |
| `opencl_wrapper.nim` | Wrapper OpenCL (Compartilhado) | `2A27228C4F29B3D2D0DF8B605DB154B99272748311F92992633133C360A93EEF` |
| `test_e4_twenty_two_layers.nim` | Harness Fase E4 | `A0E835364E385A868DF08B93B85BAE1C68CE7BFAE7EF10F59E153830FD6F1F82` |
| `test_e5_gpu_resident_control.nim` | Harness Fase E5 | `B5A7579D5D45BB354A09ADC276A0DBD0D049BE543F338881CA46BB8390BF01C1` |
| `metrics_e5.json` | Métricas Fase E5 | `2520CCE734B73B3D54356233761D787707C8CD3C3374C19A5CC985369280939D` |
| `GPU_LLM_008_PHASE_E5.md` | Relatório Fase E5 | `F3CFAF1875BB537A5654FF6435D41AFA80274B9CA0138CA375C7F438BB3D72FA` |
| `kernels/tinyllama_phase_e6.cl` | Kernel Fase E6 (Intacto) | `115237F5F5C6A3BC211126A739CC796F2A496CB6940C6A005608E502CFAC2C17` |

### 6.2 Artefatos E6 Ativos e Logs (`GPU-LLM-010`)
| Arquivo | Descrição | SHA-256 |
| :--- | :--- | :--- |
| `kernels/tinyllama_phase_e6.cl` | Kernel Fase E6 (Intacto) | `115237F5F5C6A3BC211126A739CC796F2A496CB6940C6A005608E502CFAC2C17` |
| `test_e6_robustness.nim` | Harness E6 Endurecido (GPU-LLM-010) | `1422B2EA26310AC1A03886C26A6EF4818C61FEF88475B15636A6452EE673112A` |
| `metrics_e6.json` | JSON Definitivo E6 | `E45DB9ED5C6A08EA35F6806F2F2C65E79A2F6492E3046D67EBA497A56E0DF843` |
| `logs/gpu_llm_010_build_attempt1.log` | Log Compilação Tentativa 1 | `DAFF4B688A99EAC2B7D3979B483CD3D96E0EDB7CDBA7D8586BD56B504F51922F` |
| `logs/gpu_llm_010_run_attempt1.log` | Log Execução Tentativa 1 | `6AA7AE443774EAD30469C046EB5E1C4A23561915C6C980DD4A083AEBB3D3766E` |

### 6.3 Cópias Históricas Pré-Hardening Preservadas
| Arquivo | Descrição | SHA-256 |
| :--- | :--- | :--- |
| `archive/e6_pre_hardening/test_e6_robustness.nim` | Harness E6 pré-hardening | `90D99A05AC9DCB6D75BCC06545D47DCA2AEBC6F92C21F0FD8990F46F23C07D62` |
| `archive/e6_pre_hardening/metrics_e6.json` | JSON E6 pré-hardening (12:13:25) | `13ED28804775CD6D99A7B5CFEF7E105FA8554041DD38026B776FA19FDB6D00E2` |
| `archive/e6_pre_hardening/GPU_LLM_009_PHASE_E6.md` | Relatório E6 pré-hardening (12:08:54) | `6AEA7A78BD88B74AAD10564CB6DCED5DC91F96C10D4E9880198594B149E852EC` |
| `archive/e6_pre_hardening/run1_task2329_output.log` | Log execução pré-hardening (task-2329) | `24548EFAAE691CB26A20B2B425F28C87B6F05D7578007FAC889BBA3E6D89CC61` |
