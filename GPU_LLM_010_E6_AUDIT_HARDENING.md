# GPU-LLM-010 — E6 AUDIT HARDENING
## Saneamento das Falhas da Auditoria Independente e Sincronização Criptográfica de Artefatos

- **Status Inicial do Hardening:** `PASS LIMITADO`
- **Status Resultante dos Artefatos Gerados:** **PASS LIMITADO** *(sujeito à confirmação cega independente)*
- **Timestamp do JSON Base (`metrics_e6.json`):** `2026-11-28T12:34:15-03:00`

---

## 1. As Três Falhas Originais Endereçadas

1. **P0.1 — Descarte de Código de Retorno em `clGetProgramBuildInfo`:**
   - *Falha original:* Linhas 180 e 204 de `archive/e6_pre_hardening/test_e6_robustness.nim` usavam `discard clGetProgramBuildInfo(...)`, contradizendo a declaração de zero descartes OpenCL.
   - *Correção aplicada:* Substituído por consulta em duas etapas (`logSize` e depois buffer) verificada por `checkCl(...)`, validação de contagem `numP >= 1` / `numD >= 1`, `nameLen > 0`, `uploadedBytes == totalModelBytes`, `checkNotNull` em todos os handles/eventos, checagem `tEndNs >= tStartNs`, verificação do warmup e `clRelease*` com `checkCl` ao final.
   - *Prova estática atual:* Busca por palavra inteira `\bdiscard\b` em `test_e6_robustness.nim` = **0 ocorrências**.
2. **P0.3 — Contadores Fictícios de Residência:**
   - *Falha original:* `syncCountInLoop` e `readCountInLoop` eram inicializados em 0 e nunca incrementados, mas reportados como evidência instrumentada.
   - *Correção aplicada:* Variáveis removidas. A garantia é documentada com precisão como **inspeção estrutural do fluxo** (`structural_code_inspection`, `dynamic_api_interception = false`): o loop `for step in 0 ..< numGenTokens` não contém `clFinish`, `clWaitForEvents` nem `clEnqueueReadBuffer`.
3. **Desincronização Relatório ↔ JSON e Sobrescrita Acidental:**
   - *Falha original:* `archive/e6_pre_hardening/GPU_LLM_009_PHASE_E6.md` (`12:08:54`) não correspondia a `archive/e6_pre_hardening/metrics_e6.json` (`12:13:25`).
   - *Correção aplicada:* Adicionada flag `--out=<path>` em `test_e6_robustness.nim` e criado o gerador determinístico `generate_e6_report.nim`, que lê diretamente `metrics_e6.json` e calcula SHA-256 real em disco.

---

## 2. Registro Fiel de Tentativas de Compilação e Execução

- **Compilação (`logs/gpu_llm_010_build_attempt1.log`):** Compilado com `nim c -d:release --mm:orc test_e6_robustness.nim` após corrigir 2 literais de string que continham a palavra `discard` (`select-string` pré-build garantiu 0 ocorrências antes da invocação do compilador). Tentativa 1 concluída com **código de saída 0**.
- **Execução (`logs/gpu_llm_010_run_attempt1.log`):** Executado `test_e6_robustness.exe --out=metrics_e6.json`. Tentativa 1 concluída com **código de saída 0**, gerando `metrics_e6.json` (`2026-11-28T12:34:15-03:00`).
- **Preservação do Kernel E6:** `kernels/tinyllama_phase_e6.cl` permaneceu 100% intacto (`SHA-256 = 115237F5F5C6A3BC211126A739CC796F2A496CB6940C6A005608E502CFAC2C17`).

---

## 3. Inventário dos Artefatos Históricos Pré-Hardening (`archive/e6_pre_hardening/`)

| Arquivo Arquivado | Propósito | SHA-256 Preservado |
| :--- | :--- | :--- |
| `archive/e6_pre_hardening/test_e6_robustness.nim` | Harness E6 pré-hardening | `90D99A05AC9DCB6D75BCC06545D47DCA2AEBC6F92C21F0FD8990F46F23C07D62` |
| `archive/e6_pre_hardening/metrics_e6.json` | JSON E6 pré-hardening (12:13:25) | `13ED28804775CD6D99A7B5CFEF7E105FA8554041DD38026B776FA19FDB6D00E2` |
| `archive/e6_pre_hardening/GPU_LLM_009_PHASE_E6.md` | Relatório E6 pré-hardening (12:08:54) | `6AEA7A78BD88B74AAD10564CB6DCED5DC91F96C10D4E9880198594B149E852EC` |
| `archive/e6_pre_hardening/run1_task2329_output.log` | Log execução pré-hardening (task-2329) | `24548EFAAE691CB26A20B2B425F28C87B6F05D7578007FAC889BBA3E6D89CC61` |

---

## 4. Resultados Espelhados de `metrics_e6.json`

### 4.1 Paridade Completa de Logits (vs Fase C)
| Prompt | Logits Comparados | $L_\infty$ | MAE | NaN/Inf | Tokens Match | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `The capital of France is` | 1024000 | `0.00002909` | `0.00000223` | 0/0 | `true` | **PASS** |
| `Once upon a time` | 1024000 | `0.00001240` | `0.00000155` | 0/0 | `true` | **PASS** |
| `Explain the difference between CPU and GPU in one sentence:` | 1024000 | `0.00001526` | `0.00000171` | 0/0 | `true` | **PASS** |

### 4.2 Escalabilidade (5, 32, 128 e 256 tokens)
| Escala | Prompt | Contexto | Ok/Plan/Fail | $T_{submit}$ Med | $T_{silicon}$ Med | $T_{wait}$ Med | $T_{total}$ Med | Tput Silício Med |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 5 | `The capital of France is` | 10 | 30/30/0 | 1.30 ms | 75.09 ms | 74.94 ms | 76.37 ms | 66.64 tok/s |
| 5 | `Once upon a time` | 9 | 30/30/0 | 1.27 ms | 72.81 ms | 72.69 ms | 73.92 ms | 68.80 tok/s |
| 5 | `Explain the difference between CPU and GPU in one sentence:` | 17 | 30/30/0 | 0.95 ms | 74.53 ms | 74.93 ms | 76.24 ms | 67.77 tok/s |
| 32 | `The capital of France is` | 37 | 30/30/0 | 5.71 ms | 474.08 ms | 470.51 ms | 477.44 ms | 67.74 tok/s |
| 32 | `Once upon a time` | 36 | 30/30/0 | 6.92 ms | 475.12 ms | 477.46 ms | 486.75 ms | 67.74 tok/s |
| 32 | `Explain the difference between CPU and GPU in one sentence:` | 44 | 30/30/0 | 6.20 ms | 475.43 ms | 469.89 ms | 479.92 ms | 67.58 tok/s |
| 128 | `The capital of France is` | 133 | 10/10/0 | 27.64 ms | 1858.11 ms | 1850.08 ms | 1881.77 ms | 69.07 tok/s |
| 128 | `Once upon a time` | 132 | 10/10/0 | 22.55 ms | 1843.55 ms | 1838.33 ms | 1859.18 ms | 69.58 tok/s |
| 128 | `Explain the difference between CPU and GPU in one sentence:` | 140 | 10/10/0 | 23.25 ms | 1847.50 ms | 1836.10 ms | 1861.75 ms | 69.32 tok/s |
| 256 | `The capital of France is` | 261 | 5/5/0 | 47.47 ms | 3763.34 ms | 3737.59 ms | 3789.51 ms | 68.02 tok/s |
| 256 | `Once upon a time` | 260 | 5/5/0 | 46.39 ms | 3738.83 ms | 3712.32 ms | 3766.64 ms | 68.47 tok/s |
| 256 | `Explain the difference between CPU and GPU in one sentence:` | 268 | 5/5/0 | 42.89 ms | 3720.06 ms | 3706.78 ms | 3749.67 ms | 68.82 tok/s |

---

## 5. Ledger SHA-256 Final (Verificável via `Get-FileHash`)

| Arquivo | Papel | SHA-256 em Disco |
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
| `test_e6_robustness.nim` | Harness E6 Endurecido (GPU-LLM-010) | `1422B2EA26310AC1A03886C26A6EF4818C61FEF88475B15636A6452EE673112A` |
| `metrics_e6.json` | JSON Definitivo E6 | `E45DB9ED5C6A08EA35F6806F2F2C65E79A2F6492E3046D67EBA497A56E0DF843` |
| `logs/gpu_llm_010_build_attempt1.log` | Log Compilação Tentativa 1 | `DAFF4B688A99EAC2B7D3979B483CD3D96E0EDB7CDBA7D8586BD56B504F51922F` |
| `logs/gpu_llm_010_run_attempt1.log` | Log Execução Tentativa 1 | `6AA7AE443774EAD30469C046EB5E1C4A23561915C6C980DD4A083AEBB3D3766E` |
| `GPU_LLM_009_PHASE_E6.md` | Relatório E6 Sincronizado do JSON | `2B72320EC0A793F88052A9BC74E1C40591E5326B26DA8A102E74EE30B519A969` |
| `generate_e6_report.nim` | Gerador Determinístico de Relatórios | `ED5D22B54644C7193962CD070F7728442189AE25CDFF66EF3F470F80B6831CE0` |
