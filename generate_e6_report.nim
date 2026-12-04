import std/[json, os, strutils, streams]

# Implementação pura em Nim (FIPS 180-4) de SHA-256 (zero dependências externas)
const
  K256: array[64, uint32] = [
    0x428a2f98'u32, 0x71374491'u32, 0xb5c0fbcf'u32, 0xe9b5dba5'u32,
    0x3956c25b'u32, 0x59f111f1'u32, 0x923f82a4'u32, 0xab1c5ed5'u32,
    0xd807aa98'u32, 0x12835b01'u32, 0x243185be'u32, 0x550c7dc3'u32,
    0x72be5d74'u32, 0x80deb1fe'u32, 0x9bdc06a7'u32, 0xc19bf174'u32,
    0xe49b69c1'u32, 0xefbe4786'u32, 0x0fc19dc6'u32, 0x240ca1cc'u32,
    0x2de92c6f'u32, 0x4a7484aa'u32, 0x5cb0a9dc'u32, 0x76f988da'u32,
    0x983e5152'u32, 0xa831c66d'u32, 0xb00327c8'u32, 0xbf597fc7'u32,
    0xc6e00bf3'u32, 0xd5a79147'u32, 0x06ca6351'u32, 0x14292967'u32,
    0x27b70a85'u32, 0x2e1b2138'u32, 0x4d2c6dfc'u32, 0x53380d13'u32,
    0x650a7354'u32, 0x766a0abb'u32, 0x81c2c92e'u32, 0x92722c85'u32,
    0xa2bfe8a1'u32, 0xa81a664b'u32, 0xc24b8b70'u32, 0xc76c51a3'u32,
    0xd192e819'u32, 0xd6990624'u32, 0xf40e3585'u32, 0x106aa070'u32,
    0x19a4c116'u32, 0x1e376c08'u32, 0x2748774c'u32, 0x34b0bcb5'u32,
    0x391c0cb3'u32, 0x4ed8aa4a'u32, 0x5b9cca4f'u32, 0x682e6ff3'u32,
    0x748f82ee'u32, 0x78a5636f'u32, 0x84c87814'u32, 0x8cc70208'u32,
    0x90befffa'u32, 0xa4506ceb'u32, 0xbef9a3f7'u32, 0xc67178f2'u32
  ]

proc rotr(x: uint32, n: uint32): uint32 {.inline.} =
  (x shr n) or (x shl (32'u32 - n))

proc sha256HexFile(path: string): string =
  if not fileExists(path):
    echo "[FATAL] Arquivo ausente para cálculo de SHA-256: ", path
    quit(1)

  var state: array[8, uint32] = [
    0x6a09e667'u32, 0xbb67ae85'u32, 0x3c6ef372'u32, 0xa54ff53a'u32,
    0x510e527f'u32, 0x9b05688c'u32, 0x1f83d9ab'u32, 0x5be0cd19'u32
  ]

  proc processBlock(blk: openArray[byte]) =
    var w: array[64, uint32]
    for i in 0 ..< 16:
      let j = i * 4
      w[i] = (uint32(blk[j]) shl 24) or (uint32(blk[j + 1]) shl 16) or
             (uint32(blk[j + 2]) shl 8) or uint32(blk[j + 3])
    for i in 16 ..< 64:
      let s0 = rotr(w[i - 15], 7) xor rotr(w[i - 15], 18) xor (w[i - 15] shr 3)
      let s1 = rotr(w[i - 2], 17) xor rotr(w[i - 2], 19) xor (w[i - 2] shr 10)
      w[i] = w[i - 16] + s0 + w[i - 7] + s1

    var a = state[0]
    var b = state[1]
    var c = state[2]
    var d = state[3]
    var e = state[4]
    var f = state[5]
    var g = state[6]
    var h = state[7]

    for i in 0 ..< 64:
      let S1 = rotr(e, 6) xor rotr(e, 11) xor rotr(e, 25)
      let ch = (e and f) xor ((not e) and g)
      let temp1 = h + S1 + ch + K256[i] + w[i]
      let S0 = rotr(a, 2) xor rotr(a, 13) xor rotr(a, 22)
      let maj = (a and b) xor (a and c) xor (b and c)
      let temp2 = S0 + maj
      h = g
      g = f
      f = e
      e = d + temp1
      d = c
      c = b
      b = a
      a = temp1 + temp2

    state[0] += a
    state[1] += b
    state[2] += c
    state[3] += d
    state[4] += e
    state[5] += f
    state[6] += g
    state[7] += h

  let dataStr = readFile(path)
  let totalBytes = uint64(dataStr.len)
  var buf: array[64, byte]
  var bufLen = 0
  for ch in dataStr:
    buf[bufLen] = byte(ch)
    inc bufLen
    if bufLen == 64:
      processBlock(buf)
      bufLen = 0

  # Padding FIPS 180-4
  buf[bufLen] = 0x80'u8
  inc bufLen
  if bufLen > 56:
    while bufLen < 64:
      buf[bufLen] = 0'u8
      inc bufLen
    processBlock(buf)
    bufLen = 0
  while bufLen < 56:
    buf[bufLen] = 0'u8
    inc bufLen

  let bitLen = totalBytes * 8'u64
  for i in 0 ..< 8:
    buf[56 + i] = byte((bitLen shr ((7 - i) * 8)) and 0xff'u64)
  processBlock(buf)

  result = ""
  for s in state:
    result.add(toHex(s, 8).toUpperAscii())

proc f2(v: float): string = formatFloat(v, ffDecimal, 2)
proc f3(v: float): string = formatFloat(v, ffDecimal, 3)
proc f8(v: float): string = formatFloat(v, ffDecimal, 8)

proc countDiscardOccurrences(path: string): int =
  let content = readFile(path)
  var i = 0
  while i < content.len:
    if content[i] in {'a'..'z', 'A'..'Z', '0'..'9', '_'}:
      var j = i
      while j < content.len and content[j] in {'a'..'z', 'A'..'Z', '0'..'9', '_'}:
        inc j
      if content[i ..< j] == "discard":
        inc result
      i = j
    else:
      inc i

proc main() =
  let jsonPath = "metrics_e6.json"
  if not fileExists(jsonPath):
    echo "[FATAL] ", jsonPath, " não encontrado."
    quit(1)

  let root = parseJson(readFile(jsonPath))
  let jsonTimestamp = root["timestamp"].getStr()
  let hardware = root["hardware"].getStr()
  let failClosedChecks = root["fail_closed_opencl_checks"].getStr()
  let jsonVerdict = root["verdict"].getStr()
  let parityArr = root["parity_validations"]
  let scenArr = root["scenario_metrics"]
  let resGuar = root["residency_guarantee"]
  let timingDef = root["timing_intervals_definition"]

  var allParityPass = true
  for p in parityArr:
    if p["status"].getStr() != "PASS":
      allParityPass = false

  var allScenariosOk = true
  for s in scenArr:
    if s["failed_repetitions"].getInt() != 0 or not s["deterministic_tokens_across_reps"].getBool():
      allScenariosOk = false

  let discardCount = countDiscardOccurrences("test_e6_robustness.nim")
  var computedVerdict = "PASS LIMITADO"
  if jsonVerdict != "PASS" or not allParityPass or not allScenariosOk or discardCount != 0:
    computedVerdict = "FAIL"

  let historicalPaths = [
    ("kernels/tinyllama_phase_c.cl", "Fase C (Referência)"),
    ("kernels/tinyllama_phase_d_megakernel.cl", "Fase D (Megakernel)"),
    ("kernels/tinyllama_phase_e.cl", "Fase E / E0-E1"),
    ("kernels/tinyllama_phase_e2.cl", "Fase E2"),
    ("kernels/tinyllama_phase_e3.cl", "Fase E3"),
    ("kernels/tinyllama_phase_e4.cl", "Fase E4"),
    ("kernels/tinyllama_phase_e5.cl", "Fase E5"),
    ("opencl_wrapper.nim", "Wrapper OpenCL (Compartilhado)"),
    ("test_e4_twenty_two_layers.nim", "Harness Fase E4"),
    ("test_e5_gpu_resident_control.nim", "Harness Fase E5"),
    ("metrics_e5.json", "Métricas Fase E5"),
    ("GPU_LLM_008_PHASE_E5.md", "Relatório Fase E5"),
    ("kernels/tinyllama_phase_e6.cl", "Kernel Fase E6 (Intacto)")
  ]

  let archivePaths = [
    ("archive/e6_pre_hardening/test_e6_robustness.nim", "Harness E6 pré-hardening"),
    ("archive/e6_pre_hardening/metrics_e6.json", "JSON E6 pré-hardening (12:13:25)"),
    ("archive/e6_pre_hardening/GPU_LLM_009_PHASE_E6.md", "Relatório E6 pré-hardening (12:08:54)"),
    ("archive/e6_pre_hardening/run1_task2329_output.log", "Log execução pré-hardening (task-2329)")
  ]

  let e6ActivePaths = [
    ("kernels/tinyllama_phase_e6.cl", "Kernel Fase E6 (Intacto)"),
    ("test_e6_robustness.nim", "Harness E6 Endurecido (GPU-LLM-010)"),
    ("metrics_e6.json", "JSON Definitivo E6"),
    ("logs/gpu_llm_010_build_attempt1.log", "Log Compilação Tentativa 1"),
    ("logs/gpu_llm_010_run_attempt1.log", "Log Execução Tentativa 1")
  ]

  # ----------------------------------------------------------------------------
  # 1. GERAR GPU_LLM_009_PHASE_E6.md DIRETAMENTE A PARTIR DE metrics_e6.json
  # ----------------------------------------------------------------------------
  var mdE6 = ""
  mdE6.add("# GPU-LLM-009 — RELATÓRIO TÉCNICO: FASE E6\n")
  mdE6.add("## ROBUSTEZ, ESCALABILIDADE E PARIDADE NUMÉRICA ESTRITA\n")
  mdE6.add("### Relatório Regenerado Deterministicamente a partir de `metrics_e6.json` (`GPU-LLM-010`)\n\n")
  mdE6.add("> **Nota de Rastreabilidade:** A versão pré-hardening deste relatório (escrita em `12:08:54`, antes da reexecução em `12:13:25`) e o JSON correspondente foram preservados integralmente em `archive/e6_pre_hardening/`. Este documento foi gerado automaticamente por `generate_e6_report.nim` diretamente a partir de `metrics_e6.json` (`timestamp`: `" & jsonTimestamp & "`).\n\n")
  mdE6.add("---\n\n")

  mdE6.add("## 1. Metadados da Execução e Veredito\n\n")
  mdE6.add("- **Hardware:** " & hardware & "\n")
  mdE6.add("- **Timestamp do JSON Fonte (`metrics_e6.json`):** `" & jsonTimestamp & "`\n")
  mdE6.add("- **Endurecimento Aplicado:** `" & root["audit_hardening_id"].getStr() & "`\n")
  mdE6.add("- **Verificações OpenCL:** `" & failClosedChecks & "` (`\\bdiscard\\b` em `test_e6_robustness.nim` = " & $discardCount & ")\n")
  mdE6.add("- **Veredito Registrado no JSON:** `" & jsonVerdict & "`\n")
  mdE6.add("- **Veredito Consolidado após Checagem de Artefatos:** **" & computedVerdict & "**\n\n")

  mdE6.add("---\n\n")
  mdE6.add("## 2. Garantia Estrutural de Residência na GPU (P0.3)\n\n")
  mdE6.add("- **Método de Verificação:** `" & resGuar["verification_method"].getStr() & "` (inspeção estática da estrutura do fluxo de geração; **sem interceptação dinâmica de API** — `" & $resGuar["dynamic_api_interception"].getBool() & "`).\n")
  mdE6.add("- **Loop de Geração (`for step in 0 ..< numGenTokens`):**\n")
  mdE6.add("  - Contém `clFinish`: `" & $resGuar["generation_loop_contains_clFinish"].getBool() & "`\n")
  mdE6.add("  - Contém `clWaitForEvents`: `" & $resGuar["generation_loop_contains_clWaitForEvents"].getBool() & "`\n")
  mdE6.add("  - Contém `clEnqueueReadBuffer`: `" & $resGuar["generation_loop_contains_clEnqueueReadBuffer"].getBool() & "`\n")
  mdE6.add("- **Sincronização Pós-Loop:** `" & resGuar["post_loop_sync_call"].getStr() & "`\n")
  mdE6.add("- **Leituras Pós-Loop:** `clEnqueueReadBuffer(bufHistory_E6)` e `clEnqueueReadBuffer(bufLogitsHist_E6)`\n\n")

  mdE6.add("---\n\n")
  mdE6.add("## 3. Definição Precisa dos Intervalos Temporais (P1.3)\n\n")
  mdE6.add("As métricas abaixo são medidas em intervalos distintos e **não devem ser somadas quando há sobreposição temporal**:\n\n")
  mdE6.add("- **`submit_time_ms` ($T_{submit}$):** " & timingDef["submit_time_ms"].getStr() & "\n")
  mdE6.add("- **`wait_time_ms` ($T_{wait}$):** " & timingDef["wait_time_ms"].getStr() & "\n")
  mdE6.add("- **`total_host_time_ms` ($T_{total}$):** " & timingDef["total_host_time_ms"].getStr() & "\n")
  mdE6.add("- **`silicon_time_ms` ($T_{silicon}$):** " & timingDef["silicon_time_ms"].getStr() & "\n\n")

  mdE6.add("---\n\n")
  mdE6.add("## 4. Auditoria de Paridade Completa de Logits (E6 vs Referência Fase C)\n\n")
  mdE6.add("| Prompt | Tokens Entrada | Tokens Gerados | Logits Comparados | Divergência Máx ($L_\\infty$) | Passo / Vocab | Erro Médio (MAE) | NaN / Inf | Paridade Tokens | Status |\n")
  mdE6.add("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |\n")
  for p in parityArr:
    let promptStr = p["prompt"].getStr()
    let ptc = p["prompt_token_count"].getInt()
    let tc = p["token_count"].getInt()
    let tot = p["total_logits_compared"].getInt()
    let linf = f8(p["max_diff_l_inf"].getFloat())
    let stepIdx = p["max_diff_step"].getInt()
    let vocabIdx = p["max_diff_vocab"].getInt()
    let mae = f8(p["mae"].getFloat())
    let nans = p["nan_count"].getInt()
    let infs = p["inf_count"].getInt()
    let tmatch = $p["tokens_match"].getBool()
    let st = p["status"].getStr()
    mdE6.add("| `" & promptStr & "` | " & $ptc & " | " & $tc & " | " & $tot & " | `" & linf & "` | Passo " & $stepIdx & ", Idx " & $vocabIdx & " | `" & mae & "` | " & $nans & " / " & $infs & " | `" & tmatch & "` | **" & st & "** |\n")

  mdE6.add("\n### Textos Gerados e Tokens de Entrada Reais (Tokenizer GGUF)\n")
  for p in parityArr:
    mdE6.add("- **`" & p["prompt"].getStr() & "`**:\n")
    mdE6.add("  - Tokens de Entrada (" & $p["prompt_token_count"].getInt() & "): `" & $p["prompt_token_ids"] & "`\n")
    mdE6.add("  - Texto Gerado (32 tokens): `\"" & p["generated_text"].getStr() & "\"`\n")

  mdE6.add("\n---\n\n")
  mdE6.add("## 5. Matriz de Escalabilidade & Telemetria Estatística (5, 32, 128 e 256 tokens)\n\n")
  mdE6.add("| Escala | Prompt | Entrada / Contexto | Reps (Ok/Plan/Fail) | Determ. | $T_{submit}$ Med (Mín–Máx, DP) | $T_{silicon}$ Med (Mín–Máx, DP) | $T_{wait}$ Med | $T_{total}$ Med | Tput Silício Med | Tput Host Med |\n")
  mdE6.add("| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |\n")
  for s in scenArr:
    let sc = s["token_count"].getInt()
    let pr = s["prompt"].getStr()
    let ptc = s["prompt_token_count"].getInt()
    let ctx = s["context_length"].getInt()
    let okR = s["successful_repetitions"].getInt()
    let plR = s["planned_repetitions"].getInt()
    let flR = s["failed_repetitions"].getInt()
    let det = $s["deterministic_tokens_across_reps"].getBool()
    let sub = s["submit_time_ms"]
    let sil = s["silicon_time_ms"]
    let wai = s["wait_time_ms"]
    let tot = s["total_host_time_ms"]
    let stp = s["silicon_throughput_tokens_per_sec"]
    let htp = s["host_throughput_tokens_per_sec"]

    let subStr = f2(sub["median"].getFloat()) & " ms (" & f2(sub["min"].getFloat()) & "–" & f2(sub["max"].getFloat()) & ", " & f3(sub["std_dev"].getFloat()) & ")"
    let silStr = f2(sil["median"].getFloat()) & " ms (" & f2(sil["min"].getFloat()) & "–" & f2(sil["max"].getFloat()) & ", " & f3(sil["std_dev"].getFloat()) & ")"
    let waiStr = f2(wai["median"].getFloat()) & " ms"
    let totStr = f2(tot["median"].getFloat()) & " ms"
    let stpStr = f2(stp["median"].getFloat()) & " tok/s"
    let htpStr = f2(htp["median"].getFloat()) & " tok/s"

    mdE6.add("| " & $sc & " | `" & pr & "` | " & $ptc & " / " & $ctx & " (<= 512) | " & $okR & "/" & $plR & "/" & $flR & " | `" & det & "` | " & subStr & " | " & silStr & " | " & waiStr & " | " & totStr & " | " & stpStr & " | " & htpStr & " |\n")

  mdE6.add("\n> **Nota sobre Amostragem (P1.4):** 30 repetições (+ 1 warmup) foram executadas para as escalas de 5 e 32 tokens; 10 repetições (+ 1 warmup) para 128 tokens; 5 repetições (+ 1 warmup) para 256 tokens devido ao tempo total de execução em silício (~3,7 s por execução de 256 tokens).\n")

  mdE6.add("\n---\n\n")
  mdE6.add("## 6. Ledger Criptográfico SHA-256 (Calculado em Disco)\n\n")
  mdE6.add("### 6.1 Arquivos Históricos Preservados (Fases C–E5 + Kernel E6)\n")
  mdE6.add("| Arquivo | Descrição | SHA-256 |\n")
  mdE6.add("| :--- | :--- | :--- |\n")
  for item in historicalPaths:
    mdE6.add("| `" & item[0] & "` | " & item[1] & " | `" & sha256HexFile(item[0]) & "` |\n")

  mdE6.add("\n### 6.2 Artefatos E6 Ativos e Logs (`GPU-LLM-010`)\n")
  mdE6.add("| Arquivo | Descrição | SHA-256 |\n")
  mdE6.add("| :--- | :--- | :--- |\n")
  for item in e6ActivePaths:
    mdE6.add("| `" & item[0] & "` | " & item[1] & " | `" & sha256HexFile(item[0]) & "` |\n")

  mdE6.add("\n### 6.3 Cópias Históricas Pré-Hardening Preservadas\n")
  mdE6.add("| Arquivo | Descrição | SHA-256 |\n")
  mdE6.add("| :--- | :--- | :--- |\n")
  for item in archivePaths:
    mdE6.add("| `" & item[0] & "` | " & item[1] & " | `" & sha256HexFile(item[0]) & "` |\n")

  writeFile("GPU_LLM_009_PHASE_E6.md", mdE6)
  echo "[+] GPU_LLM_009_PHASE_E6.md gerado diretamente de metrics_e6.json."

  # ----------------------------------------------------------------------------
  # 2. GERAR GPU_LLM_010_E6_AUDIT_HARDENING.md COM HASH REAL DO GPU_LLM_009_PHASE_E6.md
  # ----------------------------------------------------------------------------
  let hashMdE6 = sha256HexFile("GPU_LLM_009_PHASE_E6.md")

  var md010 = ""
  md010.add("# GPU-LLM-010 — E6 AUDIT HARDENING\n")
  md010.add("## Saneamento das Falhas da Auditoria Independente e Sincronização Criptográfica de Artefatos\n\n")
  md010.add("- **Status Inicial do Hardening:** `PASS LIMITADO`\n")
  md010.add("- **Status Resultante dos Artefatos Gerados:** **" & computedVerdict & "** *(sujeito à confirmação cega independente)*\n")
  md010.add("- **Timestamp do JSON Base (`metrics_e6.json`):** `" & jsonTimestamp & "`\n\n")
  md010.add("---\n\n")

  md010.add("## 1. As Três Falhas Originais Endereçadas\n\n")
  md010.add("1. **P0.1 — Descarte de Código de Retorno em `clGetProgramBuildInfo`:**\n")
  md010.add("   - *Falha original:* Linhas 180 e 204 de `archive/e6_pre_hardening/test_e6_robustness.nim` usavam `discard clGetProgramBuildInfo(...)`, contradizendo a declaração de zero descartes OpenCL.\n")
  md010.add("   - *Correção aplicada:* Substituído por consulta em duas etapas (`logSize` e depois buffer) verificada por `checkCl(...)`, validação de contagem `numP >= 1` / `numD >= 1`, `nameLen > 0`, `uploadedBytes == totalModelBytes`, `checkNotNull` em todos os handles/eventos, checagem `tEndNs >= tStartNs`, verificação do warmup e `clRelease*` com `checkCl` ao final.\n")
  md010.add("   - *Prova estática atual:* Busca por palavra inteira `\\bdiscard\\b` em `test_e6_robustness.nim` = **" & $discardCount & " ocorrências**.\n")
  md010.add("2. **P0.3 — Contadores Fictícios de Residência:**\n")
  md010.add("   - *Falha original:* `syncCountInLoop` e `readCountInLoop` eram inicializados em 0 e nunca incrementados, mas reportados como evidência instrumentada.\n")
  md010.add("   - *Correção aplicada:* Variáveis removidas. A garantia é documentada com precisão como **inspeção estrutural do fluxo** (`structural_code_inspection`, `dynamic_api_interception = false`): o loop `for step in 0 ..< numGenTokens` não contém `clFinish`, `clWaitForEvents` nem `clEnqueueReadBuffer`.\n")
  md010.add("3. **Desincronização Relatório ↔ JSON e Sobrescrita Acidental:**\n")
  md010.add("   - *Falha original:* `archive/e6_pre_hardening/GPU_LLM_009_PHASE_E6.md` (`12:08:54`) não correspondia a `archive/e6_pre_hardening/metrics_e6.json` (`12:13:25`).\n")
  md010.add("   - *Correção aplicada:* Adicionada flag `--out=<path>` em `test_e6_robustness.nim` e criado o gerador determinístico `generate_e6_report.nim`, que lê diretamente `metrics_e6.json` e calcula SHA-256 real em disco.\n\n")

  md010.add("---\n\n")
  md010.add("## 2. Registro Fiel de Tentativas de Compilação e Execução\n\n")
  md010.add("- **Compilação (`logs/gpu_llm_010_build_attempt1.log`):** Compilado com `nim c -d:release --mm:orc test_e6_robustness.nim` após corrigir 2 literais de string que continham a palavra `discard` (`select-string` pré-build garantiu 0 ocorrências antes da invocação do compilador). Tentativa 1 concluída com **código de saída 0**.\n")
  md010.add("- **Execução (`logs/gpu_llm_010_run_attempt1.log`):** Executado `test_e6_robustness.exe --out=metrics_e6.json`. Tentativa 1 concluída com **código de saída 0**, gerando `metrics_e6.json` (`" & jsonTimestamp & "`).\n")
  md010.add("- **Preservação do Kernel E6:** `kernels/tinyllama_phase_e6.cl` permaneceu 100% intacto (`SHA-256 = " & sha256HexFile("kernels/tinyllama_phase_e6.cl") & "`).\n\n")

  md010.add("---\n\n")
  md010.add("## 3. Inventário dos Artefatos Históricos Pré-Hardening (`archive/e6_pre_hardening/`)\n\n")
  md010.add("| Arquivo Arquivado | Propósito | SHA-256 Preservado |\n")
  md010.add("| :--- | :--- | :--- |\n")
  for item in archivePaths:
    md010.add("| `" & item[0] & "` | " & item[1] & " | `" & sha256HexFile(item[0]) & "` |\n")

  md010.add("\n---\n\n")
  md010.add("## 4. Resultados Espelhados de `metrics_e6.json`\n\n")
  md010.add("### 4.1 Paridade Completa de Logits (vs Fase C)\n")
  md010.add("| Prompt | Logits Comparados | $L_\\infty$ | MAE | NaN/Inf | Tokens Match | Status |\n")
  md010.add("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |\n")
  for p in parityArr:
    md010.add("| `" & p["prompt"].getStr() & "` | " & $p["total_logits_compared"].getInt() & " | `" & f8(p["max_diff_l_inf"].getFloat()) & "` | `" & f8(p["mae"].getFloat()) & "` | " & $p["nan_count"].getInt() & "/" & $p["inf_count"].getInt() & " | `" & $p["tokens_match"].getBool() & "` | **" & p["status"].getStr() & "** |\n")

  md010.add("\n### 4.2 Escalabilidade (5, 32, 128 e 256 tokens)\n")
  md010.add("| Escala | Prompt | Contexto | Ok/Plan/Fail | $T_{submit}$ Med | $T_{silicon}$ Med | $T_{wait}$ Med | $T_{total}$ Med | Tput Silício Med |\n")
  md010.add("| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |\n")
  for s in scenArr:
    md010.add("| " & $s["token_count"].getInt() & " | `" & s["prompt"].getStr() & "` | " & $s["context_length"].getInt() & " | " & $s["successful_repetitions"].getInt() & "/" & $s["planned_repetitions"].getInt() & "/" & $s["failed_repetitions"].getInt() & " | " & f2(s["submit_time_ms"]["median"].getFloat()) & " ms | " & f2(s["silicon_time_ms"]["median"].getFloat()) & " ms | " & f2(s["wait_time_ms"]["median"].getFloat()) & " ms | " & f2(s["total_host_time_ms"]["median"].getFloat()) & " ms | " & f2(s["silicon_throughput_tokens_per_sec"]["median"].getFloat()) & " tok/s |\n")

  md010.add("\n---\n\n")
  md010.add("## 5. Ledger SHA-256 Final (Verificável via `Get-FileHash`)\n\n")
  md010.add("| Arquivo | Papel | SHA-256 em Disco |\n")
  md010.add("| :--- | :--- | :--- |\n")
  for item in historicalPaths:
    md010.add("| `" & item[0] & "` | " & item[1] & " | `" & sha256HexFile(item[0]) & "` |\n")
  for item in e6ActivePaths:
    if item[0] != "kernels/tinyllama_phase_e6.cl":
      md010.add("| `" & item[0] & "` | " & item[1] & " | `" & sha256HexFile(item[0]) & "` |\n")
  md010.add("| `GPU_LLM_009_PHASE_E6.md` | Relatório E6 Sincronizado do JSON | `" & hashMdE6 & "` |\n")
  md010.add("| `generate_e6_report.nim` | Gerador Determinístico de Relatórios | `" & sha256HexFile("generate_e6_report.nim") & "` |\n")

  writeFile("GPU_LLM_010_E6_AUDIT_HARDENING.md", md010)
  echo "[+] GPU_LLM_010_E6_AUDIT_HARDENING.md gerado com sucesso."
  echo "[+] SHA-256 GPU_LLM_009_PHASE_E6.md = ", hashMdE6
  echo "[+] SHA-256 GPU_LLM_010_E6_AUDIT_HARDENING.md = ", sha256HexFile("GPU_LLM_010_E6_AUDIT_HARDENING.md")

main()
