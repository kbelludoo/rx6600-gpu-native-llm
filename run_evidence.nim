import std/[os, times, json, osproc, strutils, algorithm, math]

proc getRoundsDir(): string =
  result = "rounds"
  if not dirExists(result):
    createDir(result)

proc getCurrentRoundDirs(): (string, string, string) =
  let rDir = getRoundsDir()
  var existing: seq[string] = @[]
  for kind, path in walkDir(rDir):
    if kind == pcDir and extractFilename(path).startsWith("round-"):
      existing.add(extractFilename(path))
  
  var curName = "round-01"
  if existing.len > 0:
    existing.sort(proc (x, y: string): int =
      let nx = try: parseInt(x.replace("round-", "")) except: 0
      let ny = try: parseInt(y.replace("round-", "")) except: 0
      cmp(nx, ny)
    )
    curName = existing[^1]

  let curDir = rDir / curName
  let evDir = curDir / "evidence"
  let outDir = evDir / "outputs"
  createDir(outDir)
  return (curDir, evDir, outDir)

proc main() =
  let (curDir, evDir, outDir) = getCurrentRoundDirs()
  echo "[*] Protocolo do Corretor Cego: Coletando evidencias para ", extractFilename(curDir)

  let startTime = cpuTime()
  let logFile = evDir / "run.log"
  let metricsFile = evDir / "metrics.json"

  var logContent = ""
  var totalExitCode = 0

  echo "[1/5] Executando test_half_gpu.exe (Fase A - Precisao FP16)..."
  let (halfOut, halfCode) = execCmdEx(".\\test_half_gpu.exe")
  logContent &= "=== TEST FASE A (PRECISAO HALF 65536 VALORES) ===\n" & halfOut & "\n\n"
  if halfCode != 0: totalExitCode = halfCode

  echo "[2/5] Executando test_kv_cache_bounds.exe (Fase A - Limites VRAM)..."
  let (kvOut, kvCode) = execCmdEx(".\\test_kv_cache_bounds.exe")
  logContent &= "=== TEST FASE A (PROVA FISICA DE LIMITES KV-CACHE NA VRAM) ===\n" & kvOut & "\n\n"
  if kvCode != 0: totalExitCode = kvCode

  echo "[3/5] Executando src\\tinyllama_experimental_runner.exe (Fase B - Inferencia Real)..."
  let (expOut, expCode) = execCmdEx(".\\src\\tinyllama_experimental_runner.exe \"The capital of France is\" 6")
  logContent &= "=== TEST FASE B (INFERENCIA REAL TINYLLAMA CORRIGIDO) ===\n" & expOut & "\n\n"
  if expCode != 0: totalExitCode = expCode

  echo "[4/7] Executando microbench_c4.exe (Fase C - ArgMax LDS)..."
  let (c4Out, c4Code) = execCmdEx(".\\microbench_c4.exe")
  logContent &= "=== TEST FASE C (ARGMAX LDS 55X SPEEDUP) ===\n" & c4Out & "\n\n"
  if c4Code != 0: totalExitCode = c4Code

  echo "[5/7] Executando microbench_c1_c2.exe (Fase C - QKV & FFN Fused)..."
  let (c1c2Out, c1c2Code) = execCmdEx(".\\microbench_c1_c2.exe")
  logContent &= "=== TEST FASE C (FUSAO QKV & FFN SWIGLU) ===\n" & c1c2Out & "\n\n"
  if c1c2Code != 0: totalExitCode = c1c2Code

  echo "[6/7] Executando src\\tinyllama_phase_c_runner.exe (Fase C - Inferencia Integrada)..."
  let (cRunnerOut, cRunnerCode) = execCmdEx(".\\src\\tinyllama_phase_c_runner.exe")
  logContent &= "=== TEST FASE C (BENCHMARK INTEGRADO 30 RUNS) ===\n" & cRunnerOut & "\n\n"
  if cRunnerCode != 0: totalExitCode = cRunnerCode

  echo "[7/9] Executando test_gpu_os_sovereign_autonomy.exe..."
  let (pAutonomyOut, pAutonomyCode) = execCmdEx(".\\test_gpu_os_sovereign_autonomy.exe")
  logContent &= "=== TEST P2/P3/P4/P5 (AUTONOMIA SOBERANA GPU-OS & 0% CPU) ===\n" & pAutonomyOut & "\n\n"
  if pAutonomyCode != 0: totalExitCode = pAutonomyCode

  echo "[8/9] Executando test_phase_d_step.exe (Fase D - D1 & D2)..."
  let (dStepOut, dStepCode) = execCmdEx(".\\test_phase_d_step.exe")
  logContent &= "=== TEST FASE D (D1 & D2 - LACO AUTOREGRESSIVO PERSISTENTE NA GPU) ===\n" & dStepOut & "\n\n"
  if dStepCode != 0: totalExitCode = dStepCode

  echo "[9/10] Executando src\\tinyllama_phase_d_runner.exe (Fase D - D3, D4 & D5 Megakernel 32 Tokens)..."
  let (dRunnerOut, dRunnerCode) = execCmdEx(".\\src\\tinyllama_phase_d_runner.exe")
  logContent &= "=== TEST FASE D (D3, D4 & D5 - MEGAKERNEL AUTOREGRESSIVO 32 TOKENS 1 DISPATCH) ===\n" & dRunnerOut & "\n\n"
  if dRunnerCode != 0: totalExitCode = dRunnerCode

  echo "[10/10] Executando verify_multi_token_c_vs_d.exe (Auditoria Rigorosa C-D 32 Tokens & Logits)..."
  let (vOut, vCode) = execCmdEx(".\\verify_multi_token_c_vs_d.exe")
  logContent &= "=== TEST FASE D (AUDITORIA RIGOROSA C-D 32 TOKENS & LOGITS COM TOLERANCIA) ===\n" & vOut & "\n\n"
  if vCode != 0: totalExitCode = vCode

  writeFile(logFile, logContent)

  let duration = cpuTime() - startTime
  let metrics = %*{
    "timestamp": $now(),
    "round": extractFilename(curDir),
    "execution_time_seconds": duration,
    "exit_code": totalExitCode,
    "has_outputs": dirExists(outDir),
    "tests_executed": 10,
    "phase_a_half_status": if halfCode == 0: "PASS" else: "FAIL",
    "phase_a_kv_status": if kvCode == 0: "PASS" else: "FAIL",
    "phase_b_inference_status": if expCode == 0: "PASS" else: "FAIL",
    "phase_c_argmax_status": if c4Code == 0: "PASS" else: "FAIL",
    "phase_c_fused_status": if c1c2Code == 0: "PASS" else: "FAIL",
    "phase_c_integrated_status": if cRunnerCode == 0: "PASS" else: "FAIL",
    "p_autonomy_status": if pAutonomyCode == 0: "PASS" else: "FAIL",
    "phase_d_step_status": if dStepCode == 0: "PASS" else: "FAIL",
    "phase_d_megakernel_status": if dRunnerCode == 0: "PASS" else: "FAIL",
    "phase_d_parity_status": if vCode == 0: "PASS" else: "FAIL"
  }
  writeFile(metricsFile, metrics.pretty())

  writeFile(metricsFile, pretty(metrics, 2))
  echo "[OK] Evidencias geradas em: ", evDir
  echo "     Metricas: ", metricsFile
  echo "     Logs:     ", logFile

when isMainModule:
  main()
