## Teste da mini IA do motor RX 6600: empacotamento, tetos de
## execucao e aprendizado. Nao usa GPU: so o modulo de ajuste.
import std/[unittest, os, strutils]
import ../src/mini_ia

suite "mini IA rx6600":
  test "empacotamento 5 pesos por byte, ida e volta exata":
    var pesos: seq[int]
    for i in 0 ..< 406: pesos.add((i mod 3) - 1)
    let bytes = empacotarTernario(pesos)
    check bytes.len == 82
    check desempacotarTernario(bytes, 406) == pesos

  test "uso comum: regime padrao, tetos do gpu_master":
    let ajuste = ajustar(MedidasInferencia(tokensPrompt: 64,
      vramLivreGB: 4.0, tokensPorSegundo: 40.0, bitsPorPeso: 8.5,
      tamanhoModeloB: 1.1))
    check ajuste.regime == rePadrao
    check ajuste.workgroups == 56
    check ajuste.maxTokens <= 512

  test "VRAM apertada e modelo pesado: conservador":
    let ajuste = ajustar(MedidasInferencia(tokensPrompt: 2048,
      vramLivreGB: 0.5, tokensPorSegundo: 10.0, bitsPorPeso: 16.0,
      tamanhoModeloB: 7.0))
    check ajuste.regime == reConservador
    check ajuste.workgroups == 28

  test "limites nunca estouram, mesmo com medida extrema":
    let ajuste = ajustar(MedidasInferencia(tokensPrompt: 1000000,
      vramLivreGB: 64.0, tokensPorSegundo: 10000.0,
      bitsPorPeso: 0.5, tamanhoModeloB: 0.1))
    check ajuste.workgroups >= 28 and ajuste.workgroups <= 84
    check ajuste.chunkPrefill >= 32 and ajuste.chunkPrefill <= 512
    check ajuste.maxTokens >= 16 and ajuste.maxTokens <= 512
    check ajuste.confianca > 0.0 and ajuste.confianca <= 1.0

  test "aprender mantem peso ternario":
    var ia = miniIaPadrao()
    let medidas = MedidasInferencia(tokensPrompt: 4096,
      vramLivreGB: 7.5, tokensPorSegundo: 95.0, bitsPorPeso: 2.0,
      tamanhoModeloB: 2.0)
    for _ in 1 .. 3:
      ia.aprender(medidas, reAgressivo, true)
    for s in 0 ..< 3:
      for i in 0 ..< 5:
        check ia.pesos[s][i] in [-1, 0, 1]
    check ajustar(ia, medidas).regime == reAgressivo
  test "log persistente: aprender grava, nova instancia retoma":
    let caminho = getTempDir() / "mini-ia-log-rx6600-gpu-native-llm.log"
    if fileExists(caminho): removeFile(caminho)
    var ia = miniIaComLog(caminho)  # ausente: iniciais, sem crash
    check ia.pesos == miniIaPadrao().pesos
    let medidas = MedidasInferencia(tokensPrompt: 4096, vramLivreGB: 7.5, tokensPorSegundo: 95.0, bitsPorPeso: 2.0, tamanhoModeloB: 2.0)
    for _ in 1 .. 3:
      ia.aprender(medidas, reAgressivo, true)
    check fileExists(caminho)
    let conteudo = readFile(caminho)
    check "ts=" in conteudo
    check "entradas=" in conteudo
    check "ajuste=" in conteudo
    check "resultado=bom" in conteudo
    check "pesos=" in conteudo
    var retomada = miniIaComLog(caminho)
    check retomada.pesos == ia.pesos
    check $ajustar(retomada, medidas) == $ajustar(ia, medidas)
    writeFile(caminho, "lixo sem pesos validos\\n")
    var corrompida = miniIaComLog(caminho)
    check corrompida.pesos == miniIaPadrao().pesos
    zerarLog(caminho)
    check not fileExists(caminho)
