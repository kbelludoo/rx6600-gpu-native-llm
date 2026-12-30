## Mini IA especialista do motor RX 6600 (ajusta execucao, nao gera).
##
## Ela entende somente deste programa: le medidas internas da
## inferencia (tokens do prompt, VRAM livre, tok/s medido, bits
## por peso do modelo, tamanho do modelo) e ajusta parametros de
## execucao dentro dos tetos que o proprio programa ja usa:
## workgroups (28..84, como os 56/84 do gpu_master), chunk de
## prefill e maximo de tokens (teto 512 do estado persistente).
## Nao conversa, nao sabe do mundo e NAO toca no megakernel nem
## nos pesos do modelo: e sugestao de configuracao para quem chama.
##
## Pesos ternarios -1/0/+1 (1,58 bit, o mesmo espirito do I2_S que
## este repo mede), empacotados 5 por byte; leitura por
## soma/subtracao. Aprende com o tok/s medido apos o ajuste.

import std/[math, os, strutils, times]

type
  MedidasInferencia* = object
    tokensPrompt*: int
    vramLivreGB*: float
    tokensPorSegundo*: float  ## medido na rodada anterior (0 = sem)
    bitsPorPeso*: float       ## ex.: 2.0 = I2_S, 8.5 = Q8_0
    tamanhoModeloB*: float    ## bilhoes de parametros

  RegimeExecucao* = enum
    reConservador, rePadrao, reAgressivo

  AjusteExecucao* = object
    regime*: RegimeExecucao
    workgroups*: int          ## 28, 56 ou 84 (tetos do programa)
    chunkPrefill*: int        ## 32..512 tokens por chunk
    maxTokens*: int           ## 16..512 (teto do estado)
    confianca*: float         ## 0..1

const
  NumEntradas = 5
  NumSaidas = 3

type MiniIaRx6600* = object
  pesos*: array[NumSaidas, array[NumEntradas, int]]
  vies*: array[NumSaidas, float]
  caminhoLog*: string  ## "" = sem log; ver miniIaComLog

proc empacotarTernario*(pesos: openArray[int]): seq[byte] =
  var i = 0
  while i < pesos.len:
    var valor = 0
    var potencia = 1
    for j in 0 ..< 5:
      if i + j < pesos.len:
        valor += (clamp(pesos[i + j], -1, 1) + 1) * potencia
      potencia *= 3
    result.add(byte(valor))
    i += 5

proc desempacotarTernario*(bytes: openArray[byte],
                           quantidade: int): seq[int] =
  for b in bytes:
    var valor = int(b)
    for _ in 0 ..< 5:
      if result.len >= quantidade: return
      result.add(valor mod 3 - 1)
      valor = valor div 3

proc miniIaPadrao*(): MiniIaRx6600 =
  ## Especialista: VRAM apertada ou modelo pesado pede conservador;
  ## VRAM folgada com peso ternario leve pede agressivo; o resto
  ## fica no padrao que o gpu_master ja usa (56/84 workgroups).
  result.pesos = [
    [0, -1, 0, 1, 1],    # conservador
    [0, 0, 0, 0, 0],     # padrao
    [1, 1, 1, -1, -1],   # agressivo
  ]
  result.vies = [-0.5, 0.5, -0.7]
  result.caminhoLog = "mini_ia.log"

proc entradas(m: MedidasInferencia): array[NumEntradas, float] =
  result[0] = clamp(ln(max(1, m.tokensPrompt).float) / ln(8192.0),
                    0.0, 1.0)
  result[1] = clamp(m.vramLivreGB / 8.0, 0.0, 1.0)
  result[2] = clamp(m.tokensPorSegundo / 100.0, 0.0, 1.0)
  result[3] = clamp(m.bitsPorPeso / 16.0, 0.0, 1.0)
  result[4] = clamp(ln(max(0.1, m.tamanhoModeloB)) / ln(70.0),
                    0.0, 1.0)

proc pontuar(ia: MiniIaRx6600,
             x: array[NumEntradas, float]): array[NumSaidas, float] =
  for s in 0 ..< NumSaidas:
    var soma = ia.vies[s]
    for i in 0 ..< NumEntradas:
      case ia.pesos[s][i]
      of 1: soma += x[i]
      of -1: soma -= x[i]
      else: discard
    result[s] = soma

proc ajustar*(ia: MiniIaRx6600, m: MedidasInferencia): AjusteExecucao =
  let escores = pontuar(ia, entradas(m))
  var melhor = 0
  for s in 1 ..< NumSaidas:
    if escores[s] > escores[melhor]: melhor = s
  result.regime = RegimeExecucao(melhor)
  case result.regime
  of reConservador:
    result.workgroups = 28
    result.chunkPrefill = 32
    result.maxTokens = 64
  of rePadrao:
    result.workgroups = 56
    result.chunkPrefill = 128
    result.maxTokens = 256
  of reAgressivo:
    result.workgroups = 84
    result.chunkPrefill = 512
    result.maxTokens = 512
  # Teto duro do programa: nunca acima do que o gpu_master usa.
  result.workgroups = clamp(result.workgroups, 28, 84)
  result.chunkPrefill = clamp(result.chunkPrefill, 32, 512)
  result.maxTokens = clamp(result.maxTokens, 16, 512)
  var somaExp = 0.0
  for s in 0 ..< NumSaidas: somaExp += exp(escores[s] - escores[melhor])
  result.confianca = 1.0 / somaExp

proc ajustar*(m: MedidasInferencia): AjusteExecucao =
  ajustar(miniIaPadrao(), m)

# ------------------------------------------------------------------
# Log persistente: a mini IA nao perde o que coletou ao reiniciar,
# e IA/programador le depois o que ela aprendeu, linha a linha:
#   ts=<epoch> entradas=<csv> ajuste=<saida> resultado=bom|ruim
#   pesos=<hex ternario empacotado, 5 pesos por byte>
# Sem segredo nem dado pessoal: so medidas internas normalizadas.
# ------------------------------------------------------------------

proc pesosHex(ia: MiniIaRx6600): string =
  var planos: seq[int]
  for s in 0 ..< NumSaidas:
    for i in 0 ..< NumEntradas: planos.add(ia.pesos[s][i])
  for b in empacotarTernario(planos): result.add(toHex(int(b), 2))

proc registrarLog(ia: MiniIaRx6600, x: array[NumEntradas, float],
                  ajuste: string, funcionou: bool) =
  if ia.caminhoLog.len == 0: return
  var csv: seq[string]
  for v in x: csv.add(v.formatFloat(ffDecimal, 3))
  let linha = "ts=" & $int(epochTime()) &
    " entradas=" & csv.join(",") &
    " ajuste=" & ajuste &
    " resultado=" & (if funcionou: "bom" else: "ruim") &
    " pesos=" & pesosHex(ia) & "\n"
  try:
    let dir = parentDir(ia.caminhoLog)
    if dir.len > 0: createDir(dir)
    var f: File
    if open(f, ia.caminhoLog, fmAppend):
      f.write(linha)
      f.close()
  except IOError, OSError:
    discard  # log nunca derruba o programa

proc carregarLog*(ia: var MiniIaRx6600, caminho: string): bool =
  ## Retoma os pesos da ultima linha valida do log. Ausente ou
  ## corrompido = mantem os pesos atuais, sem crash.
  if caminho.len == 0 or not fileExists(caminho): return false
  let esperado = (NumSaidas * NumEntradas + 4) div 5
  var ultima = ""
  try:
    for linha in lines(caminho):
      let pos = linha.find("pesos=")
      if pos < 0: continue
      let hex = linha[pos + 6 .. ^1].strip()
      if hex.len != esperado * 2: continue
      var valido = true
      for c in hex:
        if c notin HexDigits: valido = false
      if valido: ultima = hex
  except IOError, OSError:
    return false
  if ultima.len == 0: return false
  var bytes: seq[byte]
  for i in countup(0, ultima.len - 2, 2):
    let b = parseHexInt(ultima[i .. i + 1])
    if b > 242: return false  # byte ternario valido e 0..242
    bytes.add(byte(b))
  let planos = desempacotarTernario(bytes, NumSaidas * NumEntradas)
  var n = 0
  for s in 0 ..< NumSaidas:
    for i in 0 ..< NumEntradas:
      ia.pesos[s][i] = planos[n]
      inc n
  ia.caminhoLog = caminho
  true

proc miniIaComLog*(caminho = "mini_ia.log"): MiniIaRx6600 =
  ## Padrao + log: retoma o aprendizado gravado e segue gravando
  ## cada `aprender` no mesmo arquivo.
  result = miniIaPadrao()
  discard carregarLog(result, caminho)
  result.caminhoLog = caminho

proc zerarLog*(caminho = "mini_ia.log") =
  ## Apaga o log: proxima abertura volta aos pesos iniciais.
  try:
    if fileExists(caminho): removeFile(caminho)
  except OSError:
    discard

proc aprender*(ia: var MiniIaRx6600, m: MedidasInferencia,
               regime: RegimeExecucao, tokSMelhorou: bool) =
  ## tok/s medido apos o ajuste reforca ou enfraquece o regime.
  let x = entradas(m)
  let s = ord(regime)
  for i in 0 ..< NumEntradas:
    let sinal = if x[i] >= 0.5: 1 else: -1
    let passo = if tokSMelhorou: sinal else: -sinal
    ia.pesos[s][i] = clamp(ia.pesos[s][i] + passo, -1, 1)
  registrarLog(ia, x, $regime, tokSMelhorou)
