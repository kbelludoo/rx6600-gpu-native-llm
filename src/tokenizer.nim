import std/[strutils, tables]

type
  GpuTokenizer* = object
    tokenToId*: Table[string, int32]
    idToToken*: Table[int32, string]
    bosToken*: int32
    eosToken*: int32
    unkToken*: int32

proc newGpuTokenizer*(): GpuTokenizer =
  result.tokenToId = initTable[string, int32]()
  result.idToToken = initTable[int32, string]()

  let vocabList = @[
    "<s>",        # 0: BOS
    "<unk>",      # 1: UNK
    "</s>",       # 2: EOS (em outros modelos 63)
    "O",          # 3
    "A",          # 4
    "IA",         # 5
    "SISTEMA",    # 6
    "GPU",        # 7
    "CPU",        # 8
    "RODA",       # 9
    "EXECUTA",    # 10
    "AUTONOMO",   # 11
    "AUTONOMA",   # 12
    "100%",       # 13
    "VRAM",       # 14
    "COMPUTADOR", # 15
    "FUTURO",     # 16
    "COM",        # 17
    "ZERO",       # 18
    "CONSUMO",    # 19
    "DE",         # 20
    "E",          # 21
    "ALTA",       # 22
    "VELOCIDADE", # 23
    "LATENCIA",   # 24
    "MINIMA",     # 25
    "EM",         # 26
    "NIM",        # 27
    "2.2",        # 28
    "SILICIO",    # 29
    "GRAFICO",    # 30
    "PARALELISMO",# 31
    "MASSIVO",    # 32
    "TRANSFORMER",# 33
    "ATENCAO",    # 34
    "FLASH",      # 35
    "MEMORIA",    # 36
    "BANCO",      # 37
    "DADOS",      # 38
    "ARQUIVOS",   # 39
    "POSIX",      # 40
    "DIRETO",     # 41
    "PLACA",      # 42
    "VIDEO",      # 43
    "PROCESSA",   # 44
    "RESPOSTA",   # 45
    "RAPIDA",     # 46
    "PERFEITA",   # 47
    "ONLINE",     # 48
    "STATUS",     # 49
    "CONCLUIDO",  # 50
    "EFICIENTE",  # 51
    "PODEROSO",   # 52
    "TOTAL",      # 53
    "INDEPENDENTE",#54
    "BARRAMENTO", # 55
    "PCIE",       # 56
    "LIVRE",      # 57
    "SOBERANO",   # 58
    "OPERANDO",   # 59
    "MUITO",      # 60
    "BEM",        # 61
    "FINAL",      # 62
    "</s>"        # 63: EOS
  ]

  for i in 0 ..< vocabList.len:
    let id = int32(i)
    let tok = vocabList[i]
    result.tokenToId[tok] = id
    result.idToToken[id] = tok

  result.bosToken = 0
  result.unkToken = 1
  result.eosToken = 63

proc encode*(tok: GpuTokenizer, text: string): seq[int32] =
  result = @[tok.bosToken]
  let words = text.toUpperAscii().splitWhitespace()
  for w in words:
    if tok.tokenToId.hasKey(w):
      result.add(tok.tokenToId[w])
    else:
      # Tenta correspondência parcial ou cai em unkToken
      var matched = false
      for k, v in tok.tokenToId:
        if k.len > 1 and w.contains(k):
          result.add(v)
          matched = true
          break
      if not matched:
        result.add(tok.unkToken)

proc decode*(tok: GpuTokenizer, tokens: seq[int32]): string =
  var words: seq[string] = @[]
  for id in tokens:
    if id == tok.bosToken: continue
    if id == tok.eosToken or id == 2: break # Fim da geração
    if tok.idToToken.hasKey(id):
      words.add(tok.idToToken[id])
    else:
      words.add("<" & $id & ">")
  result = words.join(" ")
