# Ferramentas dos sites GitHub Pages dos repos Nim do kbelludoo.
# Nim puro compilado para JavaScript: nim js -d:release -o:app.js app.nim
# Tudo roda offline no navegador do visitante. Nenhum dado sai da pagina.
import dom, json, strutils, math

var cfg: JsonNode

proc esc(s: string): string =
  s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
   .replace("\"", "&quot;")

proc fmt(x: float, casas = 2): string =
  if x != x or x == Inf or x == NegInf: return "—"
  var s = formatFloat(x, ffDecimal, casas)
  if '.' in s:
    s = s.strip(leading = false, trailing = true, chars = {'0'})
    s = s.strip(leading = false, trailing = true, chars = {'.'})
  let neg = s.startsWith("-")
  if neg: s = s[1..^1]
  let partes = s.split('.')
  var inteiro = partes[0]
  var agrupado = ""
  while inteiro.len > 3:
    agrupado = "." & inteiro[^3..^1] & agrupado
    inteiro = inteiro[0..^4]
  agrupado = inteiro & agrupado
  result = (if neg: "-" else: "") & agrupado
  if partes.len > 1: result &= "," & partes[1]

proc fmtTempo(horas: float): string =
  if horas < 1.0: return fmt(horas * 60, 0) & " min"
  if horas < 48.0: return fmt(horas, 1) & " h"
  fmt(horas / 24, 1) & " dias (" & fmt(horas, 0) & " h)"

proc el(id: string): Element = document.getElementById(id.cstring)
proc valor(id: string): float =
  let e = el("campo-" & id)
  if e.isNil: return 0
  let v = $cast[InputElement](e).value
  try: parseFloat(v.replace(",", "."))
  except CatchableError: 0
proc texto(id: string): string =
  let e = el("campo-" & id)
  if e.isNil: return ""
  $cast[InputElement](e).value
proc area(): string =
  let e = el("entrada")
  if e.isNil: return ""
  $cast[TextAreaElement](e).value
proc mostrar(html: string) =
  el("resultado").innerHTML = html.cstring
proc linha(rotulo, valor: string): string =
  "<div class=\"linha\"><span>" & esc(rotulo) & "</span><strong>" &
    esc(valor) & "</strong></div>"

# ---------- playground JSON (fastjson) ----------
proc tipoNim(n: JsonNode): string =
  case n.kind
  of JBool: "bool"
  of JInt: "int64"
  of JFloat: "float64"
  of JString: "string"
  of JNull: "Option[string]"
  of JArray:
    if n.len == 0: "seq[string]"
    else: "seq[" & tipoNim(n[0]) & "]"
  of JObject: "ObjetoInterno"

proc gerarTipo(n: JsonNode, nome: string, nivel: int): string =
  var obj = n
  if obj.kind == JArray and obj.len > 0: obj = obj[0]
  if obj.kind != JObject:
    return "type " & nome & " = " & tipoNim(obj)
  result = "type " & nome & " = object"
  for chave, v in obj:
    var campo = ""
    for c in chave:
      if c.isAlphaNumeric or c == '_': campo.add c
    if campo.len == 0 or campo[0].isDigit: campo = "campo" & campo
    result &= "\n  " & campo & ": " & tipoNim(v)
    if v.kind == JObject:
      result &= "\n\n" & gerarTipo(v, "ObjetoInterno", nivel + 1)

proc calcJson() =
  let entrada = area().strip()
  if entrada.len == 0:
    mostrar("<p>Cole um JSON para validar.</p>"); return
  try:
    let n = parseJson(entrada)
    let bonito = n.pretty()
    let compacto = $n
    var chaves = 0
    var obj = n
    if obj.kind == JArray and obj.len > 0: obj = obj[0]
    if obj.kind == JObject:
      for _ in obj.keys: inc chaves
    var html = "<p class=\"ok\">JSON válido.</p>"
    html &= linha("Tamanho colado", fmt(entrada.len.float, 0) & " bytes")
    html &= linha("Compacto", fmt(compacto.len.float, 0) & " bytes")
    html &= linha("Formatado", fmt(bonito.len.float, 0) & " bytes")
    if chaves > 0: html &= linha("Chaves do objeto", $chaves)
    html &= "<h3>Formatado</h3><pre>" & esc(bonito) & "</pre>"
    html &= "<h3>Tipo Nim sugerido (fastjson)</h3><pre>" &
      esc(gerarTipo(n, "Registro", 0) &
        "\n\nderiveFastJson(Registro)\nlet rec = fastFromJson(linha, Registro)") &
      "</pre>"
    mostrar(html)
  except CatchableError as e:
    mostrar("<p class=\"erro\">JSON inválido: " & esc(e.msg) & "</p>")

# ---------- calculadoras ----------
proc calcIdle() =
  let prod = valor("producao"); let custo = valor("custo")
  let mult = max(valor("multiplicador"), 0.0001)
  let horas = valor("horas"); let saldo = valor("saldo")
  let falta = max(custo - saldo, 0.0)
  let tempo = if prod > 0: falta / prod else: Inf
  let ganhoOffline = prod * horas
  let novaProd = prod * mult
  let retorno = if novaProd > prod: custo / (novaProd - prod) else: Inf
  mostrar(
    linha("Falta para o upgrade", fmt(falta, 0)) &
    linha("Tempo até o upgrade", fmtTempo(tempo)) &
    linha("Ganho offline no período", fmt(ganhoOffline, 0)) &
    linha("Produção após upgrade", fmt(novaProd, 1) & " /h") &
    linha("O upgrade se paga em", fmtTempo(retorno)) &
    "<p class=\"nota\">Simulador offline com os seus números. Não acessa sua conta nem controla o jogo.</p>")

proc calcMemoria() =
  let params = valor("parametros")  # bilhões
  let limite = valor("limite")      # GB
  proc gb(bits: float): float = params * 1e9 * bits / 8 / 1e9
  let tern = gb(1.58)
  var html = linha("Float32 (32 bits)", fmt(gb(32)) & " GB")
  html &= linha("Float16 (16 bits)", fmt(gb(16)) & " GB")
  html &= linha("Int8 (8 bits)", fmt(gb(8)) & " GB")
  html &= linha("Ternário (1,58 bit)", fmt(tern) & " GB")
  html &= linha("Economia ternário × float32", fmt(gb(32) / max(tern, 0.0001), 1) & "× menor")
  if limite > 0:
    html &= linha("Cabe em " & fmt(limite, 0) & " GB?",
      if tern <= limite: "Sim, ternário cabe" else: "Não cabe nem ternário")
    html &= linha("Máx. de parâmetros ternários no limite",
      fmt(limite * 8 / 1.58, 1) & " bilhões")
  mostrar(html & "<p class=\"nota\">Só os pesos, sem cache de contexto nem ativação. Ternário nasce ternário: treinar direto em -1/0/+1, não converter float pronto.</p>")

proc calcGguf() =
  let params = valor("parametros"); let bits = valor("bits")
  let ram = valor("ram"); let vel = valor("velocidade")
  let tamanho = params * bits / 8
  var html = linha("Tamanho aproximado do modelo", fmt(tamanho) & " GB")
  html &= linha("Com margem de contexto (+20%)", fmt(tamanho * 1.2) & " GB")
  if ram > 0:
    html &= linha("Cabe em " & fmt(ram, 0) & " GB?",
      if tamanho * 1.2 <= ram: "Sim" else: "Apertado ou não cabe")
  if vel > 0:
    html &= linha("Tempo para 500 tokens na sua velocidade",
      fmt(500 / vel, 1) & " s")
  mostrar(html)

proc calcMargem() =
  let preco = valor("preco"); let custo = valor("custo")
  let taxa = valor("taxa"); let frete = valor("frete")
  let vendas = valor("vendas")
  let taxaRs = preco * taxa / 100
  let lucro = preco - custo - taxaRs - frete
  let margem = if preco > 0: lucro / preco * 100 else: 0
  mostrar(
    linha("Taxa da plataforma", "R$ " & fmt(taxaRs)) &
    linha("Lucro por venda", "R$ " & fmt(lucro)) &
    linha("Margem sobre o preço", fmt(margem, 1) & "%") &
    linha("Lucro em " & fmt(vendas, 0) & " vendas", "R$ " & fmt(lucro * vendas)) &
    linha("Preço mínimo p/ empatar",
      "R$ " & fmt((custo + frete) / max(1 - taxa / 100, 0.01))))

proc calcBanda() =
  let bitrate = valor("bitrate"); let plataformas = valor("plataformas")
  let horas = valor("horas")
  let upload = bitrate * plataformas
  let gbMes = upload * 3600 * horas * 30 / 8 / 1000
  mostrar(
    linha("Upload necessário", fmt(upload, 1) & " Mbps") &
    linha("Com margem de segurança (+30%)", fmt(upload * 1.3, 1) & " Mbps") &
    linha("Tráfego estimado no mês", fmt(gbMes, 0) & " GB"))

proc calcDrops() =
  let horas = valor("horas"); let taxa = valor("taxa")
  let chance = valor("chance")
  let eventos = horas * taxa
  let esperado = eventos * chance / 100
  let probUm = (1 - pow(1 - chance / 100, eventos)) * 100
  mostrar(
    linha("Eventos no período", fmt(eventos, 0)) &
    linha("Drops/pontos esperados", fmt(esperado, 1)) &
    linha("Chance de pelo menos 1", fmt(probUm, 1) & "%") &
    "<p class=\"nota\">Estimativa com as suas taxas. Não loga em conta nenhuma.</p>")

proc calcCota() =
  let treino = valor("treino"); let cota = valor("cota")
  let sessao = max(valor("sessao"), 0.1)
  mostrar(
    linha("Sessões necessárias", fmt(ceil(treino / sessao), 0)) &
    linha("Semanas de cota", fmt(if cota > 0: treino / cota else: Inf, 1)) &
    linha("Cota que sobra na última semana",
      fmt(cota - (treino mod max(cota, 0.1)), 1) & " h"))

proc calcAudio() =
  let minutos = valor("minutos"); let taxa = valor("taxa")
  let canais = valor("canais"); let bits = valor("bits")
  let fator = max(valor("fator"), 0.01)
  let mb = minutos * 60 * taxa * 1000 * canais * bits / 8 / 1e6
  mostrar(
    linha("WAV sem compressão", fmt(mb, 1) & " MB") &
    linha("Tempo de conversão estimado", fmt(minutos / fator, 1) & " min") &
    "<p class=\"nota\">Fator = quantas vezes mais rápido que o tempo real no seu PC. Meça uma vez e ajuste.</p>")

proc calcFrota() =
  let ramBot = valor("rambot"); let bots = valor("bots")
  let ramVps = valor("ramvps"); let cpuBot = valor("cpubot")
  let totalMb = ramBot * bots
  mostrar(
    linha("RAM total dos bots", fmt(totalMb / 1024) & " GB") &
    linha("CPU total estimada", fmt(cpuBot * bots, 0) & "% de 1 núcleo") &
    linha("Cabe em " & fmt(ramVps, 0) & " GB?",
      if totalMb / 1024 <= ramVps * 0.85: "Sim, com folga"
      elif totalMb / 1024 <= ramVps: "Cabe apertado"
      else: "Não cabe") &
    linha("Máx. de bots com 15% de folga",
      fmt(floor(ramVps * 1024 * 0.85 / max(ramBot, 1)), 0)) &
    "<p class=\"nota\">Checklist: vigia religa bot caído, log rotacionado, sessão expirada tratada, nada de painel aberto na internet. Esta página não acessa sua VPS.</p>")

proc calcSniper() =
  let intervalo = valor("intervalo"); let chance = valor("chance")
  let p = chance / 100
  let tentativas = if p > 0: 1 / p else: Inf
  let horasEsp = tentativas * intervalo / 60
  let tentDia = 24 * 60 / max(intervalo, 0.1)
  let probDia = (1 - pow(1 - p, tentDia)) * 100
  mostrar(
    linha("Tentativas esperadas", fmt(tentativas, 0)) &
    linha("Tempo esperado", fmtTempo(horasEsp)) &
    linha("Tentativas por dia", fmt(tentDia, 0)) &
    linha("Chance em 24 h", fmt(probDia, 1) & "%") &
    "<p class=\"nota\">Simulação com a sua chance por tentativa. Região com vaga muda tudo: confira a região antes de culpar o intervalo.</p>")

proc calcPares() =
  let jogadores = valor("jogadores"); let tier = valor("tier")
  mostrar(
    linha("Pares de comparação no lobby", fmt(jogadores * (jogadores - 1) / 2, 0)) &
    linha("Pares dentro do mesmo tier", fmt(tier * (tier - 1) / 2, 0)) &
    "<p class=\"nota\">É assim que a julgadora ternária aprende: cada lobby vira pares de quem ficou acima de quem, sem professor float.</p>")

proc calcDps() =
  let dps = valor("dps"); let ganhoDps = valor("ganhodps")
  let ehp = valor("ehp"); let ganhoEhp = valor("ganhoehp")
  let novoDps = dps * (1 + ganhoDps / 100)
  let novoEhp = ehp * (1 + ganhoEhp / 100)
  mostrar(
    linha("DPS novo", fmt(novoDps, 0)) &
    linha("EHP novo", fmt(novoEhp, 0)) &
    linha("Índice combinado (raiz DPS×EHP)",
      fmt(sqrt(max(novoDps * novoEhp, 0)), 0) & " (antes " &
      fmt(sqrt(max(dps * ehp, 0)), 0) & ")") &
    "<p class=\"nota\">Build completa é a métrica: classe, ascendência, Spirit e jogabilidade conferidos no avaliador, não só o número solto.</p>")

proc calcComparador() =
  let a = valor("a"); let b = valor("b")
  let rotA = cfg{"rotuloA"}.getStr("A"); let rotB = cfg{"rotuloB"}.getStr("B")
  let menorMelhor = cfg{"menorMelhor"}.getBool(true)
  if a <= 0 or b <= 0:
    mostrar("<p>Preencha os dois valores medidos.</p>"); return
  let diff = abs(a - b) / max(a, b) * 100
  let vencedor = if a == b: "Empate"
    elif (a < b) == menorMelhor: rotA else: rotB
  mostrar(
    linha(rotA, fmt(a)) & linha(rotB, fmt(b)) &
    linha("Diferença", fmt(diff, 1) & "%") &
    linha("Vencedor nesta medição", vencedor) &
    "<p class=\"nota\">Mesma régua, mesmo dado, rodadas intercaladas: é assim que o estudo compara. Um número só não prova linguagem nenhuma.</p>")

# ---------- texto ----------
proc calcHtmlTexto() =
  let html = area()
  var textoLimpo = ""
  var dentroTag = false
  var links: seq[string] = @[]
  var i = 0
  while i < html.len:
    if html[i] == '<':
      dentroTag = true
      if html.substr(i, min(i + 10, html.len - 1)).toLowerAscii.contains("href="):
        let ini = html.find('"', i)
        if ini >= 0:
          let fim = html.find('"', ini + 1)
          if fim > ini: links.add html[ini + 1 ..< fim]
    elif html[i] == '>':
      dentroTag = false; textoLimpo.add ' '
    elif not dentroTag:
      textoLimpo.add html[i]
    inc i
  textoLimpo = textoLimpo.splitWhitespace().join(" ")
  var listaLinks = ""
  for l in links[0 ..< min(links.len, 20)]:
    listaLinks &= "<li>" & esc(l) & "</li>"
  let economia = if html.len > 0:
    (1 - textoLimpo.len.float / html.len.float) * 100 else: 0.0
  mostrar(
    linha("HTML colado", fmt(html.len.float, 0) & " bytes") &
    linha("Texto limpo", fmt(textoLimpo.len.float, 0) & " bytes") &
    linha("Economia", fmt(economia, 1) & "%") &
    linha("Links encontrados", $links.len) &
    "<h3>Texto</h3><pre>" & esc(textoLimpo) & "</pre>" &
    (if links.len > 0: "<h3>Links</h3><ul>" & listaLinks & "</ul>" else: ""))

proc calcMiniaturiza() =
  let entrada = area()
  var saida = ""
  var ultimoEspaco = false
  for c in entrada:
    if c in {' ', '\t', '\n', '\r'}:
      if not ultimoEspaco: saida.add ' '
      ultimoEspaco = true
    else:
      saida.add c; ultimoEspaco = false
  saida = saida.strip()
  let economia = if entrada.len > 0:
    (1 - saida.len.float / entrada.len.float) * 100 else: 0.0
  mostrar(
    linha("Antes", fmt(entrada.len.float, 0) & " bytes") &
    linha("Miniaturizado", fmt(saida.len.float, 0) & " bytes") &
    linha("Economia", fmt(economia, 1) & "%") &
    "<pre>" & esc(saida) & "</pre>" &
    "<p class=\"nota\">Demonstração offline da ideia. O FloppyURL de verdade busca a página e miniaturiza no servidor dele; esta página não chama servidor nenhum.</p>")

proc calcRota() =
  type Parada = tuple[nome: string, x, y: float]
  var paradas: seq[Parada] = @[]
  for linhaTxt in area().splitLines():
    let p = linhaTxt.split(',')
    if p.len >= 3:
      try:
        paradas.add (p[0].strip(), parseFloat(p[1].strip()),
                     parseFloat(p[2].strip()))
      except CatchableError: discard
  if paradas.len < 2:
    mostrar("<p>Escreva pelo menos 2 paradas fictícias, uma por linha: nome,x,y</p>")
    return
  var restantes = paradas[1..^1]
  var atual = paradas[0]
  var ordem = @[atual.nome]
  var total = 0.0
  while restantes.len > 0:
    var melhor = 0; var melhorDist = Inf
    for idx, p in restantes:
      let d = sqrt((p.x - atual.x)^2 + (p.y - atual.y)^2)
      if d < melhorDist: melhorDist = d; melhor = idx
    total += melhorDist
    atual = restantes[melhor]
    ordem.add atual.nome
    restantes.delete(melhor)
  let volta = sqrt((paradas[0].x - atual.x)^2 + (paradas[0].y - atual.y)^2)
  var lista = ""
  for idx, nome in ordem:
    lista &= "<li>" & esc(nome) & "</li>"
  mostrar(
    "<h3>Ordem sugerida (vizinho mais próximo)</h3><ol>" & lista & "</ol>" &
    linha("Distância total (unidades do mapa)", fmt(total + volta, 1)) &
    "<p class=\"nota\">Só paradas fictícias nesta demonstração. No programa de verdade a lista vem da foto e o endereço base fica salvo só no seu celular.</p>")

proc calcMolde() =
  let pedido = area().strip()
  if pedido.len == 0:
    mostrar("<p>Escreva o pedido curto primeiro.</p>"); return
  let molde = """# Pedido refinado — """ & pedido & """

## VISÃO
""" & pedido & """ — resultado final em 1 frase, para quem e para quê.

## PRIORIDADES
1. O que importa mais (ordene).
2. O que pode esperar.

## RESTRIÇÕES P0
- O que nunca pode acontecer (segredo, apagar, gastar, publicar).

## ALVO P1
- Número ou estado que prova que deu certo.

## ESCOPO
- Entra: ...
- Fica fora: ...

## INTERFACES
- Entrada: ...
- Saída: ...

## VERIFICAÇÃO
- Como conferir com entrada conhecida e resultado esperado.

## PRONTO QUANDO
- Lista final entregue com evidência, ou bloqueio nomeado.

## FIXO × VARIÁVEL
- Fixo: ...
- Variável: ...

## AMBIENTE
- Onde roda, com o quê, prazo.

## MÉTRICAS ÂNCORA
- Nota do corretor >= 80/100 e graves = 0 antes de executar."""
  mostrar("<pre>" & esc(molde) & "</pre>" &
    "<p class=\"nota\">Copie, preencha o que falta e confira a nota com o corretor-cego antes de executar. O que você não sabe vira pendência explícita, não invenção.</p>")

proc calcMontador() =
  var saida = cfg{"modelo"}.getStr("")
  for campo in cfg{"campos"}:
    let id = campo{"id"}.getStr("")
    saida = saida.replace("{" & id & "}", texto(id))
  mostrar("<pre>" & esc(saida) & "</pre>" &
    "<p class=\"nota\">Montado só no seu navegador. Nenhuma chave, senha ou token entra aqui: segredo se cola no programa, no seu PC, nunca numa página.</p>")

proc calcChecklist() =
  let itens = cfg{"itens"}
  var marcados = 0; var faltando: seq[string] = @[]
  for idx in 0 ..< itens.len:
    let caixa = el("item-" & $idx)
    if not caixa.isNil and cast[InputElement](caixa).checked:
      inc marcados
    else:
      faltando.add itens[idx].getStr("")
  let total = max(itens.len, 1)
  let pct = marcados.float / total.float * 100
  var veredito = if pct >= 100: "APROVADA — tudo conferido"
    elif pct >= 70: "Quase: feche os itens que faltam"
    else: "Não aprove ainda: falta evidência"
  var lista = ""
  for f in faltando: lista &= "<li>" & esc(f) & "</li>"
  mostrar(
    linha("Conferido", $marcados & " de " & $total & " (" & fmt(pct, 0) & "%)") &
    linha("Veredito", veredito) &
    (if faltando.len > 0: "<h3>Falta</h3><ul>" & lista & "</ul>" else: ""))

proc calcFallback() =
  let opcoes = cfg{"opcoes"}
  var escolhido = ""
  var caidos: seq[string] = @[]
  for idx in 0 ..< opcoes.len:
    let caixa = el("item-" & $idx)
    let nome = opcoes[idx].getStr("")
    if not caixa.isNil and cast[InputElement](caixa).checked:
      caidos.add nome
    elif escolhido.len == 0:
      escolhido = nome
  if escolhido.len == 0:
    mostrar("<p class=\"erro\">Todos marcados como falhando: o roteador esperaria e tentaria de novo, sem inventar provedor.</p>")
  else:
    mostrar(
      linha("Provedores falhando", if caidos.len == 0: "nenhum" else: caidos.join(", ")) &
      linha("Rota escolhida", escolhido) &
      "<p class=\"nota\">Simulação da ordem de fallback. Chave de provedor nunca entra nesta página: ela mora no programa, no seu PC.</p>")

proc calcOverlay() =
  let sel = el("campo-escolha")
  var idx = 0
  if not sel.isNil:
    try: idx = parseInt($cast[InputElement](sel).value)
    except CatchableError: idx = 0
  let recos = cfg{"recos"}
  let textoReco = if idx < recos.len: recos[idx].getStr("") else: ""
  mostrar("<p><strong>Coach:</strong> " & esc(textoReco) & "</p>" &
    "<p class=\"nota\">Demonstração da leitura: no overlay de verdade a recomendação vem da tela do jogo (OCR passivo) e fica travada até evidência melhor aparecer. Quem joga é você.</p>")

proc calcular() =
  case cfg{"tipo"}.getStr("")
  of "json": calcJson()
  of "idle": calcIdle()
  of "memoria": calcMemoria()
  of "gguf": calcGguf()
  of "margem": calcMargem()
  of "banda": calcBanda()
  of "drops": calcDrops()
  of "cota": calcCota()
  of "audio": calcAudio()
  of "frota": calcFrota()
  of "sniper": calcSniper()
  of "pares": calcPares()
  of "dps": calcDps()
  of "comparador": calcComparador()
  of "htmltexto": calcHtmlTexto()
  of "miniaturiza": calcMiniaturiza()
  of "rota": calcRota()
  of "molde": calcMolde()
  of "montador": calcMontador()
  of "checklist": calcChecklist()
  of "fallback": calcFallback()
  of "overlay": calcOverlay()
  else: mostrar("<p>Ferramenta em preparação.</p>")

proc montar() =
  let tipo = cfg{"tipo"}.getStr("")
  var html = ""
  if tipo in ["json", "htmltexto", "miniaturiza", "rota", "molde"]:
    html &= "<label for=\"entrada\">" & esc(cfg{"rotuloEntrada"}.getStr("Entrada")) &
      "</label><textarea id=\"entrada\" rows=\"8\" spellcheck=\"false\">" &
      esc(cfg{"exemplo"}.getStr("")) & "</textarea>"
  if tipo in ["checklist", "fallback"]:
    let itens = if tipo == "checklist": cfg{"itens"} else: cfg{"opcoes"}
    let rotulo = if tipo == "checklist": "Marque o que já conferiu"
                 else: "Marque quem está falhando"
    html &= "<fieldset><legend>" & rotulo & "</legend>"
    for idx in 0 ..< itens.len:
      html &= "<label class=\"caixa\"><input type=\"checkbox\" id=\"item-" &
        $idx & "\"> " & esc(itens[idx].getStr("")) & "</label>"
    html &= "</fieldset>"
  if tipo == "overlay":
    html &= "<label for=\"campo-escolha\">Augment que apareceu</label>" &
      "<select id=\"campo-escolha\">"
    let opcoes = cfg{"opcoes"}
    for idx in 0 ..< opcoes.len:
      html &= "<option value=\"" & $idx & "\">" &
        esc(opcoes[idx].getStr("")) & "</option>"
    html &= "</select>"
  for campo in cfg{"campos"}:
    let id = campo{"id"}.getStr("")
    let ehTexto = campo{"texto"}.getBool(false)
    html &= "<label for=\"campo-" & id & "\">" &
      esc(campo{"rotulo"}.getStr(id)) & "</label>"
    if ehTexto:
      html &= "<input id=\"campo-" & id & "\" type=\"text\" value=\"" &
        esc(campo{"valor"}.getStr("")) & "\">"
    else:
      html &= "<input id=\"campo-" & id &
        "\" type=\"number\" inputmode=\"decimal\" step=\"any\" value=\"" &
        esc(campo{"valor"}.getStr("0")) & "\">"
  html &= "<button id=\"calcular\" type=\"button\">" &
    esc(cfg{"botao"}.getStr("Calcular")) & "</button>"
  html &= "<div id=\"resultado\" aria-live=\"polite\"></div>"
  el("ferramenta").innerHTML = html.cstring
  el("calcular").addEventListener("click", proc(e: Event) = calcular())
  calcular()

when isMainModule:
  cfg = parseJson($el("config").textContent)
  montar()
