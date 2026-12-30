## Ligacao da mini IA no ciclo de geracao (gpu_master).
##
## Sinal real por geracao: tok/s medido no proprio loop
## (tokens gerados / tempo do launch). Bom/ruim por limiar
## documentado: 90% do tok/s de 64 tokens publicado no README
## para cada modelo na RX 6600 (TinyLlama Q8_0 100,3; BitNet
## I2_S 68,4; Falcon3 I2_S 39,7). Abaixo disso a rodada conta
## ruim e enfraquece o regime de workgroups usado (28/56/84 ->
## conservador/padrao/agressivo); acima, reforca. Cada geracao
## grava uma linha no mini_ia.log e a proxima abertura retoma
## os pesos (miniIaComLog).
##
## Limites honestos: VRAM livre nao e medida neste ponto do
## gpu_master, entra neutra (4 GB = entrada 0,5) em vez de
## inventada; e o ajuste sugerido ainda NAO muda wgs/maxTokens
## da geracao (quem chama continua mandando) -- aplicar fica
## para fatia separada com comparacao antes/depois. Megakernel
## e pesos do modelo intactos.

import std/strutils
import mini_ia
export mini_ia

type PerfilModelo* = object
  bitsPorPeso*: float
  tamanhoModeloB*: float
  limiarTokS*: float  ## 90% do publicado no README (64 tok)

proc perfilModelo*(modelo: string): PerfilModelo =
  case modelo.toLowerAscii()
  of "tinyllama": PerfilModelo(bitsPorPeso: 8.5, tamanhoModeloB: 1.1,
                               limiarTokS: 0.9 * 100.3)
  of "bitnet": PerfilModelo(bitsPorPeso: 2.0, tamanhoModeloB: 2.0,
                            limiarTokS: 0.9 * 68.4)
  of "falcon3": PerfilModelo(bitsPorPeso: 2.0, tamanhoModeloB: 7.0,
                             limiarTokS: 0.9 * 39.7)
  else: PerfilModelo(bitsPorPeso: 2.0, tamanhoModeloB: 1.0,
                     limiarTokS: 0.9 * 39.7)  # teto do menor modelo

proc regimeDeWorkgroups*(wgs: int): RegimeExecucao =
  if wgs <= 28: reConservador
  elif wgs >= 84: reAgressivo
  else: rePadrao

proc registrarGeracao*(ia: var MiniIaRx6600, modelo: string,
                       tokensPrompt: int, tokSMedido: float,
                       workgroups: int): bool =
  ## Aprende com a geracao que acabou de rodar e grava no log.
  ## tok/s <= 0 (sem medida) nao ensina nada: devolve false sem
  ## gravar, para nao poluir o log com sinal inventado.
  if tokSMedido <= 0: return false
  let perfil = perfilModelo(modelo)
  result = tokSMedido >= perfil.limiarTokS
  let medidas = MedidasInferencia(
    tokensPrompt: tokensPrompt,
    vramLivreGB: 4.0,  # nao medido aqui: neutro, ver cabecalho
    tokensPorSegundo: tokSMedido,
    bitsPorPeso: perfil.bitsPorPeso,
    tamanhoModeloB: perfil.tamanhoModeloB)
  ia.aprender(medidas, regimeDeWorkgroups(workgroups), result)
