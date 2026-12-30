## Integracao mini IA x ciclo de geracao: tok/s acima do limiar
## documentado grava bom, abaixo grava ruim, sem medida nao grava.
import std/[unittest, os, strutils]
import ../src/mini_ia_loop

suite "mini IA no loop rx6600":
  test "limiar por modelo, bom/ruim no log, retoma pesos":
    let caminho = getTempDir() / "mini-ia-loop-rx6600.log"
    if fileExists(caminho): removeFile(caminho)
    var ia = miniIaComLog(caminho)
    check registrarGeracao(ia, "falcon3", 32, 40.6, 84)   # >= 35,7
    check not registrarGeracao(ia, "falcon3", 32, 20.0, 84)
    check registrarGeracao(ia, "tinyllama", 32, 102.2, 56)
    check not registrarGeracao(ia, "bitnet", 32, 0.0, 84)  # sem medida
    let conteudo = readFile(caminho)
    check conteudo.count("resultado=bom") == 2
    check conteudo.count("resultado=ruim") == 1
    check miniIaComLog(caminho).pesos == ia.pesos
    check regimeDeWorkgroups(28) == reConservador
    check regimeDeWorkgroups(56) == rePadrao
    check regimeDeWorkgroups(84) == reAgressivo
    zerarLog(caminho)
