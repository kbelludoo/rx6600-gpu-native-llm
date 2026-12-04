import std/[strformat, math]

# 1. Versão original do kernel com uint exp e underflow
proc halfToFloatBuggy(h: uint16): float32 =
  let sign: uint32 = (uint32(h) and 0x8000'u32) shl 16
  var exp: uint32  = (uint32(h) and 0x7C00'u32) shr 10
  var mant: uint32 = (uint32(h) and 0x03FF'u32)
  if exp == 0:
    if mant == 0:
      return cast[float32](sign)
    # BUG: exp é uint32. exp-- quando exp=0 sofre UNDERFLOW para 4294967295!
    while (mant and 0x0400'u32) == 0:
      mant = mant shl 1
      exp = exp - 1'u32
    exp = exp + 1'u32
    mant = mant and (not 0x0400'u32)
  elif exp == 31:
    return cast[float32](sign or 0x7F800000'u32 or (mant shl 13))
  exp = exp + (127'u32 - 15'u32)
  let bits = sign or (exp shl 23) or (mant shl 13)
  return cast[float32](bits)

# 2. Versão corrigida com signed int e tratamento exato de subnormais
proc halfToFloatCorrected(h: uint16): float32 =
  let sign: uint32 = (uint32(h) and 0x8000'u32) shl 16
  var exp: int32   = int32((uint32(h) and 0x7C00'u32) shr 10)
  var mant: uint32 = (uint32(h) and 0x03FF'u32)
  if exp == 0:
    if mant == 0:
      return cast[float32](sign)
    # Correção: exp é int32 com sinal, sem underflow
    while (mant and 0x0400'u32) == 0:
      mant = mant shl 1
      exp -= 1
    exp += 1
    mant = mant and (not 0x0400'u32)
  elif exp == 31:
    return cast[float32](sign or 0x7F800000'u32 or (mant shl 13))
  let biasedExp = uint32(exp + (127 - 15))
  let bits = sign or (biasedExp shl 23) or (mant shl 13)
  return cast[float32](bits)

# 3. Referência matemática exata: (-1)^sign * 2^(exp - 15) * (mant / 1024)
proc halfToFloatRef(h: uint16): float32 =
  let sign = (h and 0x8000'u16) != 0
  let exp = int((h and 0x7C00'u16) shr 10)
  let mant = int(h and 0x03FF'u16)
  var val: float32 = 0.0
  if exp == 0:
    if mant == 0: return if sign: -0.0f else: 0.0f
    # Subnormal: 2^(-14) * (mant / 1024)
    val = pow(2.0f, -14.0f) * (float32(mant) / 1024.0f)
  elif exp == 31:
    if mant == 0: return if sign: -Inf else: Inf
    return NaN
  else:
    # Normal: 2^(exp - 15) * (1 + mant / 1024)
    val = pow(2.0f, float32(exp - 15)) * (1.0f + float32(mant) / 1024.0f)
  return if sign: -val else: val

proc main() =
  echo "================================================================================"
  echo "  AUDITORIA & COMPARATIVO MATEMATICO: CONVERSAO FP16 -> FP32"
  echo "================================================================================"

  var buggyCorruptions = 0
  var correctedErrors = 0
  var maxDiffCorrected: float32 = 0.0

  # Testa todas as 65.536 combinações possíveis de números half de 16 bits!
  for i in 0 ..< 65536:
    let h = uint16(i)
    let refVal = halfToFloatRef(h)
    let buggyVal = halfToFloatBuggy(h)
    let corrVal = halfToFloatCorrected(h)

    # Verifica NaN
    if refVal.classify == fcNaN:
      continue

    # Verifica se a versão buggy corrompeu o valor
    if buggyVal != refVal:
      if buggyVal.classify == fcNaN or abs(buggyVal - refVal) > 1e-6:
        buggyCorruptions += 1
        if buggyCorruptions <= 5:
          echo fmt"  [BUG ENCONTRADO] h=0x{h:04X}: Ref={refVal} | Buggy={buggyVal} | Corrigido={corrVal}"

    # Verifica a versão corrigida
    let diff = abs(corrVal - refVal)
    if diff > maxDiffCorrected: maxDiffCorrected = diff
    if diff > 1e-6 and not (refVal.classify in {fcInf, fcNegInf}):
      correctedErrors += 1

  echo "\n================================================================================"
  echo "  RESULTADOS DA VARREDURA COMPLETA (65.536 valores Half)"
  echo "================================================================================"
  echo fmt" -> Total de Corrupcoes no 'half_to_float' Original: {buggyCorruptions} valores!"
  echo fmt" -> Total de Erros na Versao Corrigida:                {correctedErrors} valores"
  echo fmt" -> Maior diferenca numerica da versao corrigida:     {maxDiffCorrected:.10f}"

  if buggyCorruptions > 0 and correctedErrors == 0:
    echo "\n  [PASS] A versao corrigida alcancou 100% de precisao matematica!"
    echo "  [PASS] O bug de underflow em subnormais da versao original foi comprovado e eliminado."
  else:
    echo "\n  [FAIL] Falha na verificacao da correcao de half_to_float."
    quit(1)

main()
