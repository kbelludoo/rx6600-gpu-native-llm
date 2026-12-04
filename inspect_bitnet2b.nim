import src/gguf_reader, tables, strformat, std/strutils

let mi = inspectLlamaGguf("models/bitnet-b1.58-2B-4T.i2_s.gguf")
echo "=========================================================="
echo "          INSPEÇÃO DE METADADOS DO BITNET 2B I2_S         "
echo "=========================================================="
echo fmt"Arquitetura:          {mi.arch}"
echo fmt"Camadas (blockCount): {mi.blockCount}"
echo fmt"Dimensao (embdLen):   {mi.embeddingLength}"
echo fmt"FFN Dimensao:         {mi.feedForwardLength}"
echo fmt"Heads:                {mi.headCount} (KV: {mi.headCountKv})"
echo fmt"Vocabulario:          {mi.vocabSize} (Lidos: {mi.tokens.len})"
echo fmt"Tamanho do Arquivo:   {float(mi.fileSize)/(1024.0*1024.0):.2f} MB"
echo fmt"Data Offset:          0x{mi.dataOffset:08X}"

var typeCounts = initTable[uint32, int]()
for _, t in mi.tensors:
  typeCounts[t.tType] = typeCounts.getOrDefault(t.tType, 0) + 1

echo "\nTipos de Tensores presentes:"
for tType, count in typeCounts:
  echo fmt"  Tipo {tType}: {count} tensores"

echo "\n--- Amostra de Tensores Bloco 0 ---"
for k, t in mi.tensors:
  if k.startsWith("blk.0."):
    echo fmt"  {k:<30} type={t.tType:<3} dims={t.dims} offset=0x{t.offset:08X}"
