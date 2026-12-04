import src/gguf_reader, tables, strformat, std/strutils

let mi = inspectLlamaGguf("models/gemma-4-e2b-Q2_K.gguf")
var typeCounts = initTable[uint32, int]()
for _, t in mi.tensors:
  typeCounts[t.tType] = typeCounts.getOrDefault(t.tType, 0) + 1

echo "Tipos de Tensores presentes no Gemma 4 E2B Q2_K:"
for tType, count in typeCounts:
  echo fmt"  Tipo {tType}: {count} tensores"

echo "\nTensores fora dos blocos:"
for k, t in mi.tensors:
  if not k.startsWith("blk."):
    echo fmt"  {k:<30} type={t.tType} dims={t.dims} offset=0x{t.offset:08X}"
