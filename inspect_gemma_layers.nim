import src/gguf_reader, tables, strformat, std/strutils

let mi = inspectLlamaGguf("models/gemma-4-e2b-Q2_K.gguf")
var maxBlock = -1
for k, _ in mi.tensors:
  if k.startsWith("blk.") and k.contains(".attn_q."):
    let parts = k.split(".")
    let bIdx = parseInt(parts[1])
    if bIdx > maxBlock: maxBlock = bIdx

echo fmt"Numero total de blocos (camadas): {maxBlock + 1}"

echo "--- Tensores do Bloco 0 ---"
for k, t in mi.tensors:
  if k.startsWith("blk.0."):
    echo fmt"{k:<30} type={t.tType:<3} dims={t.dims} offset=0x{t.offset:08X}"
