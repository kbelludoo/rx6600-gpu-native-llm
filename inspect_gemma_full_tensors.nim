import src/gguf_reader, tables, strformat, std/strutils

let mi = inspectLlamaGguf("models/gemma-4-e2b-Q2_K.gguf")

echo "--- Todos os Tensores do Bloco 0 ---"
for k, t in mi.tensors:
  if k.startsWith("blk.0."):
    echo fmt"{k:<35} type={t.tType:<3} dims={t.dims} offset=0x{t.offset:08X}"

echo "\n--- Todos os Tensores Fora dos Blocos ---"
for k, t in mi.tensors:
  if not k.startsWith("blk."):
    echo fmt"{k:<35} type={t.tType:<3} dims={t.dims} offset=0x{t.offset:08X}"
