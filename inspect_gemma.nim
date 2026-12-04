import src/gguf_reader, tables, strformat, os

let modelPath = "models/gemma-4-e2b-Q2_K.gguf"
if not fileExists(modelPath):
  echo "Arquivo ainda nao encontrado: ", modelPath
  quit(1)

let mi = inspectLlamaGguf(modelPath)
echo "=========================================================="
echo "          INSPEÇÃO DE METADADOS DO GEMMA 4 E2B Q2_K       "
echo "=========================================================="
echo fmt"Arquitetura:          {mi.arch}"
echo fmt"Camadas (blockCount): {mi.blockCount}"
echo fmt"Dimensao (embdLen):   {mi.embeddingLength}"
echo fmt"FFN Dimensao:         {mi.feedForwardLength}"
echo fmt"Heads:                {mi.headCount} (KV: {mi.headCountKv})"
echo fmt"Vocabulario:          {mi.vocabSize} (Lidos: {mi.tokens.len})"
echo fmt"Tamanho do Arquivo:   {float(mi.fileSize)/(1024.0*1024.0):.2f} MB"
echo fmt"Data Offset:          0x{mi.dataOffset:08X}"

echo "\n--- Amostra de Tensores ---"
for k in ["token_embd.weight", "output_norm.weight", "output.weight", "blk.0.attn_q.weight", "blk.0.ffn_gate.weight"]:
  if k in mi.tensors:
    let t = mi.tensors[k]
    echo fmt"Tensor '{k}': type={t.tType}, dims={t.dims}, offset=0x{t.offset:08X}"
