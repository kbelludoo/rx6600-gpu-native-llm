import src/gguf_reader
import std/[tables, strformat]

let info = inspectLlamaGguf("models/tinyllama-1.1b-chat-v1.0.Q8_0.gguf")
echo "======================================================================"
echo "         METADADOS DO MODELO BAIXADO DO HUGGINGFACE (1.17 GB)         "
echo "======================================================================"
echo fmt" -> Arquitetura:           {info.arch}"
echo fmt" -> Quantidade de Camadas: {info.blockCount} camadas Transformer"
echo fmt" -> Dimensao de Embedding: {info.embeddingLength}"
echo fmt" -> Feed-Forward Hidden:   {info.feedForwardLength}"
echo fmt" -> Cabecas de Atencao:    {info.headCount} Q-heads, {info.headCountKv} KV-heads"
echo fmt" -> Tamanho do Vocabulario:{info.vocabSize} tokens"
echo fmt" -> Total de Tensores:     {info.tensors.len} tensores no arquivo"
echo fmt" -> Offset dos Dados:      0x{info.dataOffset:08X}"
echo fmt" -> Tamanho Total:         {info.fileSize div (1024*1024)} MB ({info.fileSize} bytes)"
echo fmt" -> Tokens no Vocabulario:  {info.tokens.len} tokens"

if info.tokens.len >= 15044:
  echo "\n[AMOSTRA DE TOKENS DO MODELO]:"
  for i in [0, 1, 2, 3186, 15043]:
    echo fmt"  Token #{i:5d}: {repr(info.tokens[i])}"

echo "\n[DIMENSOES DE TENSORES CHAVE]:"
echo "  token_embd.weight: ", info.tensors["token_embd.weight"].dims, " Tipo: ", info.tensors["token_embd.weight"].tType
echo "  output.weight:     ", info.tensors["output.weight"].dims, " Tipo: ", info.tensors["output.weight"].tType
echo "  blk.0.attn_q:      ", info.tensors["blk.0.attn_q.weight"].dims
echo "  blk.0.attn_k:      ", info.tensors["blk.0.attn_k.weight"].dims

echo "\n[AMOSTRA DE TENSORES IDENTIFICADOS]:"
var count = 0
for k, t in info.tensors:
  echo fmt"  [{count:2d}] {k:<32} (Tipo: {t.tType}, Dims: {t.dims}, Tamanho: {t.sizeBytes div 1024} KB)"
  inc count
  if count >= 10: break
