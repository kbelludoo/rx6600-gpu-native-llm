import src/gguf_reader, tables, strformat

let mi = inspectLlamaGguf("models/falcon3-7b-instruct.i2_s.gguf")
echo "Total tokens in vocab: ", mi.tokens.len
for i in 0 ..< 20:
  echo fmt"Token {i}: '{mi.tokens[i]}'"

echo "--- Tokens com texto comum ---"
let testWords = ["Hello", "Hi", " The", " The", "1", "def", "import", "nim", "<|im_start|>", "<|im_end|>", "<s>", "</s>"]
for w in testWords:
  var found = -1
  for i, tok in mi.tokens:
    if tok == w or tok == ("\xE2\x96\x81" & w):
      found = i
      break
  echo fmt"Palavra '{w}': ID={found}"

echo "--- Tensors Especiais ---"
for k in ["token_embd.weight", "output_norm.weight", "output.weight", "blk.0.attn_q.weight", "blk.0.ffn_down.weight"]:
  if k in mi.tensors:
    echo fmt"Tensor '{k}': type={mi.tensors[k].tType}, dims={mi.tensors[k].dims}, offset=0x{mi.tensors[k].offset:X}, size={mi.tensors[k].sizeBytes}"
