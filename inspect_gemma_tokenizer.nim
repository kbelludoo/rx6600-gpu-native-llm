import src/gguf_reader
import std/[streams, strformat, tables, os]

proc main() =
  let modelPath = "models/gemma-4-e2b-Q2_K.gguf"
  if not fileExists(modelPath): quit(1)
  let mi = inspectLlamaGguf(modelPath)

  echo "=== Gemma 4 E2B Metadata ==="
  echo "Data Offset: ", mi.dataOffset
  echo "Tensors Count: ", mi.tensors.len
  for k in ["token_embd.weight", "output_norm.weight", "output.weight"]:
    if mi.tensors.hasKey(k):
      let t = mi.tensors[k]
      echo fmt"Tensor '{k}': offset={t.offset}, type={t.tType}, dims={t.dims}"
    else:
      echo fmt"Tensor '{k}' NOT FOUND"

main()
