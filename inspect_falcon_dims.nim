import src/gguf_reader, std/[strformat, tables, os]

proc main() =
  let mi = inspectLlamaGguf("models/falcon3-7b-instruct.i2_s.gguf")
  echo "Block count: ", mi.blockCount
  for k in ["blk.0.attn_q.weight", "blk.0.attn_k.weight", "blk.0.attn_v.weight", "blk.0.attn_output.weight", "blk.0.ffn_gate.weight", "blk.0.ffn_up.weight", "blk.0.ffn_down.weight"]:
    if mi.tensors.hasKey(k):
      let t = mi.tensors[k]
      echo fmt"{k:<28} -> dims={t.dims}, type={t.tType}, sizeBytes={t.sizeBytes}"

main()
