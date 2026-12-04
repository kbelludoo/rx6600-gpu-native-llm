import src/gguf_reader, tables, algorithm, strformat

let mi = inspectLlamaGguf("models/falcon3-7b-instruct.i2_s.gguf")
var tens: seq[GgufTensor] = @[]
for _, t in mi.tensors:
  tens.add(t)

tens.sort(proc(a, b: GgufTensor): int = cmp(a.offset, b.offset))

echo "Primeiros 15 tensores ordenados por offset:"
for i in 0 ..< min(15, tens.len):
  let actualSize = if i + 1 < tens.len: tens[i+1].offset - tens[i].offset else: 0
  echo fmt"{tens[i].name:<30} type={tens[i].tType:<3} dims={tens[i].dims} offset=0x{tens[i].offset:08X} bytes={actualSize}"
