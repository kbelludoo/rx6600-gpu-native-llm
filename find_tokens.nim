import src/gguf_reader, strutils, tables, strformat

let mi = inspectLlamaGguf("models/falcon3-7b-instruct.i2_s.gguf")

proc findTok(text: string): int =
  result = -1
  # Procura exato ou com prefixo de espaco Ġ (\xc4\xa0) ou   (\xe2\x96\x81)
  for i, t in mi.tokens:
    if t == text: return i
  for i, t in mi.tokens:
    if t == "\xC4\xA0" & text or t == "\xE2\x96\x81" & text or t == " " & text:
      return i

let words = ["The", "the", "capital", "of", "France", "is", "Paris", "Hello", "world", "Nim", "is", "a", "fast", "programming", "language", "def", "func"]
for w in words:
  echo fmt"'{w}': {findTok(w)}"
