import std/[os, osproc, strutils, algorithm]

proc getSha256(path: string): string =
  let outp = execProcess("certutil", args = ["-hashfile", path, "SHA256"], options = {poUsePath})
  let lines = outp.splitLines()
  if lines.len >= 2:
    return lines[1].strip().toUpperAscii()
  return ""

var entries: seq[string] = @[]

for root in ["GPU-LLM-011/kernels", "GPU-LLM-011/tests", "GPU-LLM-011/metrics", "GPU-LLM-011/docs"]:
  for path in walkDirRec(root):
    let ext = splitFile(path).ext.toLowerAscii()
    if ext in [".cl", ".nim", ".json", ".md"]:
      let hash = getSha256(path)
      let cleanPath = path.replace("\\", "/")
      if hash.len > 0:
        entries.add(hash & "  " & cleanPath)

entries.sort()
writeFile("GPU-LLM-011/SHA256SUMS", entries.join("\n") & "\n")
echo "SHA256SUMS atualizado com ", entries.len, " arquivos."
