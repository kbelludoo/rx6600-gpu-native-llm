import std/[streams, tables, strutils, strformat, os]

type
  GgufTensor* = object
    name*: string
    nDims*: uint32
    dims*: seq[uint64]
    tType*: uint32
    offset*: uint64
    sizeBytes*: uint64

  LlamaModelInfo* = object
    arch*: string
    blockCount*: int
    embeddingLength*: int
    feedForwardLength*: int
    headCount*: int
    headCountKv*: int
    vocabSize*: int
    tensors*: Table[string, GgufTensor]
    tokens*: seq[string]
    dataOffset*: uint64
    fileSize*: uint64

proc readStr64(s: Stream): string =
  let len = s.readUInt64()
  if len > 0 and len < 10_000_000:
    result = s.readStr(int(len))
  else:
    result = ""

proc skipGgufValue(s: Stream, valType: uint32) =
  case valType
  of 0, 1, 7: # UINT8, INT8, BOOL
    discard s.readUInt8()
  of 2, 3: # UINT16, INT16
    discard s.readUInt16()
  of 4, 5, 6: # UINT32, INT32, FLOAT32
    discard s.readUInt32()
  of 10, 11, 12: # UINT64, INT64, FLOAT64
    discard s.readUInt64()
  of 8: # STRING
    let len = s.readUInt64()
    if len > 0:
      s.setPosition(s.getPosition() + int(len))
  of 9: # ARRAY
    let subType = s.readUInt32()
    let count = s.readUInt64()
    case subType
    of 0, 1, 7:
      s.setPosition(s.getPosition() + int(count))
    of 2, 3:
      s.setPosition(s.getPosition() + int(count * 2))
    of 4, 5, 6:
      s.setPosition(s.getPosition() + int(count * 4))
    of 10, 11, 12:
      s.setPosition(s.getPosition() + int(count * 8))
    of 8: # ARRAY OF STRINGS
      for i in 0 ..< int(count):
        let slen = s.readUInt64()
        if slen > 0:
          s.setPosition(s.getPosition() + int(slen))
    else:
      for i in 0 ..< int(count):
        skipGgufValue(s, subType)
  else:
    discard

proc inspectLlamaGguf*(filePath: string): LlamaModelInfo =
  let fs = newFileStream(filePath, fmRead)
  if fs == nil:
    raise newException(IOError, fmt"Nao foi possivel abrir {filePath}")
  defer: fs.close()

  result.tensors = initTable[string, GgufTensor]()
  result.tokens = newSeq[string]()

  let magic = fs.readUInt32()
  if magic != 0x46554747'u32:
    raise newException(ValueError, "Magic invalido")

  let version = fs.readUInt32()
  let tensorCount = fs.readUInt64()
  let metadataCount = fs.readUInt64()

  # Lê Metadados
  for m in 0 ..< int(metadataCount):
    let key = readStr64(fs)
    let valType = fs.readUInt32()

    case valType
    of 4: # UINT32
      let v = fs.readUInt32()
      if key == "llama.block_count": result.blockCount = int(v)
      elif key == "llama.embedding_length": result.embeddingLength = int(v)
      elif key == "llama.feed_forward_length": result.feedForwardLength = int(v)
      elif key == "llama.attention.head_count": result.headCount = int(v)
      elif key == "llama.attention.head_count_kv": result.headCountKv = int(v)
      elif key == "llama.vocab_size": result.vocabSize = int(v)
    of 8: # STRING
      let s = readStr64(fs)
      if key == "general.architecture": result.arch = s
    of 9: # ARRAY
      let subType = fs.readUInt32()
      let count = fs.readUInt64()
      if key == "tokenizer.ggml.tokens" and subType == 8:
        for i in 0 ..< int(count):
          result.tokens.add(readStr64(fs))
      else:
        # Pula outros arrays
        case subType
        of 0, 1, 7: fs.setPosition(fs.getPosition() + int(count))
        of 2, 3: fs.setPosition(fs.getPosition() + int(count * 2))
        of 4, 5, 6: fs.setPosition(fs.getPosition() + int(count * 4))
        of 10, 11, 12: fs.setPosition(fs.getPosition() + int(count * 8))
        of 8:
          for i in 0 ..< int(count):
            let slen = fs.readUInt64()
            if slen > 0: fs.setPosition(fs.getPosition() + int(slen))
        else:
          for i in 0 ..< int(count):
            skipGgufValue(fs, subType)
    of 10: # UINT64
      let v = fs.readUInt64()
      if key == "llama.vocab_size": result.vocabSize = int(v)
    else:
      skipGgufValue(fs, valType)

  # Lê Tabela de Tensores
  for t in 0 ..< int(tensorCount):
    var tensor: GgufTensor
    tensor.name = readStr64(fs)
    tensor.nDims = fs.readUInt32()
    tensor.dims = newSeq[uint64](tensor.nDims)
    var numElements: uint64 = 1
    for d in 0 ..< int(tensor.nDims):
      tensor.dims[d] = fs.readUInt64()
      numElements *= tensor.dims[d]
    tensor.tType = fs.readUInt32()
    tensor.offset = fs.readUInt64()

    case tensor.tType
    of 0: tensor.sizeBytes = numElements * 4              # F32
    of 1: tensor.sizeBytes = numElements * 2              # F16
    of 8: tensor.sizeBytes = (numElements * 34) div 32   # Q8_0
    of 2: tensor.sizeBytes = (numElements * 18) div 32   # Q4_0
    else: tensor.sizeBytes = numElements * 4

    result.tensors[tensor.name] = tensor

  let curPos = uint64(fs.getPosition())
  let rem = curPos mod 32'u64
  result.dataOffset = if rem == 0: curPos else: curPos + (32'u64 - rem)
  result.fileSize = uint64(getFileSize(filePath))
