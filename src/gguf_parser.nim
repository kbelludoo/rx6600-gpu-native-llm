import std/[streams, tables, strutils, strformat]

const
  GgufMagic* = 0x46554747'u32 # 'GGUF'
  GgufVersion* = 3'u32

# Tipos de dados de metadados GGUF
type
  GgufType* = enum
    GgufTypeUint8 = 0
    GgufTypeInt8 = 1
    GgufTypeUint16 = 2
    GgufTypeInt16 = 3
    GgufTypeUint32 = 4
    GgufTypeInt32 = 5
    GgufTypeFloat32 = 6
    GgufTypeBool = 7
    GgufTypeString = 8
    GgufTypeArray = 9
    GgufTypeUint64 = 10
    GgufTypeInt64 = 11
    GgufTypeFloat64 = 12

  # Tipos de tensores suportados
  GgmlType* = enum
    GgmlF32 = 0
    GgmlF16 = 1
    GgmlQ4_0 = 2
    GgmlQ4_1 = 3
    GgmlQ8_0 = 8

  TensorDesc* = object
    name*: string
    nDims*: uint32
    dims*: seq[uint64]
    tType*: GgmlType
    offset*: uint64
    sizeInBytes*: uint64

  GgufModel* = object
    magic*: uint32
    version*: uint32
    tensorCount*: uint64
    metadataCount*: uint64
    metadata*: Table[string, string]
    tensors*: Table[string, TensorDesc]
    dataOffset*: uint64
    filePath*: string

# Leitura de string estilo GGUF (uint64 length + UTF8 bytes)
proc readGgufString(s: Stream): string =
  let len = s.readUInt64()
  if len > 0:
    result = s.readStr(int(len))
  else:
    result = ""

proc writeGgufString(s: Stream, str: string) =
  s.write(uint64(str.len))
  if str.len > 0:
    s.write(str)

# Parser de cabeçalho e descritores GGUF
proc parseGguf*(filePath: string): GgufModel =
  result.filePath = filePath
  result.metadata = initTable[string, string]()
  result.tensors = initTable[string, TensorDesc]()

  let fs = newFileStream(filePath, fmRead)
  if fs == nil:
    raise newException(IOError, fmt"Nao foi possivel abrir o arquivo: {filePath}")
  defer: fs.close()

  result.magic = fs.readUInt32()
  if result.magic != GgufMagic:
    raise newException(ValueError, fmt"Assinatura GGUF invalida: 0x{result.magic:08X}")

  result.version = fs.readUInt32()
  result.tensorCount = fs.readUInt64()
  result.metadataCount = fs.readUInt64()

  # Lê Metadados
  for i in 0 ..< int(result.metadataCount):
    let key = readGgufString(fs)
    let valType = GgufType(fs.readUInt32())
    case valType
    of GgufTypeString:
      result.metadata[key] = readGgufString(fs)
    of GgufTypeUint32:
      result.metadata[key] = $fs.readUInt32()
    of GgufTypeInt32:
      result.metadata[key] = $fs.readInt32()
    of GgufTypeFloat32:
      result.metadata[key] = $fs.readFloat32()
    of GgufTypeBool:
      result.metadata[key] = $bool(fs.readUInt8())
    of GgufTypeUint64:
      result.metadata[key] = $fs.readUInt64()
    else:
      # Pula outros tipos primitivos
      discard fs.readUInt64()

  # Lê Tabela de Tensores
  for i in 0 ..< int(result.tensorCount):
    var t: TensorDesc
    t.name = readGgufString(fs)
    t.nDims = fs.readUInt32()
    t.dims = newSeq[uint64](t.nDims)
    var numElements: uint64 = 1
    for d in 0 ..< int(t.nDims):
      t.dims[d] = fs.readUInt64()
      numElements *= t.dims[d]
    let typeVal = fs.readUInt32()
    case typeVal
    of 0: t.tType = GgmlF32
    of 1: t.tType = GgmlF16
    of 2: t.tType = GgmlQ4_0
    of 3: t.tType = GgmlQ4_1
    of 8: t.tType = GgmlQ8_0
    else: t.tType = GgmlF32
    t.offset = fs.readUInt64()

    # Calcula tamanho em bytes
    case t.tType
    of GgmlF32: t.sizeInBytes = numElements * 4
    of GgmlF16: t.sizeInBytes = numElements * 2
    of GgmlQ8_0: t.sizeInBytes = (numElements * 34) div 32
    of GgmlQ4_0: t.sizeInBytes = (numElements * 18) div 32
    else: t.sizeInBytes = numElements * 4

    result.tensors[t.name] = t

  # Alinhamento de 32 bytes para o início dos dados binários
  let curPos = uint64(fs.getPosition())
  let alignment = 32'u64
  let rem = curPos mod alignment
  result.dataOffset = if rem == 0: curPos else: curPos + (alignment - rem)

# Utilitário: Cria um arquivo GGUF binário válido para testes
proc createSampleGguf*(
  filePath: string,
  vocabSize, embedDim, hiddenDim: int,
  layers: int = 1
) =
  let fs = newFileStream(filePath, fmWrite)
  if fs == nil:
    raise newException(IOError, "Nao foi possivel criar o arquivo GGUF")
  defer: fs.close()

  # 1. Cabeçalho
  fs.write(GgufMagic)
  fs.write(GgufVersion)

  let tensorNames = @[
    "token_embd.weight",
    "output_norm.weight",
    "output.weight",
    "blk.0.attn_qkv.weight",
    "blk.0.attn_out.weight",
    "blk.0.ffn_up.weight",
    "blk.0.ffn_down.weight"
  ]

  fs.write(uint64(tensorNames.len)) # tensor count
  fs.write(uint64(4))               # metadata count

  # 2. Metadados
  writeGgufString(fs, "general.architecture")
  fs.write(uint32(GgufTypeString))
  writeGgufString(fs, "llama_gpu_native")

  writeGgufString(fs, "llama.embedding_length")
  fs.write(uint32(GgufTypeUint32))
  fs.write(uint32(embedDim))

  writeGgufString(fs, "llama.block_count")
  fs.write(uint32(GgufTypeUint32))
  fs.write(uint32(layers))

  writeGgufString(fs, "llama.vocab_size")
  fs.write(uint32(GgufTypeUint32))
  fs.write(uint32(vocabSize))

  # 3. Tabela de Tensores
  var offsets = newSeq[uint64](tensorNames.len)
  var sizes = newSeq[uint64](tensorNames.len)

  sizes[0] = uint64(vocabSize * embedDim * sizeof(float32))     # token_embd
  sizes[1] = uint64(embedDim * sizeof(float32))                  # output_norm
  sizes[2] = uint64(embedDim * vocabSize * sizeof(float32))     # output
  sizes[3] = uint64(embedDim * (3 * embedDim) * sizeof(float32))# attn_qkv
  sizes[4] = uint64(embedDim * embedDim * sizeof(float32))      # attn_out
  sizes[5] = uint64(embedDim * hiddenDim * sizeof(float32))     # ffn_up
  sizes[6] = uint64(hiddenDim * embedDim * sizeof(float32))     # ffn_down

  var currentOffset = 0'u64
  for i in 0 ..< tensorNames.len:
    offsets[i] = currentOffset
    # Alinhamento de cada tensor em 32 bytes
    let alignedSize = (sizes[i] + 31) and (not 31'u64)
    currentOffset += alignedSize

  # Escreve descritores
  # 0: token_embd
  writeGgufString(fs, tensorNames[0])
  fs.write(uint32(2))
  fs.write(uint64(embedDim))
  fs.write(uint64(vocabSize))
  fs.write(uint32(GgmlF32))
  fs.write(offsets[0])

  # 1: output_norm
  writeGgufString(fs, tensorNames[1])
  fs.write(uint32(1))
  fs.write(uint64(embedDim))
  fs.write(uint32(GgmlF32))
  fs.write(offsets[1])

  # 2: output
  writeGgufString(fs, tensorNames[2])
  fs.write(uint32(2))
  fs.write(uint64(embedDim))
  fs.write(uint64(vocabSize))
  fs.write(uint32(GgmlF32))
  fs.write(offsets[2])

  # 3: attn_qkv
  writeGgufString(fs, tensorNames[3])
  fs.write(uint32(2))
  fs.write(uint64(embedDim))
  fs.write(uint64(3 * embedDim))
  fs.write(uint32(GgmlF32))
  fs.write(offsets[3])

  # 4: attn_out
  writeGgufString(fs, tensorNames[4])
  fs.write(uint32(2))
  fs.write(uint64(embedDim))
  fs.write(uint64(embedDim))
  fs.write(uint32(GgmlF32))
  fs.write(offsets[4])

  # 5: ffn_up
  writeGgufString(fs, tensorNames[5])
  fs.write(uint32(2))
  fs.write(uint64(embedDim))
  fs.write(uint64(hiddenDim))
  fs.write(uint32(GgmlF32))
  fs.write(offsets[5])

  # 6: ffn_down
  writeGgufString(fs, tensorNames[6])
  fs.write(uint32(2))
  fs.write(uint64(hiddenDim))
  fs.write(uint64(embedDim))
  fs.write(uint32(GgmlF32))
  fs.write(offsets[6])

  # Alinhamento do cabeçalho
  let cur = uint64(fs.getPosition())
  let remPad = cur mod 32'u64
  let pad = if remPad == 0'u64: 0'u64 else: 32'u64 - remPad
  for i in 0 ..< int(pad): fs.write(uint8(0))

  # 4. Dados Binários dos Tensores (Pesos com correlação semântica determinística)
  for i in 0 ..< tensorNames.len:
    let numFloats = int(sizes[i] div 4)
    for f in 0 ..< numFloats:
      let val = float32(((f * 31 + i * 17) mod 1000) - 500) * 0.002f
      fs.write(val)
    let remSize = sizes[i] mod 32'u64
    let padTensor = if remSize == 0'u64: 0'u64 else: 32'u64 - remSize
    for p in 0 ..< int(padTensor): fs.write(uint8(0))
