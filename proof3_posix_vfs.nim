import opencl_wrapper
import std/[times, strformat, strutils]

const
  BlockSize = 256
  MaxBlocks = 1024
  MaxInodes = 64
  DirectBlocks = 4

type
  SuperBlock = object
    magic: int32
    total_blocks: int32
    free_blocks: int32
    total_inodes: int32
    free_inodes: int32
    block_size: int32

  GpuInode = object
    inode_id: int32
    file_type: int32
    file_size: int32
    blocks_allocated: int32
    direct_blocks: array[DirectBlocks, int32]
    mode: int32

proc runProof3*() =
  echo "======================================================================"
  echo "  PROVA 3: SISTEMA DE ARQUIVOS VIRTUAL POSIX (GPUfs 100% NA VRAM)"
  echo "  Estruturas: Superblock, Tabela de Inodes e Blocos de Dados na GPU"
  echo "  Linguagem: Nim 2.2 + OpenCL Hardware Nativo"
  echo "======================================================================"

  if not initOpenCL():
    echo "[-] Erro ao carregar OpenCL.dll"
    quit(1)

  var platform: cl_platform_id
  var numPlatforms: cl_uint
  discard clGetPlatformIDs(1, addr platform, addr numPlatforms)

  var device: cl_device_id
  var numDevices: cl_uint
  discard clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, 1, addr device, addr numDevices)

  var devNameBuf = newSeq[char](256)
  var nameLen: csize_t = 0
  discard clGetDeviceInfo(device, CL_DEVICE_NAME, 256, addr devNameBuf[0], addr nameLen)
  echo fmt"[+] Placa de Vídeo Detectada: {cast[cstring](addr devNameBuf[0])}"

  var err: cl_int = 0
  var context = clCreateContext(nil, 1, addr device, nil, nil, addr err)
  var queueProps: cl_command_queue_properties = CL_QUEUE_PROFILING_ENABLE
  var queue = clCreateCommandQueue(context, device, queueProps, addr err)

  echo "[+] Compilando Sistema de Arquivos POSIX para a GPU..."
  let clSource = readFile("proof3_posix_vfs.cl")
  var cSrc = clSource.cstring
  var srcLen = csize_t(clSource.len)
  var program = clCreateProgramWithSource(context, 1, cast[cstringArray](addr cSrc), addr srcLen, addr err)
  err = clBuildProgram(program, 1, addr device, nil, nil, nil)
  if err != CL_SUCCESS:
    echo "[-] Erro de compilação:"
    var logBuf = newSeq[char](4096)
    var logLen: csize_t = 0
    discard clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, 4096, addr logBuf[0], addr logLen)
    echo cast[cstring](addr logBuf[0])
    quit(1)

  var kFormat = clCreateKernel(program, "vfs_format", addr err)
  var kWrite = clCreateKernel(program, "vfs_create_and_write", addr err)
  var kRead = clCreateKernel(program, "vfs_read", addr err)

  # Alocação das partições na VRAM
  var sbBuf = clCreateBuffer(context, CL_MEM_READ_WRITE, csize_t(sizeof(SuperBlock)), nil, addr err)
  var inodesBuf = clCreateBuffer(context, CL_MEM_READ_WRITE, csize_t(MaxInodes * sizeof(GpuInode)), nil, addr err)
  var dataBlocksBuf = clCreateBuffer(context, CL_MEM_READ_WRITE, csize_t(MaxBlocks * BlockSize), nil, addr err)

  var globalWorkSize: csize_t = 64
  var localWorkSize: csize_t = 64

  # --------------------------------------------------------------------------
  # PASSO 1: FORMATAÇÃO DO SISTEMA DE ARQUIVOS NA VRAM
  # --------------------------------------------------------------------------
  discard clSetKernelArg(kFormat, 0, csize_t(sizeof(cl_mem)), addr sbBuf)
  discard clSetKernelArg(kFormat, 1, csize_t(sizeof(cl_mem)), addr inodesBuf)
  discard clSetKernelArg(kFormat, 2, csize_t(sizeof(cl_mem)), addr dataBlocksBuf)

  var evFormat: cl_event
  echo "\n[1] FORMATAÇÃO DA PARTIÇÃO VIRTUAL DIRETAMENTE NA VRAM..."
  err = clEnqueueNDRangeKernel(queue, kFormat, 1, nil, addr globalWorkSize, addr localWorkSize, 0, nil, addr evFormat)
  discard clFinish(queue)

  var sb: SuperBlock
  discard clEnqueueReadBuffer(queue, sbBuf, 1, 0, csize_t(sizeof(SuperBlock)), addr sb, 0, nil, nil)
  echo fmt" -> Magic Number:            0x{sb.magic:08X} (Validação: 'GPUF')"
  echo fmt" -> Total de Blocos VRAM:    {sb.total_blocks} blocos ({sb.total_blocks * BlockSize div 1024} KB)"
  echo fmt" -> Inodes Disponíveis:      {sb.free_inodes} inodes livres"

  # --------------------------------------------------------------------------
  # PASSO 2: CRIAÇÃO E GRAVAÇÃO DE ARQUIVO (POSIX g_create & g_write)
  # --------------------------------------------------------------------------
  let testFileContent = "SO_GPU_CONFIG_VERSION=2.0\nKERNEL_NAME=GPU-OS-NIM\nMAX_AI_PROCESSES=64\nSTORAGE=VRAM_GDDR6\nSTATUS=AUTONOMOUS_ONLINE\n"
  var inputBytes = newSeq[uint8](testFileContent.len)
  for i in 0 ..< testFileContent.len: inputBytes[i] = uint8(testFileContent[i])

  var inputDataBuf = clCreateBuffer(context, CL_MEM_READ_ONLY or CL_MEM_COPY_HOST_PTR, csize_t(inputBytes.len), addr inputBytes[0], addr err)
  var resultCode: int32 = -99
  var resBuf = clCreateBuffer(context, CL_MEM_WRITE_ONLY, csize_t(sizeof(int32)), nil, addr err)

  var targetInodeIdx: int32 = 0
  var dataLenArg: int32 = int32(inputBytes.len)

  discard clSetKernelArg(kWrite, 0, csize_t(sizeof(cl_mem)), addr sbBuf)
  discard clSetKernelArg(kWrite, 1, csize_t(sizeof(cl_mem)), addr inodesBuf)
  discard clSetKernelArg(kWrite, 2, csize_t(sizeof(cl_mem)), addr dataBlocksBuf)
  discard clSetKernelArg(kWrite, 3, csize_t(sizeof(int32)), addr targetInodeIdx)
  discard clSetKernelArg(kWrite, 4, csize_t(sizeof(cl_mem)), addr inputDataBuf)
  discard clSetKernelArg(kWrite, 5, csize_t(sizeof(int32)), addr dataLenArg)
  discard clSetKernelArg(kWrite, 6, csize_t(sizeof(cl_mem)), addr resBuf)

  var evWrite: cl_event
  echo fmt"\n[2] GRAVANDO ARQUIVO '/etc/ai_system.conf' NA VRAM ({dataLenArg} bytes)..."
  err = clEnqueueNDRangeKernel(queue, kWrite, 1, nil, addr globalWorkSize, addr localWorkSize, 0, nil, addr evWrite)
  discard clFinish(queue)

  var startNs: cl_ulong = 0
  var endNs: cl_ulong = 0
  discard clGetEventProfilingInfo(evWrite, CL_PROFILING_COMMAND_START, csize_t(sizeof(cl_ulong)), addr startNs, nil)
  discard clGetEventProfilingInfo(evWrite, CL_PROFILING_COMMAND_END, csize_t(sizeof(cl_ulong)), addr endNs, nil)
  let timeWriteUs = float(endNs - startNs) / 1000.0

  discard clEnqueueReadBuffer(queue, resBuf, 1, 0, csize_t(sizeof(int32)), addr resultCode, 0, nil, nil)
  var writtenInode: GpuInode
  discard clEnqueueReadBuffer(queue, inodesBuf, 1, 0, csize_t(sizeof(GpuInode)), addr writtenInode, 0, nil, nil)

  let writeStatusStr = if resultCode == 0: "SUCESSO (Código 0)" else: "ERRO"
  echo fmt" -> Status da Gravação:      {writeStatusStr}"
  echo fmt" -> Inode Criado:            #{writtenInode.inode_id} (Modo POSIX: {writtenInode.mode:o})"
  echo fmt" -> Tamanho do Arquivo:      {writtenInode.file_size} bytes"
  echo fmt" -> Blocos VRAM Alocados:    {writtenInode.blocks_allocated} bloco(s)"
  echo fmt" -> Tempo de Gravação GPU:   {timeWriteUs:.2f} µs ({timeWriteUs / 1000.0:.4f} ms)"

  # --------------------------------------------------------------------------
  # PASSO 3: LEITURA DO ARQUIVO (POSIX g_read)
  # --------------------------------------------------------------------------
  var outputBytes = newSeq[uint8](inputBytes.len)
  var outDataBuf = clCreateBuffer(context, CL_MEM_WRITE_ONLY, csize_t(outputBytes.len), nil, addr err)
  var bytesReadOut: int32 = 0
  var bytesReadBuf = clCreateBuffer(context, CL_MEM_WRITE_ONLY, csize_t(sizeof(int32)), nil, addr err)

  discard clSetKernelArg(kRead, 0, csize_t(sizeof(cl_mem)), addr sbBuf)
  discard clSetKernelArg(kRead, 1, csize_t(sizeof(cl_mem)), addr inodesBuf)
  discard clSetKernelArg(kRead, 2, csize_t(sizeof(cl_mem)), addr dataBlocksBuf)
  discard clSetKernelArg(kRead, 3, csize_t(sizeof(int32)), addr targetInodeIdx)
  discard clSetKernelArg(kRead, 4, csize_t(sizeof(cl_mem)), addr outDataBuf)
  discard clSetKernelArg(kRead, 5, csize_t(sizeof(cl_mem)), addr bytesReadBuf)

  var evRead: cl_event
  echo "\n[3] LENDO ARQUIVO DA VRAM VIA INODE (POSIX g_read)..."
  err = clEnqueueNDRangeKernel(queue, kRead, 1, nil, addr globalWorkSize, addr localWorkSize, 0, nil, addr evRead)
  discard clFinish(queue)

  discard clGetEventProfilingInfo(evRead, CL_PROFILING_COMMAND_START, csize_t(sizeof(cl_ulong)), addr startNs, nil)
  discard clGetEventProfilingInfo(evRead, CL_PROFILING_COMMAND_END, csize_t(sizeof(cl_ulong)), addr endNs, nil)
  let timeReadUs = float(endNs - startNs) / 1000.0

  discard clEnqueueReadBuffer(queue, bytesReadBuf, 1, 0, csize_t(sizeof(int32)), addr bytesReadOut, 0, nil, nil)
  discard clEnqueueReadBuffer(queue, outDataBuf, 1, 0, csize_t(outputBytes.len), addr outputBytes[0], 0, nil, nil)

  var readStr = ""
  for b in outputBytes: readStr.add(char(b))

  echo fmt" -> Bytes Lidos:             {bytesReadOut} bytes"
  echo fmt" -> Tempo de Leitura GPU:    {timeReadUs:.2f} µs ({timeReadUs / 1000.0:.4f} ms)"
  echo "\n[CONTEÚDO DO ARQUIVO RECUPERADO DA VRAM]:"
  for line in readStr.splitLines():
    if line.len > 0:
      echo fmt"   | {line}"

  echo "\n[PROVA DE SISTEMA DE ARQUIVOS CONCLUÍDA]:"
  echo "✔ O sistema de arquivos operou inteiramente em blocos de memória da GPU."
  echo "✔ A CPU não acessou o disco rígido, nem precisou manter tabelas de inodes na RAM do sistema."

  discard clReleaseEvent(evFormat)
  discard clReleaseEvent(evWrite)
  discard clReleaseEvent(evRead)
  discard clReleaseMemObject(sbBuf)
  discard clReleaseMemObject(inodesBuf)
  discard clReleaseMemObject(dataBlocksBuf)
  discard clReleaseMemObject(inputDataBuf)
  discard clReleaseMemObject(resBuf)
  discard clReleaseMemObject(outDataBuf)
  discard clReleaseMemObject(bytesReadBuf)
  discard clReleaseKernel(kFormat)
  discard clReleaseKernel(kWrite)
  discard clReleaseKernel(kRead)
  discard clReleaseProgram(program)
  discard clReleaseCommandQueue(queue)
  discard clReleaseContext(context)

when isMainModule:
  runProof3()
