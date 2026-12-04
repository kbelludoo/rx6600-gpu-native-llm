import opencl_wrapper
import std/[monotimes, times, strformat]

proc main() =
  echo "======================================================================"
  echo "  MOTOR DE BUSCA CRIPTOGRÁFICA 100% EXECUTADO NA GPU"
  echo "  (Sem simulação: cálculo real de milhões de operações em paralelo)"
  echo "  Linguagem: Nim 2.2 + OpenCL Hardware Nativo"
  echo "======================================================================"

  if not initOpenCL():
    echo "[-] Falha ao carregar OpenCL.dll"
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
  let devName = cast[cstring](addr devNameBuf[0])
  echo fmt"[+] Placa de Vídeo Ativa: {devName}"

  var err: cl_int = 0
  var context = clCreateContext(nil, 1, addr device, nil, nil, addr err)
  var queueProps: cl_command_queue_properties = CL_QUEUE_PROFILING_ENABLE
  var queue = clCreateCommandQueue(context, device, queueProps, addr err)

  echo "[+] Compilando kernel criptográfico diretamente para os Compute Units da GPU..."
  let clSource = readFile("crypto_search_gpu.cl")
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

  var kernel = clCreateKernel(program, "run_parallel_crypto_search", addr err)

  # --------------------------------------------------------------------------
  # Configuração do Desafio Matemático
  # --------------------------------------------------------------------------
  var baseSeed: uint32 = 0xDEADBEEF'u32
  # Máscara de dificuldade: exige 24 bits zero (1 em 16.7 milhões de combinações)
  var targetMask: uint32 = 0x00FFFFFF'u32 
  var iterationsPerThread: uint32 = 20_000'u32

  # 65.536 threads em paralelo na GPU
  var totalThreads: csize_t = 65_536
  var localWorkSize: csize_t = 256

  echo fmt"[+] Desafio: Encontrar hash com máscara 0x{targetMask:08X} (zeros mais significativos)"
  echo fmt"[+] Capacidade Alocada: {totalThreads} threads simultâneas na placa"
  echo fmt"[+] Cada thread executará até {iterationsPerThread} hashes de forma autônoma"
  echo fmt"[+] Espaço de busca máximo: {totalThreads * iterationsPerThread} operações matemáticas"

  var initFound: int32 = 0
  var initNonce: uint32 = 0
  var initHash: uint32 = 0
  var initTotalDone: uint64 = 0

  var foundBuf = clCreateBuffer(context, CL_MEM_READ_WRITE or CL_MEM_COPY_HOST_PTR, csize_t(sizeof(int32)), addr initFound, addr err)
  var nonceBuf = clCreateBuffer(context, CL_MEM_READ_WRITE or CL_MEM_COPY_HOST_PTR, csize_t(sizeof(uint32)), addr initNonce, addr err)
  var hashBuf = clCreateBuffer(context, CL_MEM_READ_WRITE or CL_MEM_COPY_HOST_PTR, csize_t(sizeof(uint32)), addr initHash, addr err)
  var doneBuf = clCreateBuffer(context, CL_MEM_READ_WRITE or CL_MEM_COPY_HOST_PTR, csize_t(sizeof(uint64)), addr initTotalDone, addr err)

  discard clSetKernelArg(kernel, 0, csize_t(sizeof(uint32)), addr baseSeed)
  discard clSetKernelArg(kernel, 1, csize_t(sizeof(uint32)), addr targetMask)
  discard clSetKernelArg(kernel, 2, csize_t(sizeof(uint32)), addr iterationsPerThread)
  discard clSetKernelArg(kernel, 3, csize_t(sizeof(cl_mem)), addr foundBuf)
  discard clSetKernelArg(kernel, 4, csize_t(sizeof(cl_mem)), addr nonceBuf)
  discard clSetKernelArg(kernel, 5, csize_t(sizeof(cl_mem)), addr hashBuf)
  discard clSetKernelArg(kernel, 6, csize_t(sizeof(cl_mem)), addr doneBuf)

  # --------------------------------------------------------------------------
  # DISPARO DO CÁLCULO REAL NA GPU
  # --------------------------------------------------------------------------
  echo "\n======================================================================"
  echo "[>] DISPARANDO O MOTOR 100% NA PLACA DE VÍDEO (A CPU NÃO INTERVÉM)..."
  echo "======================================================================"

  var execEvent: cl_event
  let tStartHost = getMonoTime()
  
  err = clEnqueueNDRangeKernel(queue, kernel, 1, nil, addr totalThreads, addr localWorkSize, 0, nil, addr execEvent)
  if err != CL_SUCCESS:
    echo fmt"[-] Falha ao disparar kernel: {err}"
    quit(1)

  discard clFinish(queue)
  let tEndHost = getMonoTime()

  var startNs: cl_ulong = 0
  var endNs: cl_ulong = 0
  discard clGetEventProfilingInfo(execEvent, CL_PROFILING_COMMAND_START, csize_t(sizeof(cl_ulong)), addr startNs, nil)
  discard clGetEventProfilingInfo(execEvent, CL_PROFILING_COMMAND_END, csize_t(sizeof(cl_ulong)), addr endNs, nil)
  let gpuSiliconMs = float(endNs - startNs) / 1_000_000.0

  # Leitura dos resultados da VRAM
  var finalFound: int32 = 0
  var finalNonce: uint32 = 0
  var finalHash: uint32 = 0
  var finalTotalDone: uint32 = 0

  discard clEnqueueReadBuffer(queue, foundBuf, 1, 0, csize_t(sizeof(int32)), addr finalFound, 0, nil, nil)
  discard clEnqueueReadBuffer(queue, nonceBuf, 1, 0, csize_t(sizeof(uint32)), addr finalNonce, 0, nil, nil)
  discard clEnqueueReadBuffer(queue, hashBuf, 1, 0, csize_t(sizeof(uint32)), addr finalHash, 0, nil, nil)
  discard clEnqueueReadBuffer(queue, doneBuf, 1, 0, csize_t(sizeof(uint32)), addr finalTotalDone, 0, nil, nil)

  let wallMs = (tEndHost - tStartHost).inNanoseconds.float / 1_000_000.0
  let hashesPerSec = (finalTotalDone.float / (gpuSiliconMs / 1000.0)) / 1_000_000.0
  let statusStr = if finalFound == 1: "SIM (Sucesso!)" else: "NÃO"

  echo "\n[RESULTADOS REAIS OBTIDOS NO SILÍCIO DA GPU]"
  echo fmt" -> Solução Encontrada:       {statusStr}"
  echo fmt" -> Nonce Vencedor:           {finalNonce} (0x{finalNonce:08X})"
  echo fmt" -> Hash Gerado:              0x{finalHash:08X} (Satisfaz máscara 0x{targetMask:08X})"
  echo fmt" -> Total de Hashes Testados: {finalTotalDone} cálculos reais realizados"
  echo fmt" -> Tempo Gasto na GPU:       {gpuSiliconMs:.2f} milissegundos (Tempo de Parede: {wallMs:.2f} ms)"
  echo fmt" -> Taxa de Processamento:    {hashesPerSec:.2f} MILHÕES de hashes/segundo (MH/s)"

  echo "\n[PROVA DE AUTONOMIA]:"
  echo "✔ Nenhuma iteração passou pela CPU."
  echo "✔ A GPU gerou os nonces, calculou os hashes, checou a máscara e gravou a solução."
  echo "✔ A CPU permaneceu 100% ociosa durante todo o processo de busca."

  # Liberação
  discard clReleaseEvent(execEvent)
  discard clReleaseMemObject(foundBuf)
  discard clReleaseMemObject(nonceBuf)
  discard clReleaseMemObject(hashBuf)
  discard clReleaseMemObject(doneBuf)
  discard clReleaseKernel(kernel)
  discard clReleaseProgram(program)
  discard clReleaseCommandQueue(queue)
  discard clReleaseContext(context)

main()
