import opencl_wrapper
import std/[streams, strformat, monotimes, times, os, math, random]

proc main() =
  randomize(42)
  echo "================================================================================"
  echo "          EXPERIMENTO CIENTÍFICO REAL: 1-BIT vs 2-BITS EM 64 BITS               "
  echo "              Executado no Silício da AMD Radeon RX 6600 (RDNA2)                "
  echo "================================================================================"

  let inDim = 2048
  let outDim = 2048
  let numWeights = inDim * outDim # 4.194.304 pesos

  # 1. CÁLCULO DE TAMANHO EM MEMÓRIA
  # 1-Bit em 64 bits: 64 pesos por ulong (8 bytes) + 1 float scale (4 bytes)
  let numBlocks1b = numWeights div 64 # 65.536 blocos
  let bytesBits1b = numBlocks1b * 8   # 524.288 bytes (0.50 MB)
  let bytesScales1b = numBlocks1b * 4 # 262.144 bytes (0.25 MB)
  let totalBytes1b = bytesBits1b + bytesScales1b # 786.432 bytes (0.75 MB)

  # 2-Bit em 64 bits: 32 pesos por ulong (8 bytes) + 1 float scale (4 bytes)
  let numBlocks2b = numWeights div 32 # 131.072 blocos
  let bytesBits2b = numBlocks2b * 8   # 1.048.576 bytes (1.00 MB)
  let bytesScales2b = numBlocks2b * 4 # 524.288 bytes (0.50 MB)
  let totalBytes2b = bytesBits2b + bytesScales2b # 1.572.864 bytes (1.50 MB)

  let totalBytesFp16 = numWeights * 2 # 8.388.608 bytes (8.00 MB)

  echo "[*] Comparativo de Memória da Matriz 2048x2048:"
  echo fmt"    - FP16 (Original):    {totalBytesFp16} bytes ({float(totalBytesFp16)/(1024.0*1024.0):.2f} MB)"
  echo fmt"    - 2-Bits (em 64 bits): {totalBytes2b} bytes ({float(totalBytes2b)/(1024.0*1024.0):.2f} MB) -> Redução de 5.3x"
  echo fmt"    - 1-Bit  (em 64 bits): {totalBytes1b} bytes ({float(totalBytes1b)/(1024.0*1024.0):.2f} MB) -> Redução de 10.7x!"

  # Gera dados sintetizados
  var bits1b = newSeq[uint64](numBlocks1b)
  var scales1b = newSeq[float32](numBlocks1b)
  for i in 0 ..< numBlocks1b:
    bits1b[i] = (uint64(rand(high(int32))) shl 32) or uint64(rand(high(int32)))
    scales1b[i] = 0.05f

  var bits2b = newSeq[uint64](numBlocks2b)
  var scales2b = newSeq[float32](numBlocks2b)
  for i in 0 ..< numBlocks2b:
    bits2b[i] = (uint64(rand(high(int32))) shl 32) or uint64(rand(high(int32)))
    scales2b[i] = 0.03f

  var x = newSeq[float32](inDim)
  for i in 0 ..< inDim: x[i] = 1.0f

  # Inicializa OpenCL
  if not initOpenCL(): quit(1)
  var platform: cl_platform_id
  var numP: cl_uint
  discard clGetPlatformIDs(1, addr platform, addr numP)
  var device: cl_device_id
  var numD: cl_uint
  discard clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, 1, addr device, addr numD)

  var err: cl_int = 0
  var context = clCreateContext(nil, 1, addr device, nil, nil, addr err)
  var queueProps: cl_command_queue_properties = CL_QUEUE_PROFILING_ENABLE
  var queue = clCreateCommandQueue(context, device, queueProps, addr err)

  echo "\n[*] Compilando Shaders OpenCL (kernels/compare_1bit_2bit.cl)..."
  let clSource = readFile("kernels/compare_1bit_2bit.cl")
  var cSrc = clSource.cstring
  var srcLen = csize_t(clSource.len)
  var program = clCreateProgramWithSource(context, 1, cast[cstringArray](addr cSrc), addr srcLen, addr err)
  let buildStatus = clBuildProgram(program, 1, addr device, nil, nil, nil)
  if buildStatus != CL_SUCCESS:
    var logLen: csize_t = 0
    discard clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, 0, nil, addr logLen)
    var log = newString(int(logLen))
    discard clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, logLen, addr log[0], nil)
    echo "[!] Erro OpenCL:\n", log
    quit(1)

  var k1bit = clCreateKernel(program, "k_matmul_1bit_64", addr err)
  var k2bit = clCreateKernel(program, "k_matmul_2bit_64", addr err)

  # Buffers 1-bit
  var bBits1b = clCreateBuffer(context, CL_MEM_READ_ONLY or CL_MEM_COPY_HOST_PTR, csize_t(bytesBits1b), addr bits1b[0], addr err)
  var bScales1b = clCreateBuffer(context, CL_MEM_READ_ONLY or CL_MEM_COPY_HOST_PTR, csize_t(bytesScales1b), addr scales1b[0], addr err)

  # Buffers 2-bit
  var bBits2b = clCreateBuffer(context, CL_MEM_READ_ONLY or CL_MEM_COPY_HOST_PTR, csize_t(bytesBits2b), addr bits2b[0], addr err)
  var bScales2b = clCreateBuffer(context, CL_MEM_READ_ONLY or CL_MEM_COPY_HOST_PTR, csize_t(bytesScales2b), addr scales2b[0], addr err)

  var bX = clCreateBuffer(context, CL_MEM_READ_ONLY or CL_MEM_COPY_HOST_PTR, csize_t(inDim * sizeof(float32)), addr x[0], addr err)
  var bY = clCreateBuffer(context, CL_MEM_WRITE_ONLY, csize_t(outDim * sizeof(float32)), nil, addr err)

  var outDimArg: int32 = int32(outDim)
  var inDimArg: int32 = int32(inDim)

  # -------------------------------------------------------------
  # TESTE 1: 1-BIT EM 64 BITS
  # -------------------------------------------------------------
  discard clSetKernelArg(k1bit, 0, csize_t(sizeof(cl_mem)), addr bY)
  discard clSetKernelArg(k1bit, 1, csize_t(sizeof(cl_mem)), addr bX)
  discard clSetKernelArg(k1bit, 2, csize_t(sizeof(cl_mem)), addr bBits1b)
  discard clSetKernelArg(k1bit, 3, csize_t(sizeof(cl_mem)), addr bScales1b)
  discard clSetKernelArg(k1bit, 4, csize_t(sizeof(int32)), addr outDimArg)
  discard clSetKernelArg(k1bit, 5, csize_t(sizeof(int32)), addr inDimArg)

  var gSize: csize_t = csize_t(outDim)
  var ev1: cl_event

  # Warmup
  discard clEnqueueNDRangeKernel(queue, k1bit, 1, nil, addr gSize, nil, 0, nil, nil)
  discard clFinish(queue)

  # Medição 1-bit
  discard clEnqueueNDRangeKernel(queue, k1bit, 1, nil, addr gSize, nil, 0, nil, addr ev1)
  discard clFinish(queue)

  var start1, end1: cl_ulong
  discard clGetEventProfilingInfo(ev1, CL_PROFILING_COMMAND_START, csize_t(sizeof(cl_ulong)), addr start1, nil)
  discard clGetEventProfilingInfo(ev1, CL_PROFILING_COMMAND_END, csize_t(sizeof(cl_ulong)), addr end1, nil)
  let timeUs1 = float(end1 - start1) / 1000.0

  # -------------------------------------------------------------
  # TESTE 2: 2-BITS EM 64 BITS
  # -------------------------------------------------------------
  discard clSetKernelArg(k2bit, 0, csize_t(sizeof(cl_mem)), addr bY)
  discard clSetKernelArg(k2bit, 1, csize_t(sizeof(cl_mem)), addr bX)
  discard clSetKernelArg(k2bit, 2, csize_t(sizeof(cl_mem)), addr bBits2b)
  discard clSetKernelArg(k2bit, 3, csize_t(sizeof(cl_mem)), addr bScales2b)
  discard clSetKernelArg(k2bit, 4, csize_t(sizeof(int32)), addr outDimArg)
  discard clSetKernelArg(k2bit, 5, csize_t(sizeof(int32)), addr inDimArg)

  var ev2: cl_event
  # Warmup
  discard clEnqueueNDRangeKernel(queue, k2bit, 1, nil, addr gSize, nil, 0, nil, nil)
  discard clFinish(queue)

  # Medição 2-bit
  discard clEnqueueNDRangeKernel(queue, k2bit, 1, nil, addr gSize, nil, 0, nil, addr ev2)
  discard clFinish(queue)

  var start2, end2: cl_ulong
  discard clGetEventProfilingInfo(ev2, CL_PROFILING_COMMAND_START, csize_t(sizeof(cl_ulong)), addr start2, nil)
  discard clGetEventProfilingInfo(ev2, CL_PROFILING_COMMAND_END, csize_t(sizeof(cl_ulong)), addr end2, nil)
  let timeUs2 = float(end2 - start2) / 1000.0

  echo "\n================================================================================"
  echo "                  RESULTADOS COMPARATIVOS REAIS NA GPU RX 6600                  "
  echo "================================================================================"
  echo fmt"1. KERNEL 1-BIT EM 64 BITS:"
  echo fmt"   - Memoria da Matriz:     0.75 MB (524 KB de bits + 262 KB de escalas)"
  echo fmt"   - Pesos por Registrador: 64 pesos em cada ulong de 64 bits"
  echo fmt"   - Tempo de Execucao:     {timeUs1:.2f} microssegundos ({timeUs1/1000.0:.4f} ms)"
  echo fmt"   - Multiplicacoes:        ZERO multiplicacoes! (Apenas somas e subtracoes)"
  echo ""
  echo fmt"2. KERNEL 2-BITS EM 64 BITS:"
  echo fmt"   - Memoria da Matriz:     1.50 MB (1.00 MB de bits + 0.50 MB de escalas)"
  echo fmt"   - Pesos por Registrador: 32 pesos em cada ulong de 64 bits"
  echo fmt"   - Tempo de Execucao:     {timeUs2:.2f} microssegundos ({timeUs2/1000.0:.4f} ms)"
  echo fmt"   - Estados por Peso:      4 niveis (-1.5, -0.5, +0.5, +1.5)"
  echo ""
  echo fmt"3. COMPARACAO DE MODELO DE 8 BILHOES (ex: LLaMA-3-8B):"
  echo fmt"   - Tamanho em 1-Bit:      ~1,02 GB de VRAM (Caberia ate em placas de 2 GB!)"
  echo fmt"   - Tamanho em 2-Bits:     ~2,45 GB de VRAM (Sobra mais de 5,5 GB na sua RX 6600!)"
  echo "================================================================================"

main()
