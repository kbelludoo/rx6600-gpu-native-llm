import opencl_wrapper
import std/[streams, strformat, monotimes, times, os, math]

proc floatToHalf(f: float32): uint16 =
  let x = cast[uint32](f)
  let sign = (x shr 16) and 0x8000'u32
  let exp = ((x shr 23) and 0xFF'u32) - 127'u32 + 15'u32
  let mant = (x and 0x007FFFFF'u32) shr 13
  return uint16(sign or (exp shl 10) or mant)

proc main() =
  echo "================================================================================"
  echo "       PROVA DE CONCEITO: KERNEL DE 2 BITS (Q2_K) COM BLOCOS DE 512 BITS        "
  echo "                  GPU AMD Radeon RX 6600 (RDNA2) - OpenCL C                     "
  echo "================================================================================"

  let inDim = 2048
  let outDim = 2048
  let numElements = inDim * outDim # 4.194.304 pesos

  # Cálculo do tamanho em bytes
  let sizeFp16 = numElements * 2                          # 8.388.608 bytes
  let sizeQ8   = (numElements * 34) div 32               # 4.456.448 bytes
  let sizeQ2   = (numElements * 84) div 256              # 1.376.256 bytes

  echo fmt"[*] Comparativo de Memoria para Matriz 2048x2048 ({numElements} pesos):"
  echo fmt"    - FP16 (16 bits):       {sizeFp16} bytes ({float(sizeFp16)/(1024.0*1024.0):.2f} MB)"
  echo fmt"    - Q8_0 (8 bits):        {sizeQ8} bytes ({float(sizeQ8)/(1024.0*1024.0):.2f} MB)"
  echo fmt"    - Q2_K (2 bits / 512b): {sizeQ2} bytes ({float(sizeQ2)/(1024.0*1024.0):.2f} MB)"
  echo fmt"    -> REDUCAO DE TAMANHO:  {float(sizeFp16) / float(sizeQ2):.2f}x menor que FP16!"
  echo fmt"    -> REDUCAO SOBRE Q8_0:  {float(sizeQ8) / float(sizeQ2):.2f}x menor que Q8_0!"

  # Gera blocos sintetizados Q2_K
  var rawQ2 = newSeq[uint8](sizeQ2)
  let blocksPerRow = inDim div 256 # 8 blocos de 256
  let rowStride = blocksPerRow * 84

  for r in 0 ..< outDim:
    for b in 0 ..< blocksPerRow:
      let bOffset = r * rowStride + b * 84
      # Scales (16 bytes)
      for sb in 0 ..< 16:
        rawQ2[bOffset + sb] = 0x24'u8 # scale = 4, min = 2
      # 512 BITS de pesos (64 bytes = 256 pesos de 2 bits)
      for k in 0 ..< 64:
        rawQ2[bOffset + 16 + k] = 0b10011100'u8 # pesos: 0, 3, 1, 2
      # d e dmin (fp16)
      let dHalf = floatToHalf(0.125f)
      let dminHalf = floatToHalf(0.05f)
      rawQ2[bOffset + 80] = uint8(dHalf and 0xFF)
      rawQ2[bOffset + 81] = uint8(dHalf shr 8)
      rawQ2[bOffset + 82] = uint8(dminHalf and 0xFF)
      rawQ2[bOffset + 83] = uint8(dminHalf shr 8)

  var x = newSeq[float32](inDim)
  for i in 0 ..< inDim: x[i] = 1.0f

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

  echo "\n[*] Compilando Kernel OpenCL de 2 Bits (kernels/q2_k_engine.cl)..."
  let clSource = readFile("kernels/q2_k_engine.cl")
  var cSrc = clSource.cstring
  var srcLen = csize_t(clSource.len)
  var program = clCreateProgramWithSource(context, 1, cast[cstringArray](addr cSrc), addr srcLen, addr err)
  let buildStatus = clBuildProgram(program, 1, addr device, nil, nil, nil)
  if buildStatus != CL_SUCCESS:
    var logLen: csize_t = 0
    discard clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, 0, nil, addr logLen)
    var log = newString(int(logLen))
    discard clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, logLen, addr log[0], nil)
    echo "[!] Erro na compilacao:\n", log
    quit(1)

  var kernel = clCreateKernel(program, "k_matmul_q2_k", addr err)
  echo "[+] Kernel Q2_K compilado com sucesso!"

  var wBuf = clCreateBuffer(context, CL_MEM_READ_ONLY or CL_MEM_COPY_HOST_PTR, csize_t(rawQ2.len), addr rawQ2[0], addr err)
  var xBuf = clCreateBuffer(context, CL_MEM_READ_ONLY or CL_MEM_COPY_HOST_PTR, csize_t(inDim * sizeof(float32)), addr x[0], addr err)
  var yBuf = clCreateBuffer(context, CL_MEM_WRITE_ONLY, csize_t(outDim * sizeof(float32)), nil, addr err)

  var offArg: uint64 = 0
  var outDimArg: int32 = int32(outDim)
  var inDimArg: int32 = int32(inDim)

  discard clSetKernelArg(kernel, 0, csize_t(sizeof(cl_mem)), addr yBuf)
  discard clSetKernelArg(kernel, 1, csize_t(sizeof(cl_mem)), addr xBuf)
  discard clSetKernelArg(kernel, 2, csize_t(sizeof(cl_mem)), addr wBuf)
  discard clSetKernelArg(kernel, 3, csize_t(sizeof(uint64)), addr offArg)
  discard clSetKernelArg(kernel, 4, csize_t(sizeof(int32)), addr outDimArg)
  discard clSetKernelArg(kernel, 5, csize_t(sizeof(int32)), addr inDimArg)

  var gSize: csize_t = csize_t(outDim)
  var ev: cl_event

  # Warmup
  discard clEnqueueNDRangeKernel(queue, kernel, 1, nil, addr gSize, nil, 0, nil, nil)
  discard clFinish(queue)

  # Medição precisa
  discard clEnqueueNDRangeKernel(queue, kernel, 1, nil, addr gSize, nil, 0, nil, addr ev)
  discard clFinish(queue)

  var startNs, endNs: cl_ulong
  discard clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_START, csize_t(sizeof(cl_ulong)), addr startNs, nil)
  discard clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_END, csize_t(sizeof(cl_ulong)), addr endNs, nil)
  let timeUs = float(endNs - startNs) / 1000.0

  var y = newSeq[float32](outDim)
  discard clEnqueueReadBuffer(queue, yBuf, 1, 0, csize_t(outDim * sizeof(float32)), addr y[0], 0, nil, nil)

  echo "\n================================================================================"
  echo "                        RESULTADOS DA EXECUÇÃO NA GPU                           "
  echo "================================================================================"
  echo fmt"[+] Multiplicação 2048x2048 com 2 BITS (512-bit vector) concluída!"
  echo fmt"[+] Tempo de execução na RX 6600: {timeUs:.2f} microssegundos ({timeUs / 1000.0:.4f} ms)"
  echo fmt"[+] Primeiros valores de saída: y[0]={y[0]:.4f}, y[1]={y[1]:.4f}, y[2]={y[2]:.4f}"
  echo ""
  echo fmt"[+] VRAM necessária para um modelo de 8 Bilhões (ex: LLaMA-3.1-8B) em Q2_K:"
  echo fmt"    - Em 16 bits normais: 16,0 GB (Não cabe)"
  echo fmt"    - Em 8 bits:          8,5 GB (Estoura)"
  echo fmt"    - Em 2 bits (Q2_K):   2,62 GB (CABE COM 5,3 GB DE SOBRA NA SUA PLACA!)"
  echo "================================================================================"

main()
