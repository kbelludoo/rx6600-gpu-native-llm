import opencl_wrapper
import std/[streams, strformat, monotimes, times, os, math, random]

proc main() =
  randomize(1234)
  echo "================================================================================"
  echo "       BENCHMARK DE HARDWARE: 1-BIT vs 2-BITS vs 4-BITS vs 8-BITS EM 64 BITS    "
  echo "                 Executado na GPU AMD Radeon RX 6600 (RDNA2)                    "
  echo "================================================================================"

  let inDim = 2048
  let outDim = 2048
  let numWeights = inDim * outDim # 4.194.304 pesos

  # Tamanhos em memória (dados + escalas)
  let bytes1b = (numWeights div 64) * 8 + (numWeights div 64) * 4 # 0.75 MB
  let bytes2b = (numWeights div 32) * 8 + (numWeights div 32) * 4 # 1.50 MB
  let bytes4b = (numWeights div 16) * 8 + (numWeights div 16) * 4 # 3.00 MB
  let bytes8b = (numWeights div 8) * 8 + (numWeights div 8) * 4   # 6.00 MB
  let bytesFp16 = numWeights * 2                                   # 8.00 MB

  echo fmt"[*] Tamanho em Memória da Matriz 2048x2048 ({numWeights} conexões neurais):"
  echo fmt"    - 1-Bit  (64 pesos/ulong): {float(bytes1b)/(1024.0*1024.0):.2f} MB (10.7x menor que FP16)"
  echo fmt"    - 2-Bits (32 pesos/ulong): {float(bytes2b)/(1024.0*1024.0):.2f} MB (5.3x menor que FP16)"
  echo fmt"    - 4-Bits (16 pesos/ulong): {float(bytes4b)/(1024.0*1024.0):.2f} MB (2.7x menor que FP16)"
  echo fmt"    - 8-Bits (8 pesos/ulong):  {float(bytes8b)/(1024.0*1024.0):.2f} MB (1.3x menor que FP16)"
  echo fmt"    - FP16   (Original):       {float(bytesFp16)/(1024.0*1024.0):.2f} MB (Referência)"

  # Vetor de entrada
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

  echo "\n[*] Compilando Shaders OpenCL (kernels/benchmark_bits_64.cl)..."
  let clSource = readFile("kernels/benchmark_bits_64.cl")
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

  var k1 = clCreateKernel(program, "k_matmul_1bit_64", addr err)
  var k2 = clCreateKernel(program, "k_matmul_2bit_64", addr err)
  var k4 = clCreateKernel(program, "k_matmul_4bit_64", addr err)
  var k8 = clCreateKernel(program, "k_matmul_8bit_64", addr err)

  var bX = clCreateBuffer(context, CL_MEM_READ_ONLY or CL_MEM_COPY_HOST_PTR, csize_t(inDim * sizeof(float32)), addr x[0], addr err)
  var bY = clCreateBuffer(context, CL_MEM_WRITE_ONLY, csize_t(outDim * sizeof(float32)), nil, addr err)

  var outDimArg: int32 = int32(outDim)
  var inDimArg: int32 = int32(inDim)
  var gSize: csize_t = csize_t(outDim)

  # Função auxiliar para rodar e cronometrar um kernel
  proc benchmarkKernel(kernel: cl_kernel, numBlocks: int): float =
    var dummyBits = newSeq[uint64](numBlocks)
    var dummyScales = newSeq[float32](numBlocks)
    for i in 0 ..< numBlocks:
      dummyBits[i] = uint64(rand(high(int32)))
      dummyScales[i] = 0.05f

    var bBits = clCreateBuffer(context, CL_MEM_READ_ONLY or CL_MEM_COPY_HOST_PTR, csize_t(numBlocks * 8), addr dummyBits[0], addr err)
    var bScales = clCreateBuffer(context, CL_MEM_READ_ONLY or CL_MEM_COPY_HOST_PTR, csize_t(numBlocks * 4), addr dummyScales[0], addr err)

    discard clSetKernelArg(kernel, 0, csize_t(sizeof(cl_mem)), addr bY)
    discard clSetKernelArg(kernel, 1, csize_t(sizeof(cl_mem)), addr bX)
    discard clSetKernelArg(kernel, 2, csize_t(sizeof(cl_mem)), addr bBits)
    discard clSetKernelArg(kernel, 3, csize_t(sizeof(cl_mem)), addr bScales)
    discard clSetKernelArg(kernel, 4, csize_t(sizeof(int32)), addr outDimArg)
    discard clSetKernelArg(kernel, 5, csize_t(sizeof(int32)), addr inDimArg)

    var ev: cl_event
    # Warmup
    discard clEnqueueNDRangeKernel(queue, kernel, 1, nil, addr gSize, nil, 0, nil, nil)
    discard clFinish(queue)

    # Medição de 5 execuções médias
    var totalNs: uint64 = 0
    for iter in 0 ..< 5:
      discard clEnqueueNDRangeKernel(queue, kernel, 1, nil, addr gSize, nil, 0, nil, addr ev)
      discard clFinish(queue)
      var s, e: cl_ulong
      discard clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_START, csize_t(sizeof(cl_ulong)), addr s, nil)
      discard clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_END, csize_t(sizeof(cl_ulong)), addr e, nil)
      totalNs += (e - s)

    discard clReleaseMemObject(bBits)
    discard clReleaseMemObject(bScales)
    return float(totalNs div 5'u64) / 1000.0 # Em microssegundos

  echo "\n[*] Executando Testes de Velocidade Real na AMD RX 6600..."
  let time1b = benchmarkKernel(k1, numWeights div 64)
  let time2b = benchmarkKernel(k2, numWeights div 32)
  let time4b = benchmarkKernel(k4, numWeights div 16)
  let time8b = benchmarkKernel(k8, numWeights div 8)

  echo "\n================================================================================"
  echo "                        RESULTADOS REAIS MEDIDOS NA GPU                         "
  echo "================================================================================"
  echo fmt" Formato    | VRAM (MB) | Tempo na GPU (µs) | Largura de Banda Efetiva"
  echo fmt" :--------- | :-------- | :---------------- | :-----------------------"
  echo fmt" 1-Bit 64b  | 0.75 MB   | {time1b:6.2f} µs ({time1b/1000.0:.4f} ms) | {float(bytes1b)/(time1b*1e-6*1e9):.1f} GB/s"
  echo fmt" 2-Bits 64b | 1.50 MB   | {time2b:6.2f} µs ({time2b/1000.0:.4f} ms) | {float(bytes2b)/(time2b*1e-6*1e9):.1f} GB/s"
  echo fmt" 4-Bits 64b | 3.00 MB   | {time4b:6.2f} µs ({time4b/1000.0:.4f} ms) | {float(bytes4b)/(time4b*1e-6*1e9):.1f} GB/s"
  echo fmt" 8-Bits 64b | 6.00 MB   | {time8b:6.2f} µs ({time8b/1000.0:.4f} ms) | {float(bytes8b)/(time8b*1e-6*1e9):.1f} GB/s"
  echo "================================================================================"

main()
