import opencl_wrapper
import std/[strformat, strutils, monotimes, times]

type
  GpuLlmRuntime* = ref object
    context*: cl_context
    queue*: cl_command_queue
    device*: cl_device_id
    program*: cl_program
    kernel*: cl_kernel
    deviceName*: string
    # Buffers na VRAM
    bufEmbd*: cl_mem
    bufNorm*: cl_mem
    bufHead*: cl_mem
    bufQkv*: cl_mem
    bufOut*: cl_mem
    bufUp*: cl_mem
    bufDown*: cl_mem
    bufKvCache*: cl_mem
    bufPrompt*: cl_mem
    bufOutput*: cl_mem
    bufGenCount*: cl_mem

proc newGpuLlmRuntime*(kernelPath: string): GpuLlmRuntime =
  new(result)

  if not initOpenCL():
    raise newException(IOError, "Nao foi possivel carregar OpenCL.dll no sistema")

  var platform: cl_platform_id
  var numPlatforms: cl_uint
  var err = clGetPlatformIDs(1, addr platform, addr numPlatforms)
  if err != 0 or numPlatforms == 0:
    raise newException(IOError, "Nenhuma plataforma OpenCL encontrada")

  var numDevices: cl_uint
  err = clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, 1, addr result.device, addr numDevices)
  if err != 0 or numDevices == 0:
    raise newException(IOError, "Nenhuma placa de video GPU encontrada")

  var devNameBuf = newSeq[char](256)
  var nameLen: csize_t = 0
  discard clGetDeviceInfo(result.device, CL_DEVICE_NAME, 256, addr devNameBuf[0], addr nameLen)
  result.deviceName = $cast[cstring](addr devNameBuf[0])

  result.context = clCreateContext(nil, 1, addr result.device, nil, nil, addr err)
  if err != 0: raise newException(IOError, fmt"Erro ao criar contexto: {err}")

  var queueProps: cl_command_queue_properties = CL_QUEUE_PROFILING_ENABLE
  result.queue = clCreateCommandQueue(result.context, result.device, queueProps, addr err)
  if err != 0: raise newException(IOError, fmt"Erro ao criar fila de comandos: {err}")

  # Compila o Megakernel
  let clSource = readFile(kernelPath)
  var cSrc = clSource.cstring
  var srcLen = csize_t(clSource.len)
  result.program = clCreateProgramWithSource(result.context, 1, cast[cstringArray](addr cSrc), addr srcLen, addr err)
  err = clBuildProgram(result.program, 1, addr result.device, nil, nil, nil)
  if err != 0:
    var logBuf = newSeq[char](8192)
    var logLen: csize_t = 0
    discard clGetProgramBuildInfo(result.program, result.device, CL_PROGRAM_BUILD_LOG, 8192, addr logBuf[0], addr logLen)
    raise newException(ValueError, fmt"Erro de compilacao OpenCL:\n{cast[cstring](addr logBuf[0])}")

  result.kernel = clCreateKernel(result.program, "run_autonomous_gpu_llm", addr err)
  if err != 0: raise newException(IOError, fmt"Erro ao instanciar kernel: {err}")

proc uploadWeightsToVram*(
  rt: GpuLlmRuntime,
  embd, norm, head, qkv, outW, up, down: seq[float32],
  maxContext: int = 64,
  embedDim: int = 64
) =
  var err: cl_int

  rt.bufEmbd = clCreateBuffer(rt.context, CL_MEM_READ_ONLY or CL_MEM_COPY_HOST_PTR, csize_t(embd.len * sizeof(float32)), cast[pointer](addr embd[0]), addr err)
  rt.bufNorm = clCreateBuffer(rt.context, CL_MEM_READ_ONLY or CL_MEM_COPY_HOST_PTR, csize_t(norm.len * sizeof(float32)), cast[pointer](addr norm[0]), addr err)
  rt.bufHead = clCreateBuffer(rt.context, CL_MEM_READ_ONLY or CL_MEM_COPY_HOST_PTR, csize_t(head.len * sizeof(float32)), cast[pointer](addr head[0]), addr err)
  rt.bufQkv  = clCreateBuffer(rt.context, CL_MEM_READ_ONLY or CL_MEM_COPY_HOST_PTR, csize_t(qkv.len * sizeof(float32)), cast[pointer](addr qkv[0]), addr err)
  rt.bufOut  = clCreateBuffer(rt.context, CL_MEM_READ_ONLY or CL_MEM_COPY_HOST_PTR, csize_t(outW.len * sizeof(float32)), cast[pointer](addr outW[0]), addr err)
  rt.bufUp   = clCreateBuffer(rt.context, CL_MEM_READ_ONLY or CL_MEM_COPY_HOST_PTR, csize_t(up.len * sizeof(float32)), cast[pointer](addr up[0]), addr err)
  rt.bufDown = clCreateBuffer(rt.context, CL_MEM_READ_ONLY or CL_MEM_COPY_HOST_PTR, csize_t(down.len * sizeof(float32)), cast[pointer](addr down[0]), addr err)

  # Aloca KV-Cache de alta velocidade na VRAM (chaves e valores de posições passadas)
  let kvCacheSize = 2 * maxContext * embedDim * sizeof(float32)
  rt.bufKvCache = clCreateBuffer(rt.context, CL_MEM_READ_WRITE, csize_t(kvCacheSize), nil, addr err)

  # Buffers de I/O na VRAM
  rt.bufPrompt = clCreateBuffer(rt.context, CL_MEM_READ_WRITE, csize_t(maxContext * sizeof(int32)), nil, addr err)
  rt.bufOutput = clCreateBuffer(rt.context, CL_MEM_READ_WRITE, csize_t(maxContext * sizeof(int32)), nil, addr err)
  rt.bufGenCount = clCreateBuffer(rt.context, CL_MEM_READ_WRITE, csize_t(sizeof(int32)), nil, addr err)

proc generateAutonomous*(
  rt: GpuLlmRuntime,
  promptTokens: seq[int32],
  maxNewTokens: int = 16,
  temperature: float32 = 0.7f
): tuple[outputTokens: seq[int32], gpuTimeMs: float64, tokensPerSec: float64] =
  var pLen = int32(promptTokens.len)
  var maxTokensArg = int32(maxNewTokens)
  var tempArg = temperature

  # Escreve prompt na VRAM
  discard clEnqueueWriteBuffer(rt.queue, rt.bufPrompt, 1, 0, csize_t(pLen * sizeof(int32)), cast[pointer](addr promptTokens[0]), 0, nil, nil)

  # Configura argumentos do Megakernel
  discard clSetKernelArg(rt.kernel, 0, csize_t(sizeof(cl_mem)), addr rt.bufEmbd)
  discard clSetKernelArg(rt.kernel, 1, csize_t(sizeof(cl_mem)), addr rt.bufNorm)
  discard clSetKernelArg(rt.kernel, 2, csize_t(sizeof(cl_mem)), addr rt.bufHead)
  discard clSetKernelArg(rt.kernel, 3, csize_t(sizeof(cl_mem)), addr rt.bufQkv)
  discard clSetKernelArg(rt.kernel, 4, csize_t(sizeof(cl_mem)), addr rt.bufOut)
  discard clSetKernelArg(rt.kernel, 5, csize_t(sizeof(cl_mem)), addr rt.bufUp)
  discard clSetKernelArg(rt.kernel, 6, csize_t(sizeof(cl_mem)), addr rt.bufDown)
  discard clSetKernelArg(rt.kernel, 7, csize_t(sizeof(cl_mem)), addr rt.bufKvCache)
  discard clSetKernelArg(rt.kernel, 8, csize_t(sizeof(cl_mem)), addr rt.bufPrompt)
  discard clSetKernelArg(rt.kernel, 9, csize_t(sizeof(int32)), addr pLen)
  discard clSetKernelArg(rt.kernel, 10, csize_t(sizeof(int32)), addr maxTokensArg)
  discard clSetKernelArg(rt.kernel, 11, csize_t(sizeof(float32)), addr tempArg)
  discard clSetKernelArg(rt.kernel, 12, csize_t(sizeof(cl_mem)), addr rt.bufOutput)
  discard clSetKernelArg(rt.kernel, 13, csize_t(sizeof(cl_mem)), addr rt.bufGenCount)

  var gSize: csize_t = 64
  var lSize: csize_t = 64
  var ev: cl_event

  # =========================================================================
  # DISPARO DO MEGAKERNEL: A CPU ENTREGA O CONTROLE E ENTRA EM ESPERA PASSIVA
  # =========================================================================
  let err = clEnqueueNDRangeKernel(rt.queue, rt.kernel, 1, nil, addr gSize, addr lSize, 0, nil, addr ev)
  if err != 0: raise newException(IOError, fmt"Erro ao disparar kernel: {err}")

  discard clFinish(rt.queue)

  var startNs, endNs: cl_ulong
  discard clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_START, csize_t(sizeof(cl_ulong)), addr startNs, nil)
  discard clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_END, csize_t(sizeof(cl_ulong)), addr endNs, nil)
  result.gpuTimeMs = float64(endNs - startNs) / 1_000_000.0

  # Recupera quantos tokens a GPU gerou sozinha
  var actualGenCount: int32 = 0
  discard clEnqueueReadBuffer(rt.queue, rt.bufGenCount, 1, 0, csize_t(sizeof(int32)), addr actualGenCount, 0, nil, nil)

  let totalLen = int(pLen) + int(actualGenCount)
  result.outputTokens = newSeq[int32](totalLen)
  discard clEnqueueReadBuffer(rt.queue, rt.bufOutput, 1, 0, csize_t(totalLen * sizeof(int32)), addr result.outputTokens[0], 0, nil, nil)

  let seconds = result.gpuTimeMs / 1000.0
  result.tokensPerSec = if seconds > 0.0: float64(actualGenCount) / seconds else: 0.0

  discard clReleaseEvent(ev)
