import opencl_wrapper
import std/[monotimes, times, strformat, os]

type
  GpuAutoregressiveState = object
    current_step: int32
    max_steps: int32
    current_token: int32
    eos_token: int32
    total_tokens_generated: int32

proc main() =
  echo "================================================================================"
  echo "  TESTE EXPERIMENTAL D1 & D2: LAÇO AUTOREGRESSIVO PERSISTENTE NA GPU"
  echo "  Alvo: AMD Radeon RX 6600 (28 CUs, Wave32, OpenCL)"
  echo "================================================================================"

  if not initOpenCL():
    echo "[-] Erro ao carregar driver OpenCL"
    quit(1)

  var platform: cl_platform_id
  var numP: cl_uint
  discard clGetPlatformIDs(1, addr platform, addr numP)
  var device: cl_device_id
  var numD: cl_uint
  discard clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, 1, addr device, addr numD)

  var devNameBuf = newSeq[char](256)
  var nameLen: csize_t = 0
  discard clGetDeviceInfo(device, CL_DEVICE_NAME, 256, addr devNameBuf[0], addr nameLen)
  echo fmt"[+] GPU: {cast[cstring](addr devNameBuf[0])}"

  var err: cl_int = 0
  var context = clCreateContext(nil, 1, addr device, nil, nil, addr err)
  var queue = clCreateCommandQueue(context, device, CL_QUEUE_PROFILING_ENABLE, addr err)

  echo "[+] Compilando kernel D1/D2 (kernels/tinyllama_phase_d_step.cl)..."
  let clSource = readFile("kernels/tinyllama_phase_d_step.cl")
  var cSrc = clSource.cstring
  var srcLen = csize_t(clSource.len)
  var program = clCreateProgramWithSource(context, 1, cast[cstringArray](addr cSrc), addr srcLen, addr err)
  err = clBuildProgram(program, 1, addr device, nil, nil, nil)
  if err != CL_SUCCESS:
    echo "[-] Erro de compilacao:"
    var logBuf = newSeq[char](4096)
    var logLen: csize_t = 0
    discard clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, 4096, addr logBuf[0], addr logLen)
    echo cast[cstring](addr logBuf[0])
    quit(1)

  var kernel = clCreateKernel(program, "test_d1_d2_autoregressive_loop", addr err)
  if err != CL_SUCCESS:
    echo "[-] Erro ao criar kernel: ", err
    quit(1)

  const
    NUM_GROUPS = 1
    LOCAL_SIZE = 256
    GLOBAL_SIZE = NUM_GROUPS * LOCAL_SIZE
    MAX_STEPS = 32
    VOCAB_SIZE = 32000

  var initState = GpuAutoregressiveState(
    current_step: 0,
    max_steps: MAX_STEPS,
    current_token: 1, # Token inicial <s>
    eos_token: 2,
    total_tokens_generated: 0
  )

  var bState = clCreateBuffer(context, CL_MEM_READ_WRITE or CL_MEM_COPY_HOST_PTR, csize_t(sizeof(GpuAutoregressiveState)), addr initState, addr err)
  var bHistory = clCreateBuffer(context, CL_MEM_READ_WRITE, csize_t(sizeof(int32) * (MAX_STEPS + 1)), nil, addr err)
  var bLogits = clCreateBuffer(context, CL_MEM_READ_WRITE, csize_t(sizeof(float32) * VOCAB_SIZE), nil, addr err)
  var zeroVal: int32 = 0
  var bBarrierCount = clCreateBuffer(context, CL_MEM_READ_WRITE or CL_MEM_COPY_HOST_PTR, csize_t(sizeof(int32)), addr zeroVal, addr err)
  var bBarrierPhase = clCreateBuffer(context, CL_MEM_READ_WRITE or CL_MEM_COPY_HOST_PTR, csize_t(sizeof(int32)), addr zeroVal, addr err)

  var vocabSizeI = int32(VOCAB_SIZE)
  var numGroupsI = int32(NUM_GROUPS)

  discard clSetKernelArg(kernel, 0, csize_t(sizeof(cl_mem)), addr bState)
  discard clSetKernelArg(kernel, 1, csize_t(sizeof(cl_mem)), addr bHistory)
  discard clSetKernelArg(kernel, 2, csize_t(sizeof(cl_mem)), addr bLogits)
  discard clSetKernelArg(kernel, 3, csize_t(sizeof(cl_mem)), addr bBarrierCount)
  discard clSetKernelArg(kernel, 4, csize_t(sizeof(cl_mem)), addr bBarrierPhase)
  discard clSetKernelArg(kernel, 5, csize_t(sizeof(int32)), addr vocabSizeI)
  discard clSetKernelArg(kernel, 6, csize_t(sizeof(int32)), addr numGroupsI)

  echo fmt"[+] Despachando 1 ÚNICO KERNEL para {MAX_STEPS} passos autoregressivos na GPU..."
  var gSize = csize_t(GLOBAL_SIZE)
  var lSize = csize_t(LOCAL_SIZE)
  var event: cl_event

  let t0 = getMonoTime()
  err = clEnqueueNDRangeKernel(queue, kernel, 1, nil, addr gSize, addr lSize, 0, nil, addr event)
  if err != CL_SUCCESS:
    echo "[-] Erro ao enfileirar kernel: ", err
    quit(1)

  # Aguarda a conclusão total do único dispatch
  discard clWaitForEvents(1, addr event)
  let t1 = getMonoTime()
  let elapsedMs = (t1 - t0).inMicroseconds.float / 1000.0

  var evStart, evEnd: cl_ulong
  discard clGetEventProfilingInfo(event, CL_PROFILING_COMMAND_START, csize_t(sizeof(cl_ulong)), addr evStart, nil)
  discard clGetEventProfilingInfo(event, CL_PROFILING_COMMAND_END, csize_t(sizeof(cl_ulong)), addr evEnd, nil)
  let siliconUs = (evEnd - evStart).float / 1000.0

  var finalState: GpuAutoregressiveState
  var history = newSeq[int32](MAX_STEPS + 1)
  discard clEnqueueReadBuffer(queue, bState, 1.cl_uint, 0, csize_t(sizeof(GpuAutoregressiveState)), addr finalState, 0, nil, nil)
  discard clEnqueueReadBuffer(queue, bHistory, 1.cl_uint, 0, csize_t(sizeof(int32) * (MAX_STEPS + 1)), addr history[0], 0, nil, nil)

  echo fmt"[+] SUCESSO! Concluído em 1 ÚNICO DISPATCH!"
  echo fmt"    Tempo Host: {elapsedMs:.2f} ms"
  echo fmt"    Tempo Silício GPU: {siliconUs / 1000.0:.3f} ms ({siliconUs:.1f} µs)"
  echo fmt"    Tokens gerados: {finalState.total_tokens_generated} / {MAX_STEPS}"
  echo fmt"    Velocidade efetiva de despacho: {finalState.total_tokens_generated.float / (elapsedMs / 1000.0):.1f} passos/s"
  echo "    Histórico de tokens gerados pela GPU:"
  for i in 0 .. finalState.total_tokens_generated:
    stdout.write fmt" {history[i]}"
  echo ""
  echo "--------------------------------------------------------------------------------"
  if finalState.total_tokens_generated == MAX_STEPS:
    echo "[PASS] D1 & D2 Comprovados: Laço autoregressivo e amostragem na GPU com 1 dispatch!"
  else:
    echo "[FAIL] Tokens incompletos."

main()
