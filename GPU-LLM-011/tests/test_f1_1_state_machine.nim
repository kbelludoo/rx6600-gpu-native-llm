# Harness de teste para F1.1: Maquina de Estados Autoregressiva Reduzida
import opencl_f_wrapper
import std/[json, strutils, times]

type
  GpuAutoregressiveState = object
    current_token: int32
    token_position: int32
    max_tokens: int32
    eos_token: int32
    generation_finished: int32
    dispatch_stage: int32
    total_gpu_dispatches: int32

proc checkClLocal(err: cl_int, op: string) =
  if err != CL_SUCCESS:
    echo "FALHA OpenCL em ", op, ": erro ", err
    quit(1)

proc main() =
  echo "=== GPU-LLM-011: F1.1 Maquina de Estados Autoregressiva Reduzida ==="
  if not initOpenCL2():
    echo "FALHA: Nao foi possivel carregar OpenCL.dll com suporte 2.0"
    quit(1)

  var numPlatforms: cl_uint = 0
  checkClLocal(clGetPlatformIDs(0, nil, addr numPlatforms), "clGetPlatformIDs count")
  var platforms = newSeq[cl_platform_id](numPlatforms)
  checkClLocal(clGetPlatformIDs(numPlatforms, addr platforms[0], nil), "clGetPlatformIDs")

  var dev: cl_device_id = nil
  for plat in platforms:
    var numDevs: cl_uint = 0
    let err = clGetDeviceIDs(plat, CL_DEVICE_TYPE_GPU, 0, nil, addr numDevs)
    if err == CL_SUCCESS and numDevs > 0:
      var devs = newSeq[cl_device_id](numDevs)
      checkClLocal(clGetDeviceIDs(plat, CL_DEVICE_TYPE_GPU, numDevs, addr devs[0], nil), "clGetDeviceIDs")
      dev = devs[0]
      break

  if dev == nil:
    echo "FALHA: Nenhuma GPU encontrada"
    quit(1)

  var err: cl_int = 0
  let ctx = clCreateContext(nil, 1, addr dev, nil, nil, addr err)
  checkClLocal(err, "clCreateContext")

  let hostQueue = clCreateCommandQueue(ctx, dev, 0, addr err)
  checkClLocal(err, "clCreateCommandQueue host")

  # Fila On-Device
  var queueProps: array[5, cl_queue_properties]
  queueProps[0] = CL_QUEUE_PROPERTIES
  queueProps[1] = (CL_QUEUE_ON_DEVICE or CL_QUEUE_ON_DEVICE_DEFAULT or CL_QUEUE_OUT_OF_ORDER_EXEC_MODE_ENABLE).cl_queue_properties
  queueProps[2] = CL_QUEUE_SIZE
  queueProps[3] = 262144
  queueProps[4] = 0

  let devQueue = clCreateCommandQueueWithProperties(ctx, dev, addr queueProps[0], addr err)
  checkClLocal(err, "clCreateCommandQueueWithProperties devQueue")

  # Compila f1_state_machine.cl
  let source = readFile("GPU-LLM-011/kernels/f1_state_machine.cl")
  var srcCString = cstring(source)
  var srcLen = source.len.csize_t
  let prog = clCreateProgramWithSource(ctx, 1, cast[cstringArray](addr srcCString), addr srcLen, addr err)
  checkClLocal(err, "clCreateProgramWithSource")
  checkClLocal(clBuildProgram(prog, 1, addr dev, "-cl-std=CL2.0", nil, nil), "clBuildProgram")

  let kStart = clCreateKernel(prog, "parent_autoregressive_start", addr err)
  checkClLocal(err, "clCreateKernel parent_autoregressive_start")

  const MAX_HIST = 64
  var stateBuf = clCreateBuffer(ctx, CL_MEM_READ_WRITE, sizeof(GpuAutoregressiveState).csize_t, nil, addr err)
  checkClLocal(err, "clCreateBuffer stateBuf")
  var tokenHistBuf = clCreateBuffer(ctx, CL_MEM_READ_WRITE, (MAX_HIST * sizeof(int32)).csize_t, nil, addr err)
  checkClLocal(err, "clCreateBuffer tokenHistBuf")
  var logitsBuf = clCreateBuffer(ctx, CL_MEM_READ_WRITE, (16 * sizeof(float32)).csize_t, nil, addr err)
  checkClLocal(err, "clCreateBuffer logitsBuf")

  var f1_1_results = %*{
    "phase": "F1.1",
    "target": "GPU Autoregressive State Machine",
    "timestamp": $now(),
    "scenarios": []
  }

  # Cenarios de teste: Gerar 3, 5 e 10 tokens de forma 100% controlada na GPU
  let tokenTargets = [3, 5, 10]

  for targetTokens in tokenTargets:
    echo "--- Testando Maquina Autoregressiva GPU para: ", targetTokens, " tokens ---"
    var initState = GpuAutoregressiveState(
      current_token: 100, # Prompt inicial / seed token
      token_position: 0,
      max_tokens: targetTokens.int32,
      eos_token: 2,
      generation_finished: 0,
      dispatch_stage: 0,
      total_gpu_dispatches: 0
    )
    var zeroHist: array[MAX_HIST, int32]
    for i in 0 ..< MAX_HIST: zeroHist[i] = 0

    checkClLocal(clEnqueueWriteBuffer(hostQueue, stateBuf, 1, 0, sizeof(GpuAutoregressiveState).csize_t, addr initState, 0, nil, nil), "write state")
    checkClLocal(clEnqueueWriteBuffer(hostQueue, tokenHistBuf, 1, 0, (MAX_HIST * sizeof(int32)).csize_t, addr zeroHist[0], 0, nil, nil), "write hist")
    checkClLocal(clFinish(hostQueue), "finish reset")

    checkClLocal(clSetKernelArg(kStart, 0, sizeof(cl_mem).csize_t, addr stateBuf), "setArg 0")
    checkClLocal(clSetKernelArg(kStart, 1, sizeof(cl_mem).csize_t, addr tokenHistBuf), "setArg 1")
    checkClLocal(clSetKernelArg(kStart, 2, sizeof(cl_mem).csize_t, addr logitsBuf), "setArg 2")

    var gws: csize_t = 1
    var lws: csize_t = 1

    # 1 UNICO DISPATCH DA CPU!
    let t0 = cpuTime()
    checkClLocal(clEnqueueNDRangeKernel(hostQueue, kStart, 1, nil, addr gws, addr lws, 0, nil, nil), "enqueue parent start")
    # ESPERA UNICA NO FINAL (ZERO intermediarias)
    checkClLocal(clFinish(hostQueue), "clFinish hostQueue")
    let t1 = cpuTime()

    # LEITURA UNICA NO FINAL
    var finalState: GpuAutoregressiveState
    var finalHist: array[MAX_HIST, int32]
    checkClLocal(clEnqueueReadBuffer(hostQueue, stateBuf, 1, 0, sizeof(GpuAutoregressiveState).csize_t, addr finalState, 0, nil, nil), "read state")
    checkClLocal(clEnqueueReadBuffer(hostQueue, tokenHistBuf, 1, 0, (MAX_HIST * sizeof(int32)).csize_t, addr finalHist[0], 0, nil, nil), "read hist")

    echo "  Tokens Gerados: ", finalState.token_position, " / ", targetTokens
    echo "  Total Dispatches GPU: ", finalState.total_gpu_dispatches
    echo "  Generation Finished Flag: ", finalState.generation_finished
    echo "  Ultimo Token Gerado: ", finalState.current_token
    echo "  Latencia Total: ", (t1 - t0) * 1000.0, " ms"

    let passGen = finalState.token_position == targetTokens.int32 and
                  finalState.generation_finished == 1 and
                  finalState.current_token == 2 # Terminou no EOS conforme regra

    var tokensArr = newJArray()
    for p in 0 ..< targetTokens:
      tokensArr.add(%finalHist[p])

    echo "  Historico Tokens na GPU: ", tokensArr
    echo "  Cenario Resultado: ", (if passGen: "PASS" else: "FAIL")

    f1_1_results["scenarios"].add(%*{
      "target_tokens": targetTokens,
      "latency_ms": (t1 - t0) * 1000.0,
      "tokens_generated": finalState.token_position,
      "total_gpu_dispatches": finalState.total_gpu_dispatches,
      "generation_finished": finalState.generation_finished,
      "last_token": finalState.current_token,
      "token_sequence": tokensArr,
      "pass": passGen
    })

  var allPass = true
  for s in f1_1_results["scenarios"]:
    if not s["pass"].getBool(): allPass = false

  f1_1_results["verdict"] = %(if allPass: "PASS TOTAL" else: "FAIL")

  writeFile("GPU-LLM-011/metrics/f1_1_state_machine_metrics.json", pretty(f1_1_results))
  echo "Metricas salvas em GPU-LLM-011/metrics/f1_1_state_machine_metrics.json"

  # Cleanup
  checkClLocal(clReleaseKernel(kStart), "release kStart")
  checkClLocal(clReleaseMemObject(stateBuf), "release stateBuf")
  checkClLocal(clReleaseMemObject(tokenHistBuf), "release tokenHistBuf")
  checkClLocal(clReleaseMemObject(logitsBuf), "release logitsBuf")
  checkClLocal(clReleaseProgram(prog), "release prog")
  checkClLocal(clReleaseCommandQueue(devQueue), "release devQueue")
  checkClLocal(clReleaseCommandQueue(hostQueue), "release hostQueue")
  checkClLocal(clReleaseContext(ctx), "release ctx")

  echo "=== F1.1 Concluido com Veredito: ", (if allPass: "PASS TOTAL" else: "FAIL"), " ==="

when isMainModule:
  main()
