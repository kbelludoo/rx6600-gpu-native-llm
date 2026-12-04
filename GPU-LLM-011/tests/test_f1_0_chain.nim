# Harness de teste para F1.0: Cadeia Descendente Filho-para-Filho (True Child-to-Child Enqueue)
import opencl_f_wrapper
import std/[json, strutils, times]

type
  ChainState = object
    current_stage: int32
    max_stages: int32
    stop_flag: int32
    total_dispatches: int32

proc checkClLocal(err: cl_int, op: string) =
  if err != CL_SUCCESS:
    echo "FALHA OpenCL em ", op, ": erro ", err
    quit(1)

proc main() =
  echo "=== GPU-LLM-011: F1.0 Cadeia Descendente Filho-para-Filho ==="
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

  # Fila On-Device com 256 KB
  var queueProps: array[5, cl_queue_properties]
  queueProps[0] = CL_QUEUE_PROPERTIES
  queueProps[1] = (CL_QUEUE_ON_DEVICE or CL_QUEUE_ON_DEVICE_DEFAULT or CL_QUEUE_OUT_OF_ORDER_EXEC_MODE_ENABLE).cl_queue_properties
  queueProps[2] = CL_QUEUE_SIZE
  queueProps[3] = 262144
  queueProps[4] = 0

  let devQueue = clCreateCommandQueueWithProperties(ctx, dev, addr queueProps[0], addr err)
  checkClLocal(err, "clCreateCommandQueueWithProperties devQueue")

  # Compila f1_descendant_chain.cl
  let source = readFile("GPU-LLM-011/kernels/f1_descendant_chain.cl")
  var srcCString = cstring(source)
  var srcLen = source.len.csize_t
  let prog = clCreateProgramWithSource(ctx, 1, cast[cstringArray](addr srcCString), addr srcLen, addr err)
  checkClLocal(err, "clCreateProgramWithSource")
  checkClLocal(clBuildProgram(prog, 1, addr dev, "-cl-std=CL2.0", nil, nil), "clBuildProgram")

  let kParentStart = clCreateKernel(prog, "parent_chain_start", addr err)
  checkClLocal(err, "clCreateKernel parent_chain_start")

  const MAX_DEPTH = 32
  var stateBuf = clCreateBuffer(ctx, CL_MEM_READ_WRITE, sizeof(ChainState).csize_t, nil, addr err)
  checkClLocal(err, "clCreateBuffer stateBuf")
  var sentinelsBuf = clCreateBuffer(ctx, CL_MEM_READ_WRITE, (MAX_DEPTH * sizeof(int32)).csize_t, nil, addr err)
  checkClLocal(err, "clCreateBuffer sentinelsBuf")

  var f1_0_results = %*{
    "phase": "F1.0",
    "target": "True Child-to-Child Descendant Chain",
    "timestamp": $now(),
    "scenarios": []
  }

  # Testamos profundidades de cadeia: 2, 4, 8, 16 etapas
  let testDepths = [2, 4, 8, 16]

  for targetDepth in testDepths:
    echo "--- Testando Cadeia Descendente de profundidade: ", targetDepth, " ---"
    var initState = ChainState(
      current_stage: 0,
      max_stages: targetDepth.int32,
      stop_flag: 0,
      total_dispatches: 0
    )
    var zeroSentinels: array[MAX_DEPTH, int32]
    for i in 0 ..< MAX_DEPTH: zeroSentinels[i] = 0

    checkClLocal(clEnqueueWriteBuffer(hostQueue, stateBuf, 1, 0, sizeof(ChainState).csize_t, addr initState, 0, nil, nil), "write state")
    checkClLocal(clEnqueueWriteBuffer(hostQueue, sentinelsBuf, 1, 0, (MAX_DEPTH * sizeof(int32)).csize_t, addr zeroSentinels[0], 0, nil, nil), "write sentinels")
    checkClLocal(clFinish(hostQueue), "clFinish reset")

    checkClLocal(clSetKernelArg(kParentStart, 0, sizeof(cl_mem).csize_t, addr stateBuf), "setArg 0")
    checkClLocal(clSetKernelArg(kParentStart, 1, sizeof(cl_mem).csize_t, addr sentinelsBuf), "setArg 1")

    var gws: csize_t = 1
    var lws: csize_t = 1

    # 1 UNICO DISPATCH PELA CPU!
    let t0 = cpuTime()
    checkClLocal(clEnqueueNDRangeKernel(hostQueue, kParentStart, 1, nil, addr gws, addr lws, 0, nil, nil), "enqueue parent start")
    # ESPERA UNICA NO FINAL (ZERO esperas intermediarias)
    checkClLocal(clFinish(hostQueue), "finish chain")
    let t1 = cpuTime()

    # LEITURA UNICA NO FINAL (ZERO leituras intermediarias)
    var finalState: ChainState
    var finalSentinels: array[MAX_DEPTH, int32]
    checkClLocal(clEnqueueReadBuffer(hostQueue, stateBuf, 1, 0, sizeof(ChainState).csize_t, addr finalState, 0, nil, nil), "read state")
    checkClLocal(clEnqueueReadBuffer(hostQueue, sentinelsBuf, 1, 0, (MAX_DEPTH * sizeof(int32)).csize_t, addr finalSentinels[0], 0, nil, nil), "read sentinels")

    echo "  Total Dispatches GPU: ", finalState.total_dispatches, " (esperado: ", targetDepth, ")"
    echo "  Estagio Final: ", finalState.current_stage, " (esperado: ", targetDepth, ")"
    echo "  Stop Flag: ", finalState.stop_flag, " (esperado: 0)"
    echo "  Latencia: ", (t1 - t0) * 1000.0, " ms"

    var passScenario = finalState.total_dispatches == targetDepth.int32 and
                        finalState.current_stage == targetDepth.int32 and
                        finalState.stop_flag == 0

    var sentinelsArr = newJArray()
    for d in 0 ..< targetDepth:
      let expSent = (d + 1) * 111
      let sPass = finalSentinels[d] == expSent
      if not sPass: passScenario = false
      sentinelsArr.add(%*{
        "depth": d,
        "sentinel_value": finalSentinels[d],
        "expected_value": expSent,
        "pass": sPass
      })

    echo "  Cenario Depth ", targetDepth, " Resultado: ", (if passScenario: "PASS" else: "FAIL")

    f1_0_results["scenarios"].add(%*{
      "target_depth": targetDepth,
      "latency_ms": (t1 - t0) * 1000.0,
      "total_dispatches": finalState.total_dispatches,
      "current_stage": finalState.current_stage,
      "stop_flag": finalState.stop_flag,
      "sentinels": sentinelsArr,
      "pass": passScenario
    })

  var allPass = true
  for s in f1_0_results["scenarios"]:
    if not s["pass"].getBool(): allPass = false

  f1_0_results["verdict"] = %(if allPass: "PASS TOTAL" else: "FAIL")

  writeFile("GPU-LLM-011/metrics/f1_0_descendant_chain_metrics.json", pretty(f1_0_results))
  echo "Metricas salvas em GPU-LLM-011/metrics/f1_0_descendant_chain_metrics.json"

  # Cleanup
  checkClLocal(clReleaseKernel(kParentStart), "release kParentStart")
  checkClLocal(clReleaseMemObject(stateBuf), "release stateBuf")
  checkClLocal(clReleaseMemObject(sentinelsBuf), "release sentinelsBuf")
  checkClLocal(clReleaseProgram(prog), "release prog")
  checkClLocal(clReleaseCommandQueue(devQueue), "release devQueue")
  checkClLocal(clReleaseCommandQueue(hostQueue), "release hostQueue")
  checkClLocal(clReleaseContext(ctx), "release ctx")

  echo "=== F1.0 Concluido com veredito: ", (if allPass: "PASS TOTAL" else: "FAIL"), " ==="

when isMainModule:
  main()
