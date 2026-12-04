# Harness de teste para F0.2, F0.3 e F0.4 (Device-Side Enqueue no driver AMD)
import opencl_f_wrapper
import std/[json, strutils, os, times]

proc checkClLocal(err: cl_int, op: string) =
  if err != CL_SUCCESS:
    echo "FALHA OpenCL em ", op, ": erro ", err
    quit(1)

proc main() =
  echo "=== GPU-LLM-011: F0.2 - F0.4 Microbenchmark Device-Side Enqueue ==="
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

  # Fila Host normal para despachar os kernels pai e ler os buffers
  let hostQueue = clCreateCommandQueue(ctx, dev, 0, addr err)
  checkClLocal(err, "clCreateCommandQueue host")

  # F0.3: Criar fila no dispositivo (Device Queue)
  # OpenCL 2.0: clCreateCommandQueueWithProperties com CL_QUEUE_ON_DEVICE | CL_QUEUE_ON_DEVICE_DEFAULT | CL_QUEUE_OUT_OF_ORDER_EXEC_MODE_ENABLE
  echo "Criando On-Device Command Queue..."
  var queueProps: array[5, cl_queue_properties]
  queueProps[0] = CL_QUEUE_PROPERTIES
  queueProps[1] = (CL_QUEUE_ON_DEVICE or CL_QUEUE_ON_DEVICE_DEFAULT or CL_QUEUE_OUT_OF_ORDER_EXEC_MODE_ENABLE).cl_queue_properties
  queueProps[2] = CL_QUEUE_SIZE
  queueProps[3] = 262144 # 256 KB tamanho preferido
  queueProps[4] = 0

  let devQueue = clCreateCommandQueueWithProperties(ctx, dev, addr queueProps[0], addr err)
  if err != CL_SUCCESS or devQueue == nil:
    echo "AVISO: Falha ao criar fila on-device com propriedades completas (err: ", err, "). Tentando propriedades basicas..."
    var basicProps: array[3, cl_queue_properties]
    basicProps[0] = CL_QUEUE_PROPERTIES
    basicProps[1] = (CL_QUEUE_ON_DEVICE or CL_QUEUE_ON_DEVICE_DEFAULT).cl_queue_properties
    basicProps[2] = 0
    let devQueueBasic = clCreateCommandQueueWithProperties(ctx, dev, addr basicProps[0], addr err)
    if err != CL_SUCCESS or devQueueBasic == nil:
      echo "FALHA CRITICA: Driver rejeitou clCreateCommandQueueWithProperties (err: ", err, ")"
      quit(1)

  echo "Fila On-Device criada com sucesso!"

  # F0.2: Compilar OpenCL C 2.0 com -cl-std=CL2.0
  echo "Compilando kernels OpenCL C 2.0 (f0_parent_child.cl)..."
  let source = readFile("GPU-LLM-011/kernels/f0_parent_child.cl")
  var srcCString = cstring(source)
  var srcLen = source.len.csize_t
  let prog = clCreateProgramWithSource(ctx, 1, cast[cstringArray](addr srcCString), addr srcLen, addr err)
  checkClLocal(err, "clCreateProgramWithSource")

  let buildOpts = "-cl-std=CL2.0"
  let buildErr = clBuildProgram(prog, 1, addr dev, cstring(buildOpts), nil, nil)

  var logSize: csize_t = 0
  checkClLocal(clGetProgramBuildInfo(prog, dev, CL_PROGRAM_BUILD_LOG, 0, nil, addr logSize), "clGetProgramBuildInfo size")
  var buildLog = newString(logSize)
  checkClLocal(clGetProgramBuildInfo(prog, dev, CL_PROGRAM_BUILD_LOG, logSize, cast[pointer](addr buildLog[0]), nil), "clGetProgramBuildInfo log")

  echo "Build Log (tam: ", logSize, "):"
  if logSize > 1:
    echo buildLog.strip(chars = {'\0', ' ', '\r', '\n'})

  if buildErr != CL_SUCCESS:
    echo "FALHA: Erro de compilacao do OpenCL C 2.0 (err: ", buildErr, ")"
    quit(1)

  echo "Compilacao OpenCL C 2.0 bem sucedida!"

  # Criar kernels
  let kParentSingle = clCreateKernel(prog, "parent_single_child", addr err)
  checkClLocal(err, "clCreateKernel parent_single_child")
  let kParentTwo = clCreateKernel(prog, "parent_two_children_event", addr err)
  checkClLocal(err, "clCreateKernel parent_two_children_event")
  let kParentChain = clCreateKernel(prog, "parent_chain_children", addr err)
  checkClLocal(err, "clCreateKernel parent_chain_children")

  # Buffers para testes
  const MAX_CHILDREN = 32
  var statusBuf = clCreateBuffer(ctx, CL_MEM_READ_WRITE, (MAX_CHILDREN * sizeof(int32)).csize_t, nil, addr err)
  checkClLocal(err, "clCreateBuffer statusBuf")
  var outputBuf = clCreateBuffer(ctx, CL_MEM_READ_WRITE, (MAX_CHILDREN * sizeof(int32)).csize_t, nil, addr err)
  checkClLocal(err, "clCreateBuffer outputBuf")

  var initZeros: array[MAX_CHILDREN, int32]
  for i in 0 ..< MAX_CHILDREN: initZeros[i] = 0

  var resultsJson = %*{
    "phase": "F0.2-F0.4",
    "target": "Device-Side Enqueue Microbenchmark",
    "timestamp": $now(),
    "scenarios": []
  }

  proc resetBuffers() =
    checkClLocal(clEnqueueWriteBuffer(hostQueue, statusBuf, 1, 0, (MAX_CHILDREN * sizeof(int32)).csize_t, addr initZeros[0], 0, nil, nil), "reset statusBuf")
    checkClLocal(clEnqueueWriteBuffer(hostQueue, outputBuf, 1, 0, (MAX_CHILDREN * sizeof(int32)).csize_t, addr initZeros[0], 0, nil, nil), "reset outputBuf")
    checkClLocal(clFinish(hostQueue), "clFinish reset")

  # CENARIO 1: Despacho de 1 filho
  echo "--- Executando Cenario 1: 1 filho ---"
  resetBuffers()
  checkClLocal(clSetKernelArg(kParentSingle, 0, sizeof(cl_mem).csize_t, addr statusBuf), "setArg 0")
  checkClLocal(clSetKernelArg(kParentSingle, 1, sizeof(cl_mem).csize_t, addr outputBuf), "setArg 1")
  var gws: csize_t = 1
  var lws: csize_t = 1
  checkClLocal(clEnqueueNDRangeKernel(hostQueue, kParentSingle, 1, nil, addr gws, addr lws, 0, nil, nil), "enqueue parent_single_child")
  checkClLocal(clFinish(hostQueue), "clFinish parent_single_child")

  var hostStatus: array[MAX_CHILDREN, int32]
  var hostOutput: array[MAX_CHILDREN, int32]
  checkClLocal(clEnqueueReadBuffer(hostQueue, statusBuf, 1, 0, (MAX_CHILDREN * sizeof(int32)).csize_t, addr hostStatus[0], 0, nil, nil), "read status")
  checkClLocal(clEnqueueReadBuffer(hostQueue, outputBuf, 1, 0, (MAX_CHILDREN * sizeof(int32)).csize_t, addr hostOutput[0], 0, nil, nil), "read output")

  echo "Status retornado pelo enqueue_kernel: ", hostStatus[0]
  echo "Output do buffer[0]: ", hostOutput[0] # Esperado: sum_{i=1}^{16} i * 1 = (16*17/2)*1 = 136
  let pass1 = hostStatus[0] == CLK_SUCCESS and hostOutput[0] == 136
  echo "Cenario 1 Resultado: ", (if pass1: "PASS" else: "FAIL")

  resultsJson["scenarios"].add(%*{
    "name": "1_child",
    "enqueue_status": hostStatus[0],
    "output_value": hostOutput[0],
    "expected_value": 136,
    "pass": pass1
  })

  # CENARIO 2: Despacho de 2 filhos com evento
  echo "--- Executando Cenario 2: 2 filhos com evento ---"
  resetBuffers()
  checkClLocal(clSetKernelArg(kParentTwo, 0, sizeof(cl_mem).csize_t, addr statusBuf), "setArg 0")
  checkClLocal(clSetKernelArg(kParentTwo, 1, sizeof(cl_mem).csize_t, addr outputBuf), "setArg 1")
  checkClLocal(clEnqueueNDRangeKernel(hostQueue, kParentTwo, 1, nil, addr gws, addr lws, 0, nil, nil), "enqueue parent_two_children_event")
  checkClLocal(clFinish(hostQueue), "clFinish parent_two_children_event")

  checkClLocal(clEnqueueReadBuffer(hostQueue, statusBuf, 1, 0, (MAX_CHILDREN * sizeof(int32)).csize_t, addr hostStatus[0], 0, nil, nil), "read status")
  checkClLocal(clEnqueueReadBuffer(hostQueue, outputBuf, 1, 0, (MAX_CHILDREN * sizeof(int32)).csize_t, addr hostOutput[0], 0, nil, nil), "read output")

  echo "Status Filho 1: ", hostStatus[0], " | Status Filho 2: ", hostStatus[1]
  echo "Output[0]: ", hostOutput[0], " (esperado 1360) | Output[1]: ", hostOutput[1], " (esperado 2720)"
  let pass2 = hostStatus[0] == CLK_SUCCESS and hostStatus[1] == CLK_SUCCESS and hostOutput[0] == 1360 and hostOutput[1] == 2720
  echo "Cenario 2 Resultado: ", (if pass2: "PASS" else: "FAIL")

  resultsJson["scenarios"].add(%*{
    "name": "2_children_event",
    "child1_status": hostStatus[0],
    "child2_status": hostStatus[1],
    "output0": hostOutput[0],
    "output1": hostOutput[1],
    "expected0": 1360,
    "expected1": 2720,
    "pass": pass2
  })

  # CENARIO 3: Cadeia de 8 filhos
  echo "--- Executando Cenario 3: Cadeia de 8 filhos ---"
  resetBuffers()
  var nChildren8: int32 = 8
  checkClLocal(clSetKernelArg(kParentChain, 0, sizeof(cl_mem).csize_t, addr statusBuf), "setArg 0")
  checkClLocal(clSetKernelArg(kParentChain, 1, sizeof(cl_mem).csize_t, addr outputBuf), "setArg 1")
  checkClLocal(clSetKernelArg(kParentChain, 2, sizeof(int32).csize_t, addr nChildren8), "setArg 2")
  checkClLocal(clEnqueueNDRangeKernel(hostQueue, kParentChain, 1, nil, addr gws, addr lws, 0, nil, nil), "enqueue parent_chain_children 8")
  checkClLocal(clFinish(hostQueue), "clFinish parent_chain_children 8")

  checkClLocal(clEnqueueReadBuffer(hostQueue, statusBuf, 1, 0, (MAX_CHILDREN * sizeof(int32)).csize_t, addr hostStatus[0], 0, nil, nil), "read status")
  checkClLocal(clEnqueueReadBuffer(hostQueue, outputBuf, 1, 0, (MAX_CHILDREN * sizeof(int32)).csize_t, addr hostOutput[0], 0, nil, nil), "read output")

  var pass8 = true
  for i in 0 ..< 8:
    let expected = 136 * (i + 1)
    if hostStatus[i] != CLK_SUCCESS or hostOutput[i] != expected:
      pass8 = false
      echo "  Filho ", i, ": status=", hostStatus[i], ", out=", hostOutput[i], ", esp=", expected
  echo "Cenario 3 Resultado: ", (if pass8: "PASS" else: "FAIL")

  resultsJson["scenarios"].add(%*{
    "name": "8_children_chain",
    "pass": pass8
  })

  # CENARIO 4: Cadeia de 16 filhos
  echo "--- Executando Cenario 4: Cadeia de 16 filhos ---"
  resetBuffers()
  var nChildren16: int32 = 16
  checkClLocal(clSetKernelArg(kParentChain, 0, sizeof(cl_mem).csize_t, addr statusBuf), "setArg 0")
  checkClLocal(clSetKernelArg(kParentChain, 1, sizeof(cl_mem).csize_t, addr outputBuf), "setArg 1")
  checkClLocal(clSetKernelArg(kParentChain, 2, sizeof(int32).csize_t, addr nChildren16), "setArg 2")
  checkClLocal(clEnqueueNDRangeKernel(hostQueue, kParentChain, 1, nil, addr gws, addr lws, 0, nil, nil), "enqueue parent_chain_children 16")
  checkClLocal(clFinish(hostQueue), "clFinish parent_chain_children 16")

  checkClLocal(clEnqueueReadBuffer(hostQueue, statusBuf, 1, 0, (MAX_CHILDREN * sizeof(int32)).csize_t, addr hostStatus[0], 0, nil, nil), "read status")
  checkClLocal(clEnqueueReadBuffer(hostQueue, outputBuf, 1, 0, (MAX_CHILDREN * sizeof(int32)).csize_t, addr hostOutput[0], 0, nil, nil), "read output")

  var pass16 = true
  for i in 0 ..< 16:
    let expected = 136 * (i + 1)
    if hostStatus[i] != CLK_SUCCESS or hostOutput[i] != expected:
      pass16 = false
      echo "  Filho ", i, ": status=", hostStatus[i], ", out=", hostOutput[i], ", esp=", expected
  echo "Cenario 4 Resultado: ", (if pass16: "PASS" else: "FAIL")

  resultsJson["scenarios"].add(%*{
    "name": "16_children_chain",
    "pass": pass16
  })

  let allPass = pass1 and pass2 and pass8 and pass16
  resultsJson["all_scenarios_pass"] = %allPass
  resultsJson["gate_f0_status"] = %(if allPass: "PASS" else: "FAIL")

  writeFile("GPU-LLM-011/metrics/f0_device_enqueue_metrics.json", pretty(resultsJson))
  echo "Metricas consolidadas salvas em GPU-LLM-011/metrics/f0_device_enqueue_metrics.json"

  # Cleanup
  checkClLocal(clReleaseKernel(kParentSingle), "release kParentSingle")
  checkClLocal(clReleaseKernel(kParentTwo), "release kParentTwo")
  checkClLocal(clReleaseKernel(kParentChain), "release kParentChain")
  checkClLocal(clReleaseMemObject(statusBuf), "release statusBuf")
  checkClLocal(clReleaseMemObject(outputBuf), "release outputBuf")
  checkClLocal(clReleaseProgram(prog), "release prog")
  checkClLocal(clReleaseCommandQueue(hostQueue), "release hostQueue")
  checkClLocal(clReleaseContext(ctx), "release ctx")

  echo "=== Microbenchmark F0 concluido com veredito: ", (if allPass: "PASS" else: "FAIL"), " ==="

when isMainModule:
  main()
