# Harness de Auditoria Complementar F0 (GPU-LLM-011 / F0-Audit)
# Preserva arquivos anteriores e fecha as 2 lacunas de auditoria apontadas:
# 1. Registro exato da criacao da fila on-device (sem ambiguidade de fallback) + consulta efetiva de propriedades
# 2. Registro individual item a item dos status e valores de VRAM para as cadeias de 8 e 16 filhos + medicao de latencia

import opencl_f_wrapper
import dynlib
import std/[json, strutils, os, times]

type
  cl_command_queue_info* = cl_uint

const
  CL_QUEUE_CONTEXT* = 0x1090
  CL_QUEUE_DEVICE* = 0x1091
  CL_QUEUE_REFERENCE_COUNT* = 0x1092
  CL_QUEUE_PROPERTIES_INFO* = 0x1093
  CL_QUEUE_SIZE_INFO* = 0x1094
  CL_QUEUE_DEVICE_DEFAULT_INFO* = 0x1095

type
  clGetCommandQueueInfo_fn = proc(command_queue: cl_command_queue, param_name: cl_command_queue_info, param_value_size: csize_t, param_value: pointer, param_value_size_ret: ptr csize_t): cl_int {.cdecl.}

var clGetCommandQueueInfo: clGetCommandQueueInfo_fn

proc checkClLocal(err: cl_int, op: string) =
  if err != CL_SUCCESS:
    echo "FALHA OpenCL em ", op, ": erro ", err
    quit(1)

proc queryQueueUint(q: cl_command_queue, param: cl_command_queue_info): uint64 =
  var actualSize: csize_t = 0
  let err = clGetCommandQueueInfo(q, param, 0, nil, addr actualSize)
  if err != CL_SUCCESS:
    return 0
  if actualSize == 4:
    var u32: uint32 = 0
    let err2 = clGetCommandQueueInfo(q, param, sizeof(u32).csize_t, addr u32, nil)
    if err2 == CL_SUCCESS: return u32.uint64
  elif actualSize == 8:
    var u64: uint64 = 0
    let err2 = clGetCommandQueueInfo(q, param, sizeof(u64).csize_t, addr u64, nil)
    if err2 == CL_SUCCESS: return u64
  return 0

proc main() =
  echo "=== GPU-LLM-011: Auditoria Complementar F0 (F0-Audit) ==="
  if not initOpenCL2():
    echo "FALHA: Nao foi possivel carregar OpenCL.dll com suporte 2.0"
    quit(1)

  # Carrega simbolo clGetCommandQueueInfo
  var clLib = opencl_f_wrapper.clLib
  clGetCommandQueueInfo = cast[clGetCommandQueueInfo_fn](clLib.symAddr("clGetCommandQueueInfo"))
  if clGetCommandQueueInfo == nil:
    echo "FALHA: Nao foi possivel carregar clGetCommandQueueInfo"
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

  # LACUNA 1: Tentativa explicita do caminho primario (sem misturar com fallback silencioso)
  echo "1. Testando criacao da fila On-Device com propriedades completas..."
  var queuePropsPrimary: array[5, cl_queue_properties]
  queuePropsPrimary[0] = CL_QUEUE_PROPERTIES
  queuePropsPrimary[1] = (CL_QUEUE_ON_DEVICE or CL_QUEUE_ON_DEVICE_DEFAULT or CL_QUEUE_OUT_OF_ORDER_EXEC_MODE_ENABLE).cl_queue_properties
  queuePropsPrimary[2] = CL_QUEUE_SIZE
  queuePropsPrimary[3] = 262144 # 256 KB
  queuePropsPrimary[4] = 0

  var primaryErr: cl_int = 0
  let devQueuePrimary = clCreateCommandQueueWithProperties(ctx, dev, addr queuePropsPrimary[0], addr primaryErr)

  var queueCreationStatus = ""
  var activeDevQueue: cl_command_queue = nil
  var usedFallback = false

  if primaryErr == CL_SUCCESS and devQueuePrimary != nil:
    queueCreationStatus = "PRIMARY_SUCCESS"
    activeDevQueue = devQueuePrimary
    usedFallback = false
    echo "   -> Sucesso no caminho PRIMARIO (CL_QUEUE_ON_DEVICE | DEFAULT | OUT_OF_ORDER, 256KB)"
  else:
    echo "   -> Falha no caminho primario (err: ", primaryErr, "). Tentando fallback..."
    var queuePropsFallback: array[3, cl_queue_properties]
    queuePropsFallback[0] = CL_QUEUE_PROPERTIES
    queuePropsFallback[1] = (CL_QUEUE_ON_DEVICE or CL_QUEUE_ON_DEVICE_DEFAULT).cl_queue_properties
    queuePropsFallback[2] = 0
    var fallbackErr: cl_int = 0
    let devQueueFallback = clCreateCommandQueueWithProperties(ctx, dev, addr queuePropsFallback[0], addr fallbackErr)
    if fallbackErr == CL_SUCCESS and devQueueFallback != nil:
      queueCreationStatus = "FALLBACK_SUCCESS"
      activeDevQueue = devQueueFallback
      usedFallback = true
      echo "   -> Sucesso no caminho FALLBACK"
    else:
      echo "FALHA CRITICA: Nem primario nem fallback funcionaram (primErr=", primaryErr, ", fallErr=", fallbackErr, ")"
      quit(1)

  # Consulta efetiva das propriedades da fila criada
  let queriedProps = queryQueueUint(activeDevQueue, CL_QUEUE_PROPERTIES_INFO)
  let queriedSize = queryQueueUint(activeDevQueue, CL_QUEUE_SIZE_INFO)

  echo "   Propriedades consultadas da fila on-device: 0x", queriedProps.toHex(8)
  echo "   Tamanho consultado da fila on-device: ", queriedSize, " bytes"

  # Compilacao do kernel
  let source = readFile("GPU-LLM-011/kernels/f0_parent_child.cl")
  var srcCString = cstring(source)
  var srcLen = source.len.csize_t
  let prog = clCreateProgramWithSource(ctx, 1, cast[cstringArray](addr srcCString), addr srcLen, addr err)
  checkClLocal(err, "clCreateProgramWithSource")
  checkClLocal(clBuildProgram(prog, 1, addr dev, "-cl-std=CL2.0", nil, nil), "clBuildProgram")

  let kParentSingle = clCreateKernel(prog, "parent_single_child", addr err)
  checkClLocal(err, "clCreateKernel parent_single_child")
  let kParentTwo = clCreateKernel(prog, "parent_two_children_event", addr err)
  checkClLocal(err, "clCreateKernel parent_two_children_event")
  let kParentChain = clCreateKernel(prog, "parent_chain_children", addr err)
  checkClLocal(err, "clCreateKernel parent_chain_children")

  const MAX_CHILDREN = 32
  var statusBuf = clCreateBuffer(ctx, CL_MEM_READ_WRITE, (MAX_CHILDREN * sizeof(int32)).csize_t, nil, addr err)
  checkClLocal(err, "clCreateBuffer statusBuf")
  var outputBuf = clCreateBuffer(ctx, CL_MEM_READ_WRITE, (MAX_CHILDREN * sizeof(int32)).csize_t, nil, addr err)
  checkClLocal(err, "clCreateBuffer outputBuf")

  var initZeros: array[MAX_CHILDREN, int32]
  for i in 0 ..< MAX_CHILDREN: initZeros[i] = 0

  proc resetBuffers() =
    checkClLocal(clEnqueueWriteBuffer(hostQueue, statusBuf, 1, 0, (MAX_CHILDREN * sizeof(int32)).csize_t, addr initZeros[0], 0, nil, nil), "reset statusBuf")
    checkClLocal(clEnqueueWriteBuffer(hostQueue, outputBuf, 1, 0, (MAX_CHILDREN * sizeof(int32)).csize_t, addr initZeros[0], 0, nil, nil), "reset outputBuf")
    checkClLocal(clFinish(hostQueue), "clFinish reset")

  var hostStatus: array[MAX_CHILDREN, int32]
  var hostOutput: array[MAX_CHILDREN, int32]
  var gws: csize_t = 1
  var lws: csize_t = 1

  # LACUNA 2: Testes detalhados com preservacao individual dos itens e medicao de latencia
  var auditJson = %*{
    "phase": "F0-Audit",
    "target": "Auditoria Complementar de F0",
    "timestamp": $now(),
    "queue_creation": {
      "path_status": queueCreationStatus,
      "used_fallback": usedFallback,
      "primary_attempt_code": primaryErr,
      "queried_properties_hex": "0x" & queriedProps.toHex(8),
      "queried_size_bytes": queriedSize,
      "has_out_of_order_flag": (queriedProps and CL_QUEUE_OUT_OF_ORDER_EXEC_MODE_ENABLE) != 0,
      "has_on_device_flag": (queriedProps and CL_QUEUE_ON_DEVICE) != 0,
      "has_on_device_default_flag": (queriedProps and CL_QUEUE_ON_DEVICE_DEFAULT) != 0
    },
    "scenarios": []
  }

  # Cenario 1: 1 Filho com medicao de tempo
  resetBuffers()
  checkClLocal(clSetKernelArg(kParentSingle, 0, sizeof(cl_mem).csize_t, addr statusBuf), "setArg 0")
  checkClLocal(clSetKernelArg(kParentSingle, 1, sizeof(cl_mem).csize_t, addr outputBuf), "setArg 1")
  let t0_1 = cpuTime()
  checkClLocal(clEnqueueNDRangeKernel(hostQueue, kParentSingle, 1, nil, addr gws, addr lws, 0, nil, nil), "enqueue parent 1")
  checkClLocal(clFinish(hostQueue), "finish parent 1")
  let t1_1 = cpuTime()
  checkClLocal(clEnqueueReadBuffer(hostQueue, statusBuf, 1, 0, (MAX_CHILDREN * sizeof(int32)).csize_t, addr hostStatus[0], 0, nil, nil), "read status")
  checkClLocal(clEnqueueReadBuffer(hostQueue, outputBuf, 1, 0, (MAX_CHILDREN * sizeof(int32)).csize_t, addr hostOutput[0], 0, nil, nil), "read output")

  auditJson["scenarios"].add(%*{
    "name": "1_child",
    "latency_ms": (t1_1 - t0_1) * 1000.0,
    "status": hostStatus[0],
    "output_value": hostOutput[0],
    "expected_value": 136,
    "pass": hostStatus[0] == CLK_SUCCESS and hostOutput[0] == 136
  })

  # Cenario 2: 2 Filhos com Evento
  resetBuffers()
  checkClLocal(clSetKernelArg(kParentTwo, 0, sizeof(cl_mem).csize_t, addr statusBuf), "setArg 0")
  checkClLocal(clSetKernelArg(kParentTwo, 1, sizeof(cl_mem).csize_t, addr outputBuf), "setArg 1")
  let t0_2 = cpuTime()
  checkClLocal(clEnqueueNDRangeKernel(hostQueue, kParentTwo, 1, nil, addr gws, addr lws, 0, nil, nil), "enqueue parent 2")
  checkClLocal(clFinish(hostQueue), "finish parent 2")
  let t1_2 = cpuTime()
  checkClLocal(clEnqueueReadBuffer(hostQueue, statusBuf, 1, 0, (MAX_CHILDREN * sizeof(int32)).csize_t, addr hostStatus[0], 0, nil, nil), "read status")
  checkClLocal(clEnqueueReadBuffer(hostQueue, outputBuf, 1, 0, (MAX_CHILDREN * sizeof(int32)).csize_t, addr hostOutput[0], 0, nil, nil), "read output")

  auditJson["scenarios"].add(%*{
    "name": "2_children_event",
    "latency_ms": (t1_2 - t0_2) * 1000.0,
    "child_0": { "status": hostStatus[0], "output": hostOutput[0], "expected": 1360 },
    "child_1": { "status": hostStatus[1], "output": hostOutput[1], "expected": 2720 },
    "pass": hostStatus[0] == CLK_SUCCESS and hostStatus[1] == CLK_SUCCESS and hostOutput[0] == 1360 and hostOutput[1] == 2720
  })

  # Cenario 3: Cadeia de 8 filhos (com preservacao detalhada)
  resetBuffers()
  var n8: int32 = 8
  checkClLocal(clSetKernelArg(kParentChain, 0, sizeof(cl_mem).csize_t, addr statusBuf), "setArg 0")
  checkClLocal(clSetKernelArg(kParentChain, 1, sizeof(cl_mem).csize_t, addr outputBuf), "setArg 1")
  checkClLocal(clSetKernelArg(kParentChain, 2, sizeof(int32).csize_t, addr n8), "setArg 2")
  let t0_8 = cpuTime()
  checkClLocal(clEnqueueNDRangeKernel(hostQueue, kParentChain, 1, nil, addr gws, addr lws, 0, nil, nil), "enqueue parent chain 8")
  checkClLocal(clFinish(hostQueue), "finish parent chain 8")
  let t1_8 = cpuTime()
  checkClLocal(clEnqueueReadBuffer(hostQueue, statusBuf, 1, 0, (MAX_CHILDREN * sizeof(int32)).csize_t, addr hostStatus[0], 0, nil, nil), "read status")
  checkClLocal(clEnqueueReadBuffer(hostQueue, outputBuf, 1, 0, (MAX_CHILDREN * sizeof(int32)).csize_t, addr hostOutput[0], 0, nil, nil), "read output")

  var items8 = newJArray()
  var allPass8 = true
  for i in 0 ..< 8:
    let expVal = 136 * (i + 1)
    let p = hostStatus[i] == CLK_SUCCESS and hostOutput[i] == expVal
    if not p: allPass8 = false
    items8.add(%*{
      "child_index": i,
      "enqueue_status": hostStatus[i],
      "output_value": hostOutput[i],
      "expected_value": expVal,
      "pass": p
    })

  auditJson["scenarios"].add(%*{
    "name": "8_children_chain",
    "latency_ms": (t1_8 - t0_8) * 1000.0,
    "children": items8,
    "pass": allPass8
  })

  # Cenario 4: Cadeia de 16 filhos (com preservacao detalhada)
  resetBuffers()
  var n16: int32 = 16
  checkClLocal(clSetKernelArg(kParentChain, 0, sizeof(cl_mem).csize_t, addr statusBuf), "setArg 0")
  checkClLocal(clSetKernelArg(kParentChain, 1, sizeof(cl_mem).csize_t, addr outputBuf), "setArg 1")
  checkClLocal(clSetKernelArg(kParentChain, 2, sizeof(int32).csize_t, addr n16), "setArg 2")
  let t0_16 = cpuTime()
  checkClLocal(clEnqueueNDRangeKernel(hostQueue, kParentChain, 1, nil, addr gws, addr lws, 0, nil, nil), "enqueue parent chain 16")
  checkClLocal(clFinish(hostQueue), "finish parent chain 16")
  let t1_16 = cpuTime()
  checkClLocal(clEnqueueReadBuffer(hostQueue, statusBuf, 1, 0, (MAX_CHILDREN * sizeof(int32)).csize_t, addr hostStatus[0], 0, nil, nil), "read status")
  checkClLocal(clEnqueueReadBuffer(hostQueue, outputBuf, 1, 0, (MAX_CHILDREN * sizeof(int32)).csize_t, addr hostOutput[0], 0, nil, nil), "read output")

  var items16 = newJArray()
  var allPass16 = true
  for i in 0 ..< 16:
    let expVal = 136 * (i + 1)
    let p = hostStatus[i] == CLK_SUCCESS and hostOutput[i] == expVal
    if not p: allPass16 = false
    items16.add(%*{
      "child_index": i,
      "enqueue_status": hostStatus[i],
      "output_value": hostOutput[i],
      "expected_value": expVal,
      "pass": p
    })

  auditJson["scenarios"].add(%*{
    "name": "16_children_chain",
    "latency_ms": (t1_16 - t0_16) * 1000.0,
    "children": items16,
    "pass": allPass16
  })

  let finalPass = auditJson["scenarios"][0]["pass"].getBool() and
                  auditJson["scenarios"][1]["pass"].getBool() and
                  allPass8 and allPass16

  auditJson["audit_verdict"] = %(if finalPass: "PASS TOTAL" else: "FAIL")

  writeFile("GPU-LLM-011/metrics/f0_audit_metrics.json", pretty(auditJson))
  echo "Metricas detalhadas de auditoria salvas em GPU-LLM-011/metrics/f0_audit_metrics.json"

  # Cleanup
  checkClLocal(clReleaseKernel(kParentSingle), "release kParentSingle")
  checkClLocal(clReleaseKernel(kParentTwo), "release kParentTwo")
  checkClLocal(clReleaseKernel(kParentChain), "release kParentChain")
  checkClLocal(clReleaseMemObject(statusBuf), "release statusBuf")
  checkClLocal(clReleaseMemObject(outputBuf), "release outputBuf")
  checkClLocal(clReleaseProgram(prog), "release prog")
  checkClLocal(clReleaseCommandQueue(activeDevQueue), "release activeDevQueue")
  checkClLocal(clReleaseCommandQueue(hostQueue), "release hostQueue")
  checkClLocal(clReleaseContext(ctx), "release ctx")

  echo "=== F0-Audit finalizado com Veredito: ", (if finalPass: "PASS TOTAL" else: "FAIL"), " ==="

when isMainModule:
  main()
