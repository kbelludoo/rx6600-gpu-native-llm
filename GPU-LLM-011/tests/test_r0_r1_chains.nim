# Harness de Teste para GPU-LLM-011: Subgates R0 e R1 (Cadeias de Eventos On-Device)
# Compilado com Nim 2.2+ (--mm:orc)

import opencl_f_wrapper
import std/[strformat, os]

type
  EventChainCounters = object
    dispatches_attempted: int32
    dispatches_enqueued: int32
    dispatches_completed: int32
    dispatches_failed: int32
    last_error_code: int32
    failed_stage: int32

template checkClLocal(err: cl_int, msg: string) =
  if err != CL_SUCCESS:
    echo "[FAIL-CLOSED ERROR] ", msg, " falhou com codigo: ", err
    quit(1)

template checkNotNullLocal(p: pointer, msg: string) =
  if p == nil:
    echo "[FAIL-CLOSED ERROR] Ponteiro nulo em: ", msg
    quit(1)

proc main() =
  echo "=== GPU-LLM-011: Subgates R0 & R1 — Cadeia de Eventos e Hardening de Despachos ==="

  if not initOpenCL2():
    echo "FALHA: Nao foi possivel carregar OpenCL 2.0"
    quit(1)

  var numPlatforms: cl_uint = 0
  checkClLocal(clGetPlatformIDs(0, nil, addr numPlatforms), "clGetPlatformIDs num")
  var platforms = newSeq[cl_platform_id](numPlatforms)
  checkClLocal(clGetPlatformIDs(numPlatforms, addr platforms[0], nil), "clGetPlatformIDs list")

  var dev: cl_device_id = nil
  for p in platforms:
    var numDevs: cl_uint = 0
    let err = clGetDeviceIDs(p, CL_DEVICE_TYPE_GPU, 0, nil, addr numDevs)
    if err == CL_SUCCESS and numDevs > 0:
      var devs = newSeq[cl_device_id](numDevs)
      checkClLocal(clGetDeviceIDs(p, CL_DEVICE_TYPE_GPU, numDevs, addr devs[0], nil), "clGetDeviceIDs")
      dev = devs[0]
      break

  checkNotNullLocal(dev, "GPU device selection")

  var err: cl_int = 0
  let ctx = clCreateContext(nil, 1, addr dev, nil, nil, addr err)
  checkClLocal(err, "clCreateContext")
  checkNotNullLocal(ctx, "clCreateContext ptr")

  let hostQueue = clCreateCommandQueue(ctx, dev, 0, addr err)
  checkClLocal(err, "clCreateCommandQueue hostQueue")
  checkNotNullLocal(hostQueue, "hostQueue ptr")

  # Fila On-Device (4 MB com propriedades OUT_OF_ORDER | ON_DEVICE | DEFAULT)
  var queueProps: array[5, cl_queue_properties]
  queueProps[0] = CL_QUEUE_PROPERTIES
  queueProps[1] = (CL_QUEUE_ON_DEVICE or CL_QUEUE_ON_DEVICE_DEFAULT or CL_QUEUE_OUT_OF_ORDER_EXEC_MODE_ENABLE).cl_queue_properties
  queueProps[2] = CL_QUEUE_SIZE
  queueProps[3] = 4194304 # 4 MB
  queueProps[4] = 0
  let devQueue = clCreateCommandQueueWithProperties(ctx, dev, addr queueProps[0], addr err)
  checkClLocal(err, "clCreateCommandQueueWithProperties devQueue")
  checkNotNullLocal(devQueue, "devQueue ptr")

  # Compila programa R0/R1
  let src = readFile("GPU-LLM-011/kernels/f1_2g_r_chain_test.cl")
  var srcCStr = cstring(src)
  var srcLen = src.len.csize_t
  let prog = clCreateProgramWithSource(ctx, 1, cast[cstringArray](addr srcCStr), addr srcLen, addr err)
  checkClLocal(err, "clCreateProgramWithSource")
  checkNotNullLocal(prog, "prog ptr")
  checkClLocal(clBuildProgram(prog, 1, addr dev, "-cl-std=CL2.0", nil, nil), "clBuildProgram")

  let kR0 = clCreateKernel(prog, "parent_chain_r0", addr err); checkClLocal(err, "kR0"); checkNotNullLocal(kR0, "kR0 ptr")
  let kR1 = clCreateKernel(prog, "parent_chain_r1", addr err); checkClLocal(err, "kR1"); checkNotNullLocal(kR1, "kR1 ptr")

  # Buffers de controle
  var bufCounters = clCreateBuffer(ctx, CL_MEM_READ_WRITE, sizeof(EventChainCounters).csize_t, nil, addr err); checkClLocal(err, "bufCounters")
  var bufMarkers  = clCreateBuffer(ctx, CL_MEM_READ_WRITE, (64 * sizeof(int32)).csize_t, nil, addr err); checkClLocal(err, "bufMarkers")
  var bufCompl    = clCreateBuffer(ctx, CL_MEM_READ_WRITE, sizeof(int32).csize_t, nil, addr err); checkClLocal(err, "bufCompl")

  var gws: csize_t = 1
  var lws: csize_t = 1

  # ==============================================================================
  # SUBGATE R0: Cadeia Artificial de 3 Operadores com Dependência
  # ==============================================================================
  echo "\n--- Subgate R0: Cadeia de 3 Operadores com clk_event_t ---"
  var initCounters = EventChainCounters(
    dispatches_attempted: 0,
    dispatches_enqueued: 0,
    dispatches_completed: 0,
    dispatches_failed: 0,
    last_error_code: 0,
    failed_stage: 0
  )
  var zeroInt: int32 = 0
  var zeroMarkers = newSeq[int32](64)

  checkClLocal(clEnqueueWriteBuffer(hostQueue, bufCounters, 1, 0, sizeof(EventChainCounters).csize_t, addr initCounters, 0, nil, nil), "w bufCounters R0")
  checkClLocal(clEnqueueWriteBuffer(hostQueue, bufMarkers, 1, 0, (64 * sizeof(int32)).csize_t, addr zeroMarkers[0], 0, nil, nil), "w bufMarkers R0")
  checkClLocal(clEnqueueWriteBuffer(hostQueue, bufCompl, 1, 0, sizeof(int32).csize_t, addr zeroInt, 0, nil, nil), "w bufCompl R0")

  checkClLocal(clSetKernelArg(kR0, 0, sizeof(cl_mem).csize_t, addr bufCounters), "kR0 arg0")
  checkClLocal(clSetKernelArg(kR0, 1, sizeof(cl_mem).csize_t, addr bufMarkers), "kR0 arg1")
  checkClLocal(clSetKernelArg(kR0, 2, sizeof(cl_mem).csize_t, addr bufCompl), "kR0 arg2")

  var evPaiR0: cl_event
  checkClLocal(clEnqueueNDRangeKernel(hostQueue, kR0, 1, nil, addr gws, addr lws, 0, nil, addr evPaiR0), "enq kR0")
  checkClLocal(clFinish(hostQueue), "clFinish R0")

  # Validar status final do pai via clGetEventInfo
  var statusPaiR0: cl_int = 0
  checkClLocal(clGetEventInfo(evPaiR0, CL_EVENT_COMMAND_EXECUTION_STATUS, sizeof(cl_int).csize_t, addr statusPaiR0, nil), "clGetEventInfo R0")
  discard clReleaseEvent(evPaiR0)

  var countersR0: EventChainCounters
  var markersR0 = newSeq[int32](64)
  var complR0: int32 = 0

  checkClLocal(clEnqueueReadBuffer(hostQueue, bufCounters, 1, 0, sizeof(EventChainCounters).csize_t, addr countersR0, 0, nil, nil), "r bufCounters R0")
  checkClLocal(clEnqueueReadBuffer(hostQueue, bufMarkers, 1, 0, (64 * sizeof(int32)).csize_t, addr markersR0[0], 0, nil, nil), "r bufMarkers R0")
  checkClLocal(clEnqueueReadBuffer(hostQueue, bufCompl, 1, 0, sizeof(int32).csize_t, addr complR0, 0, nil, nil), "r bufCompl R0")

  echo fmt"  Status Execucao Pai R0: {statusPaiR0} (Esperado: CL_COMPLETE = {CL_COMPLETE})"
  echo fmt"  Dispatches Attempted: {countersR0.dispatches_attempted} (Esperado: 3)"
  echo fmt"  Dispatches Enqueued:  {countersR0.dispatches_enqueued} (Esperado: 3)"
  echo fmt"  Dispatches Completed: {complR0} (Esperado: 3)"
  echo fmt"  Dispatches Failed:    {countersR0.dispatches_failed} (Esperado: 0)"
  echo fmt"  Ordem Gravada na VRAM: {markersR0[0]}, {markersR0[1]}, {markersR0[2]} (Esperado: 100, 101, 102)"

  let passR0 = statusPaiR0 == CL_COMPLETE and
               countersR0.dispatches_attempted == 3 and
               countersR0.dispatches_enqueued == 3 and
               complR0 == 3 and
               countersR0.dispatches_failed == 0 and
               markersR0[0] == 100 and markersR0[1] == 101 and markersR0[2] == 102

  echo "  Veredito Subgate R0: ", (if passR0: "PASS" else: "FAIL")
  if not passR0: quit(1)

  # ==============================================================================
  # SUBGATE R1: Cadeia Artificial de 16 Operadores com Dependência
  # ==============================================================================
  echo "\n--- Subgate R1: Cadeia de 16 Operadores com clk_event_t e Reciclagem ---"
  checkClLocal(clEnqueueWriteBuffer(hostQueue, bufCounters, 1, 0, sizeof(EventChainCounters).csize_t, addr initCounters, 0, nil, nil), "w bufCounters R1")
  checkClLocal(clEnqueueWriteBuffer(hostQueue, bufMarkers, 1, 0, (64 * sizeof(int32)).csize_t, addr zeroMarkers[0], 0, nil, nil), "w bufMarkers R1")
  checkClLocal(clEnqueueWriteBuffer(hostQueue, bufCompl, 1, 0, sizeof(int32).csize_t, addr zeroInt, 0, nil, nil), "w bufCompl R1")

  checkClLocal(clSetKernelArg(kR1, 0, sizeof(cl_mem).csize_t, addr bufCounters), "kR1 arg0")
  checkClLocal(clSetKernelArg(kR1, 1, sizeof(cl_mem).csize_t, addr bufMarkers), "kR1 arg1")
  checkClLocal(clSetKernelArg(kR1, 2, sizeof(cl_mem).csize_t, addr bufCompl), "kR1 arg2")

  var evPaiR1: cl_event
  checkClLocal(clEnqueueNDRangeKernel(hostQueue, kR1, 1, nil, addr gws, addr lws, 0, nil, addr evPaiR1), "enq kR1")
  checkClLocal(clFinish(hostQueue), "clFinish R1")

  var statusPaiR1: cl_int = 0
  checkClLocal(clGetEventInfo(evPaiR1, CL_EVENT_COMMAND_EXECUTION_STATUS, sizeof(cl_int).csize_t, addr statusPaiR1, nil), "clGetEventInfo R1")
  discard clReleaseEvent(evPaiR1)

  var countersR1: EventChainCounters
  var markersR1 = newSeq[int32](64)
  var complR1: int32 = 0

  checkClLocal(clEnqueueReadBuffer(hostQueue, bufCounters, 1, 0, sizeof(EventChainCounters).csize_t, addr countersR1, 0, nil, nil), "r bufCounters R1")
  checkClLocal(clEnqueueReadBuffer(hostQueue, bufMarkers, 1, 0, (64 * sizeof(int32)).csize_t, addr markersR1[0], 0, nil, nil), "r bufMarkers R1")
  checkClLocal(clEnqueueReadBuffer(hostQueue, bufCompl, 1, 0, sizeof(int32).csize_t, addr complR1, 0, nil, nil), "r bufCompl R1")

  echo fmt"  Status Execucao Pai R1: {statusPaiR1} (Esperado: CL_COMPLETE = {CL_COMPLETE})"
  echo fmt"  Dispatches Attempted: {countersR1.dispatches_attempted} (Esperado: 16)"
  echo fmt"  Dispatches Enqueued:  {countersR1.dispatches_enqueued} (Esperado: 16)"
  echo fmt"  Dispatches Completed: {complR1} (Esperado: 16)"
  echo fmt"  Dispatches Failed:    {countersR1.dispatches_failed} (Esperado: 0)"

  var orderCorrect = true
  for i in 0 ..< 16:
    if markersR1[i] != (200 + i):
      orderCorrect = false
      echo fmt"    Divergencia no indice {i}: obteve {markersR1[i]}, esperado {200 + i}"

  echo "  Ordem Sequencial 0..15 Preservada: ", orderCorrect

  let passR1 = statusPaiR1 == CL_COMPLETE and
               countersR1.dispatches_attempted == 16 and
               countersR1.dispatches_enqueued == 16 and
               complR1 == 16 and
               countersR1.dispatches_failed == 0 and
               orderCorrect

  echo "  Veredito Subgate R1: ", (if passR1: "PASS" else: "FAIL")
  if not passR1: quit(1)

  echo "\n======================================================="
  echo "Subgates R0 e R1 Concluidos com Sucesso Total!"
  echo "======================================================="

main()
