# F0.1: Query raw device capabilities for OpenCL 2.0 and Device-Side Enqueue
import opencl_f_wrapper
import std/[json, strutils, os]

proc queryDeviceInfoStr(dev: cl_device_id, param: cl_device_info): string =
  var size: csize_t = 0
  let err = clGetDeviceInfo(dev, param, 0, nil, addr size)
  if err != CL_SUCCESS or size == 0:
    return "UNKNOWN"
  var buf = newString(size)
  let err2 = clGetDeviceInfo(dev, param, size, cast[pointer](addr buf[0]), nil)
  if err2 != CL_SUCCESS:
    return "ERROR"
  return buf.strip(chars = {'\0', ' ', '\r', '\n'})

proc queryDeviceInfoUint(dev: cl_device_id, param: cl_device_info): uint64 =
  var val: uint64 = 0
  var size: csize_t = sizeof(val).csize_t
  # Tenta primeiro como uint64, se size retornado for 4 tenta uint32
  var actualSize: csize_t = 0
  let err = clGetDeviceInfo(dev, param, 0, nil, addr actualSize)
  if err != CL_SUCCESS:
    return 0
  if actualSize == 4:
    var u32: uint32 = 0
    let err2 = clGetDeviceInfo(dev, param, sizeof(u32).csize_t, addr u32, nil)
    if err2 == CL_SUCCESS:
      return u32.uint64
  elif actualSize == 8:
    var u64: uint64 = 0
    let err2 = clGetDeviceInfo(dev, param, sizeof(u64).csize_t, addr u64, nil)
    if err2 == CL_SUCCESS:
      return u64
  return 0

proc main() =
  echo "=== GPU-LLM-011: F0.1 Consulta de Capacidades OpenCL 2.0 ==="
  if not initOpenCL2():
    echo "FALHA: Nao foi possivel carregar OpenCL.dll ou simbolos OpenCL 2.0"
    quit(1)

  var numPlatforms: cl_uint = 0
  checkCl(clGetPlatformIDs(0, nil, addr numPlatforms), "clGetPlatformIDs count")
  if numPlatforms == 0:
    echo "FALHA: Nenhuma plataforma OpenCL encontrada"
    quit(1)

  var platforms = newSeq[cl_platform_id](numPlatforms)
  checkCl(clGetPlatformIDs(numPlatforms, addr platforms[0], nil), "clGetPlatformIDs get")

  var targetDev: cl_device_id = nil
  for plat in platforms:
    var numDevs: cl_uint = 0
    let err = clGetDeviceIDs(plat, CL_DEVICE_TYPE_GPU, 0, nil, addr numDevs)
    if err == CL_SUCCESS and numDevs > 0:
      var devs = newSeq[cl_device_id](numDevs)
      checkCl(clGetDeviceIDs(plat, CL_DEVICE_TYPE_GPU, numDevs, addr devs[0], nil), "clGetDeviceIDs get")
      targetDev = devs[0]
      break

  if targetDev == nil:
    echo "FALHA: Nenhuma GPU encontrada"
    quit(1)

  let devName = queryDeviceInfoStr(targetDev, CL_DEVICE_NAME)
  let devVer = queryDeviceInfoStr(targetDev, CL_DEVICE_VERSION)
  let drvVer = queryDeviceInfoStr(targetDev, CL_DRIVER_VERSION)
  let cVer = queryDeviceInfoStr(targetDev, CL_DEVICE_OPENCL_C_VERSION)

  let queueOnDevProps = queryDeviceInfoUint(targetDev, CL_DEVICE_QUEUE_ON_DEVICE_PROPERTIES)
  let queuePrefSize = queryDeviceInfoUint(targetDev, CL_DEVICE_QUEUE_ON_DEVICE_PREFERRED_SIZE)
  let queueMaxSize = queryDeviceInfoUint(targetDev, CL_DEVICE_QUEUE_ON_DEVICE_MAX_SIZE)
  let maxQueues = queryDeviceInfoUint(targetDev, CL_DEVICE_MAX_ON_DEVICE_QUEUES)
  let maxEvents = queryDeviceInfoUint(targetDev, CL_DEVICE_MAX_ON_DEVICE_EVENTS)
  let enqueueCaps = queryDeviceInfoUint(targetDev, CL_DEVICE_DEVICE_ENQUEUE_CAPABILITIES)

  echo "Dispositivo: ", devName
  echo "Versao OpenCL: ", devVer
  echo "Versao Driver: ", drvVer
  echo "Versao OpenCL C: ", cVer
  echo "QUEUE_ON_DEVICE_PROPERTIES: 0x", queueOnDevProps.toHex(8)
  echo "QUEUE_ON_DEVICE_PREFERRED_SIZE: ", queuePrefSize, " bytes"
  echo "QUEUE_ON_DEVICE_MAX_SIZE: ", queueMaxSize, " bytes"
  echo "MAX_ON_DEVICE_QUEUES: ", maxQueues
  echo "MAX_ON_DEVICE_EVENTS: ", maxEvents
  echo "DEVICE_ENQUEUE_CAPABILITIES: 0x", enqueueCaps.toHex(8)

  let metrics = %*{
    "phase": "F0.1",
    "target": "Capabilities Query",
    "device_name": devName,
    "device_version": devVer,
    "driver_version": drvVer,
    "opencl_c_version": cVer,
    "queue_on_device_properties_hex": "0x" & queueOnDevProps.toHex(8),
    "queue_on_device_preferred_size_bytes": queuePrefSize,
    "queue_on_device_max_size_bytes": queueMaxSize,
    "max_on_device_queues": maxQueues,
    "max_on_device_events": maxEvents,
    "device_enqueue_capabilities_hex": "0x" & enqueueCaps.toHex(8),
    "supports_device_enqueue": maxQueues > 0 and queueMaxSize > 0
  }

  writeFile("GPU-LLM-011/metrics/f0_capabilities.json", pretty(metrics))
  echo "Metricas salvas com sucesso em GPU-LLM-011/metrics/f0_capabilities.json"

when isMainModule:
  main()
