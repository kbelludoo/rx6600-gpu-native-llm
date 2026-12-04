import opencl_wrapper
import std/[strformat, strutils]

const
  CL_DEVICE_OPENCL_C_VERSION = 0x103D'u32
  CL_DEVICE_EXTENSIONS = 0x1030'u32
  CL_DEVICE_QUEUE_ON_DEVICE_PROPERTIES = 0x104E'u32
  CL_DEVICE_QUEUE_ON_DEVICE_PREFERRED_SIZE = 0x104F'u32
  CL_DEVICE_QUEUE_ON_DEVICE_MAX_SIZE = 0x1050'u32
  CL_DEVICE_MAX_ON_DEVICE_QUEUES = 0x1051'u32
  CL_DEVICE_MAX_ON_DEVICE_EVENTS = 0x1052'u32

proc main() =
  if not initOpenCL(): quit(1)
  var platform: cl_platform_id
  var numP: cl_uint
  discard clGetPlatformIDs(1, addr platform, addr numP)
  var device: cl_device_id
  var numD: cl_uint
  discard clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, 1, addr device, addr numD)

  var strBuf = newString(4096)
  var sizeRet: csize_t = 0
  
  discard clGetDeviceInfo(device, CL_DEVICE_OPENCL_C_VERSION, 4096, addr strBuf[0], addr sizeRet)
  echo &"OpenCL C Version: {cast[cstring](addr strBuf[0])}"

  var maxOnDevQueues: cl_uint = 0
  var err = clGetDeviceInfo(device, CL_DEVICE_MAX_ON_DEVICE_QUEUES, csize_t(sizeof(maxOnDevQueues)), addr maxOnDevQueues, addr sizeRet)
  echo &"clGetDeviceInfo(MAX_ON_DEVICE_QUEUES) -> err: {err}, count: {maxOnDevQueues}"

  var onDevProps: cl_ulong = 0
  err = clGetDeviceInfo(device, CL_DEVICE_QUEUE_ON_DEVICE_PROPERTIES, csize_t(sizeof(onDevProps)), addr onDevProps, addr sizeRet)
  echo &"clGetDeviceInfo(QUEUE_ON_DEVICE_PROPERTIES) -> err: {err}, props: 0x{onDevProps:X}"

  var onDevMaxSize: cl_uint = 0
  err = clGetDeviceInfo(device, CL_DEVICE_QUEUE_ON_DEVICE_MAX_SIZE, csize_t(sizeof(onDevMaxSize)), addr onDevMaxSize, addr sizeRet)
  echo &"clGetDeviceInfo(QUEUE_ON_DEVICE_MAX_SIZE) -> err: {err}, size: {onDevMaxSize} bytes"

  discard clGetDeviceInfo(device, CL_DEVICE_EXTENSIONS, 4096, addr strBuf[0], addr sizeRet)
  let exts = ($cast[cstring](addr strBuf[0])).split(" ")
  echo &"Total Extensions: {exts.len}"
  for ext in exts:
    if "queue" in ext.toLowerAscii or "device" in ext.toLowerAscii or "subgroup" in ext.toLowerAscii or "pipe" in ext.toLowerAscii:
      echo &"  - {ext}"

main()
