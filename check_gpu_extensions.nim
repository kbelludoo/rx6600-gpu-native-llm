import opencl_wrapper
import std/[strformat, strutils, os]

proc main() =
  if not initOpenCL(): quit(1)
  var platform: cl_platform_id
  var numP: cl_uint
  discard clGetPlatformIDs(1, addr platform, addr numP)
  var device: cl_device_id
  var numD: cl_uint
  discard clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, 1, addr device, addr numD)

  var extLen: csize_t = 0
  discard clGetDeviceInfo(device, 0x1030'u32, 0, nil, addr extLen) # CL_DEVICE_EXTENSIONS
  var extStr = newString(int(extLen))
  discard clGetDeviceInfo(device, 0x1030'u32, extLen, addr extStr[0], nil)

  echo "=== Extensões Suportadas pela AMD Radeon RX 6600 ==="
  let list = extStr.split(' ')
  for e in list:
    if e.len > 0:
      if "command" in e.toLowerAscii or "subgroup" in e.toLowerAscii or "wave" in e.toLowerAscii or "amd" in e.toLowerAscii or "khr" in e.toLowerAscii:
        echo "  - ", e

main()
