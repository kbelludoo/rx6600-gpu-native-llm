import opencl_wrapper, std/strformat

proc main() =
  if not initOpenCL(): quit(1)
  var p: cl_platform_id
  discard clGetPlatformIDs(1, addr p, nil)
  var d: cl_device_id
  discard clGetDeviceIDs(p, CL_DEVICE_TYPE_GPU, 1, addr d, nil)
  var maxAlloc: cl_ulong
  discard clGetDeviceInfo(d, CL_DEVICE_MAX_MEM_ALLOC_SIZE, csize_t(sizeof(cl_ulong)), addr maxAlloc, nil)
  var totalMem: cl_ulong
  discard clGetDeviceInfo(d, CL_DEVICE_GLOBAL_MEM_SIZE, csize_t(sizeof(cl_ulong)), addr totalMem, nil)
  echo fmt"Total VRAM: {totalMem div (1024*1024)} MB ({float(totalMem)/(1024.0*1024.0*1024.0):.2f} GB)"
  echo fmt"Max Single Alloc: {maxAlloc div (1024*1024)} MB ({float(maxAlloc)/(1024.0*1024.0*1024.0):.2f} GB)"

main()
