import dynlib, strformat

type
  cl_platform_id* = pointer
  cl_device_id* = pointer
  cl_context* = pointer
  cl_command_queue* = pointer
  cl_mem* = pointer
  cl_program* = pointer
  cl_kernel* = pointer
  cl_event* = pointer

  cl_int* = int32
  cl_uint* = uint32
  cl_ulong* = uint64
  cl_mem_flags* = uint64
  cl_device_type* = uint64
  cl_command_queue_properties* = uint64

const
  CL_SUCCESS* = 0
  CL_DEVICE_TYPE_GPU* = 1'u64 shl 2
  CL_MEM_READ_WRITE* = 1'u64 shl 0
  CL_MEM_WRITE_ONLY* = 1'u64 shl 1
  CL_MEM_READ_ONLY* = 1'u64 shl 2
  CL_MEM_COPY_HOST_PTR* = 1'u64 shl 5

  CL_PROGRAM_BUILD_LOG* = 0x1183'u32
  CL_DEVICE_NAME* = 0x102B'u32
  CL_DEVICE_GLOBAL_MEM_SIZE* = 0x101F'u32
  CL_DEVICE_MAX_MEM_ALLOC_SIZE* = 0x1010'u32
  CL_QUEUE_PROFILING_ENABLE* = 1'u64 shl 1

  CL_PROFILING_COMMAND_QUEUED* = 0x1280'u32
  CL_PROFILING_COMMAND_SUBMIT* = 0x1281'u32
  CL_PROFILING_COMMAND_START* = 0x1282'u32
  CL_PROFILING_COMMAND_END* = 0x1283'u32

var
  clGetPlatformIDs*: proc(num_entries: cl_uint, platforms: ptr cl_platform_id, num_platforms: ptr cl_uint): cl_int {.cdecl.}
  clGetDeviceIDs*: proc(platform: cl_platform_id, device_type: cl_device_type, num_entries: cl_uint, devices: ptr cl_device_id, num_devices: ptr cl_uint): cl_int {.cdecl.}
  clGetDeviceInfo*: proc(device: cl_device_id, param_name: cl_uint, param_value_size: csize_t, param_value: pointer, param_value_size_ret: ptr csize_t): cl_int {.cdecl.}
  clCreateContext*: proc(properties: pointer, num_devices: cl_uint, devices: ptr cl_device_id, pfn_notify: pointer, user_data: pointer, errcode_ret: ptr cl_int): cl_context {.cdecl.}
  clCreateCommandQueue*: proc(context: cl_context, device: cl_device_id, properties: cl_command_queue_properties, errcode_ret: ptr cl_int): cl_command_queue {.cdecl.}
  clCreateBuffer*: proc(context: cl_context, flags: cl_mem_flags, size: csize_t, host_ptr: pointer, errcode_ret: ptr cl_int): cl_mem {.cdecl.}
  clEnqueueWriteBuffer*: proc(queue: cl_command_queue, buffer: cl_mem, blocking_write: cl_uint, offset: csize_t, size: csize_t, ptr_data: pointer, num_events_in_wait_list: cl_uint, event_wait_list: ptr cl_event, event: ptr cl_event): cl_int {.cdecl.}
  clEnqueueReadBuffer*: proc(queue: cl_command_queue, buffer: cl_mem, blocking_read: cl_uint, offset: csize_t, size: csize_t, ptr_data: pointer, num_events_in_wait_list: cl_uint, event_wait_list: ptr cl_event, event: ptr cl_event): cl_int {.cdecl.}
  clCreateProgramWithSource*: proc(context: cl_context, count: cl_uint, strings: cstringArray, lengths: ptr csize_t, errcode_ret: ptr cl_int): cl_program {.cdecl.}
  clBuildProgram*: proc(program: cl_program, num_devices: cl_uint, device_list: ptr cl_device_id, options: cstring, pfn_notify: pointer, user_data: pointer): cl_int {.cdecl.}
  clGetProgramBuildInfo*: proc(program: cl_program, device: cl_device_id, param_name: cl_uint, param_value_size: csize_t, param_value: pointer, param_value_size_ret: ptr csize_t): cl_int {.cdecl.}
  clCreateKernel*: proc(program: cl_program, kernel_name: cstring, errcode_ret: ptr cl_int): cl_kernel {.cdecl.}
  clSetKernelArg*: proc(kernel: cl_kernel, arg_index: cl_uint, arg_size: csize_t, arg_value: pointer): cl_int {.cdecl.}
  clEnqueueNDRangeKernel*: proc(queue: cl_command_queue, kernel: cl_kernel, work_dim: cl_uint, global_work_offset: ptr csize_t, global_work_size: ptr csize_t, local_work_size: ptr csize_t, num_events_in_wait_list: cl_uint, event_wait_list: ptr cl_event, event: ptr cl_event): cl_int {.cdecl.}
  clFinish*: proc(queue: cl_command_queue): cl_int {.cdecl.}
  clGetEventProfilingInfo*: proc(event: cl_event, param_name: cl_uint, param_value_size: csize_t, param_value: pointer, param_value_size_ret: ptr csize_t): cl_int {.cdecl.}
  clReleaseMemObject*: proc(memobj: cl_mem): cl_int {.cdecl.}
  clReleaseKernel*: proc(kernel: cl_kernel): cl_int {.cdecl.}
  clReleaseProgram*: proc(program: cl_program): cl_int {.cdecl.}
  clReleaseCommandQueue*: proc(command_queue: cl_command_queue): cl_int {.cdecl.}
  clReleaseContext*: proc(context: cl_context): cl_int {.cdecl.}
  clReleaseEvent*: proc(event: cl_event): cl_int {.cdecl.}
  clWaitForEvents*: proc(num_events: cl_uint, event_list: ptr cl_event): cl_int {.cdecl.}

proc initOpenCL*(): bool =
  let lib = loadLib("OpenCL.dll")
  if lib == nil:
    return false

  template load(sym: untyped) =
    sym = cast[type(sym)](lib.symAddr(astToStr(sym)))
    if sym == nil:
      echo "Aviso: Símbolo ", astToStr(sym), " não pôde ser carregado."

  load(clGetPlatformIDs)
  load(clGetDeviceIDs)
  load(clGetDeviceInfo)
  load(clCreateContext)
  load(clCreateCommandQueue)
  load(clCreateBuffer)
  load(clEnqueueWriteBuffer)
  load(clEnqueueReadBuffer)
  load(clCreateProgramWithSource)
  load(clBuildProgram)
  load(clGetProgramBuildInfo)
  load(clCreateKernel)
  load(clSetKernelArg)
  load(clEnqueueNDRangeKernel)
  load(clFinish)
  load(clGetEventProfilingInfo)
  load(clReleaseMemObject)
  load(clReleaseKernel)
  load(clReleaseProgram)
  load(clReleaseCommandQueue)
  load(clReleaseContext)
  load(clReleaseEvent)
  load(clWaitForEvents)

  return true
