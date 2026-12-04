# OpenCL 2.0 Wrapper dedicado para a Fase F (GPU-LLM-011)
# Nao altera o opencl_wrapper.nim original da Fase E6
import dynlib

type
  cl_platform_id* = pointer
  cl_device_id* = pointer
  cl_context* = pointer
  cl_command_queue* = pointer
  cl_mem* = pointer
  cl_program* = pointer
  cl_kernel* = pointer
  cl_event* = pointer
  cl_sampler* = pointer

  cl_int* = int32
  cl_uint* = uint32
  cl_ulong* = uint64
  cl_bitfield* = uint64
  cl_device_type* = cl_bitfield
  cl_device_info* = cl_uint
  cl_context_properties* = int
  cl_command_queue_properties* = cl_bitfield
  cl_queue_properties* = cl_bitfield
  cl_mem_flags* = cl_bitfield
  cl_program_build_info* = cl_uint
  cl_build_status* = cl_int

const
  CL_SUCCESS* = 0
  CL_DEVICE_TYPE_GPU* = 1 shl 2
  
  CL_DEVICE_NAME* = 0x102B
  CL_DEVICE_VERSION* = 0x102F
  CL_DRIVER_VERSION* = 0x102D
  CL_DEVICE_OPENCL_C_VERSION* = 0x103D
  CL_DEVICE_QUEUE_ON_DEVICE_PROPERTIES* = 0x104E
  CL_DEVICE_QUEUE_ON_DEVICE_PREFERRED_SIZE* = 0x104F
  CL_DEVICE_QUEUE_ON_DEVICE_MAX_SIZE* = 0x1050
  CL_DEVICE_MAX_ON_DEVICE_QUEUES* = 0x1051
  CL_DEVICE_MAX_ON_DEVICE_EVENTS* = 0x1052
  CL_DEVICE_DEVICE_ENQUEUE_CAPABILITIES* = 0x1054 # Cl 2.0
  CL_DEVICE_GLOBAL_MEM_SIZE* = 0x101F

  CL_QUEUE_OUT_OF_ORDER_EXEC_MODE_ENABLE* = 1 shl 0
  CL_QUEUE_PROFILING_ENABLE* = 1 shl 1
  CL_QUEUE_ON_DEVICE* = 1 shl 2
  CL_QUEUE_ON_DEVICE_DEFAULT* = 1 shl 3
  CL_QUEUE_PROPERTIES* = 0x1093
  CL_QUEUE_SIZE* = 0x1094
  CL_PROFILING_COMMAND_QUEUED* = 0x1280'u32
  CL_PROFILING_COMMAND_SUBMIT* = 0x1281'u32
  CL_PROFILING_COMMAND_START* = 0x1282'u32
  CL_PROFILING_COMMAND_END* = 0x1283'u32

  CL_MEM_READ_WRITE* = 1 shl 0
  CL_MEM_COPY_HOST_PTR* = 1 shl 5

  CL_PROGRAM_BUILD_STATUS* = 0x1181
  CL_PROGRAM_BUILD_LOG* = 0x1183

  CL_EVENT_COMMAND_EXECUTION_STATUS* = 0x11D3
  CL_COMPLETE* = 0x0
  CL_RUNNING* = 0x1
  CL_SUBMITTED* = 0x2
  CL_QUEUED* = 0x3

  # Retornos OpenCL C 2.0 Device Enqueue
  CLK_SUCCESS* = 0
  CLK_ENQUEUE_FAILURE* = -101
  CLK_DEVICE_QUEUE_FULL* = -102
  CLK_EVENT_ALLOCATION_FAILURE* = -103

type
  clGetPlatformIDs_fn = proc(num_entries: cl_uint, platforms: ptr cl_platform_id, num_platforms: ptr cl_uint): cl_int {.cdecl.}
  clGetDeviceIDs_fn = proc(platform: cl_platform_id, device_type: cl_device_type, num_entries: cl_uint, devices: ptr cl_device_id, num_devices: ptr cl_uint): cl_int {.cdecl.}
  clGetDeviceInfo_fn = proc(device: cl_device_id, param_name: cl_device_info, param_value_size: csize_t, param_value: pointer, param_value_size_ret: ptr csize_t): cl_int {.cdecl.}
  clCreateContext_fn = proc(properties: ptr cl_context_properties, num_devices: cl_uint, devices: ptr cl_device_id, pfn_notify: pointer, user_data: pointer, errcode_ret: ptr cl_int): cl_context {.cdecl.}
  clCreateCommandQueue_fn = proc(context: cl_context, device: cl_device_id, properties: cl_command_queue_properties, errcode_ret: ptr cl_int): cl_command_queue {.cdecl.}
  clCreateCommandQueueWithProperties_fn = proc(context: cl_context, device: cl_device_id, properties: ptr cl_queue_properties, errcode_ret: ptr cl_int): cl_command_queue {.cdecl.}
  clCreateBuffer_fn = proc(context: cl_context, flags: cl_mem_flags, size: csize_t, host_ptr: pointer, errcode_ret: ptr cl_int): cl_mem {.cdecl.}
  clCreateProgramWithSource_fn = proc(context: cl_context, count: cl_uint, strings: cstringArray, lengths: ptr csize_t, errcode_ret: ptr cl_int): cl_program {.cdecl.}
  clBuildProgram_fn = proc(program: cl_program, num_devices: cl_uint, device_list: ptr cl_device_id, options: cstring, pfn_notify: pointer, user_data: pointer): cl_int {.cdecl.}
  clGetProgramBuildInfo_fn = proc(program: cl_program, device: cl_device_id, param_name: cl_program_build_info, param_value_size: csize_t, param_value: pointer, param_value_size_ret: ptr csize_t): cl_int {.cdecl.}
  clCreateKernel_fn = proc(program: cl_program, kernel_name: cstring, errcode_ret: ptr cl_int): cl_kernel {.cdecl.}
  clSetKernelArg_fn = proc(kernel: cl_kernel, arg_index: cl_uint, arg_size: csize_t, arg_value: pointer): cl_int {.cdecl.}
  clEnqueueNDRangeKernel_fn = proc(command_queue: cl_command_queue, kernel: cl_kernel, work_dim: cl_uint, global_work_offset: ptr csize_t, global_work_size: ptr csize_t, local_work_size: ptr csize_t, num_events_in_wait_list: cl_uint, event_wait_list: ptr cl_event, event: ptr cl_event): cl_int {.cdecl.}
  clEnqueueReadBuffer_fn = proc(command_queue: cl_command_queue, buffer: cl_mem, blocking_read: cl_uint, offset: csize_t, size: csize_t, ptr_val: pointer, num_events_in_wait_list: cl_uint, event_wait_list: ptr cl_event, event: ptr cl_event): cl_int {.cdecl.}
  clEnqueueWriteBuffer_fn = proc(command_queue: cl_command_queue, buffer: cl_mem, blocking_write: cl_uint, offset: csize_t, size: csize_t, ptr_val: pointer, num_events_in_wait_list: cl_uint, event_wait_list: ptr cl_event, event: ptr cl_event): cl_int {.cdecl.}
  clFinish_fn = proc(command_queue: cl_command_queue): cl_int {.cdecl.}
  clReleaseKernel_fn = proc(kernel: cl_kernel): cl_int {.cdecl.}
  clReleaseProgram_fn = proc(program: cl_program): cl_int {.cdecl.}
  clReleaseCommandQueue_fn = proc(command_queue: cl_command_queue): cl_int {.cdecl.}
  clReleaseContext_fn = proc(context: cl_context): cl_int {.cdecl.}
  clReleaseMemObject_fn = proc(memobj: cl_mem): cl_int {.cdecl.}
  clReleaseEvent_fn = proc(event: cl_event): cl_int {.cdecl.}
  clGetEventProfilingInfo_fn = proc(event: cl_event, param_name: cl_uint, param_value_size: csize_t, param_value: pointer, param_value_size_ret: ptr csize_t): cl_int {.cdecl.}
  clGetEventInfo_fn = proc(event: cl_event, param_name: cl_uint, param_value_size: csize_t, param_value: pointer, param_value_size_ret: ptr csize_t): cl_int {.cdecl.}

var
  clLib*: LibHandle
  clGetPlatformIDs*: clGetPlatformIDs_fn
  clGetDeviceIDs*: clGetDeviceIDs_fn
  clGetDeviceInfo*: clGetDeviceInfo_fn
  clCreateContext*: clCreateContext_fn
  clCreateCommandQueue*: clCreateCommandQueue_fn
  clCreateCommandQueueWithProperties*: clCreateCommandQueueWithProperties_fn
  clCreateBuffer*: clCreateBuffer_fn
  clCreateProgramWithSource*: clCreateProgramWithSource_fn
  clBuildProgram*: clBuildProgram_fn
  clGetProgramBuildInfo*: clGetProgramBuildInfo_fn
  clCreateKernel*: clCreateKernel_fn
  clSetKernelArg*: clSetKernelArg_fn
  clEnqueueNDRangeKernel*: clEnqueueNDRangeKernel_fn
  clEnqueueReadBuffer*: clEnqueueReadBuffer_fn
  clEnqueueWriteBuffer*: clEnqueueWriteBuffer_fn
  clFinish*: clFinish_fn
  clReleaseKernel*: clReleaseKernel_fn
  clReleaseProgram*: clReleaseProgram_fn
  clReleaseCommandQueue*: clReleaseCommandQueue_fn
  clReleaseContext*: clReleaseContext_fn
  clReleaseMemObject*: clReleaseMemObject_fn
  clReleaseEvent*: clReleaseEvent_fn
  clGetEventProfilingInfo*: clGetEventProfilingInfo_fn
  clGetEventInfo*: clGetEventInfo_fn

proc checkCl*(err: cl_int, op: string) =
  if err != CL_SUCCESS:
    raise newException(IOError, "OpenCL Error in " & op & ": code " & $err)

proc initOpenCL2*(): bool =
  clLib = loadLib("OpenCL.dll")
  if clLib == nil:
    return false
  clGetPlatformIDs = cast[clGetPlatformIDs_fn](clLib.symAddr("clGetPlatformIDs"))
  clGetDeviceIDs = cast[clGetDeviceIDs_fn](clLib.symAddr("clGetDeviceIDs"))
  clGetDeviceInfo = cast[clGetDeviceInfo_fn](clLib.symAddr("clGetDeviceInfo"))
  clCreateContext = cast[clCreateContext_fn](clLib.symAddr("clCreateContext"))
  clCreateCommandQueue = cast[clCreateCommandQueue_fn](clLib.symAddr("clCreateCommandQueue"))
  clCreateCommandQueueWithProperties = cast[clCreateCommandQueueWithProperties_fn](clLib.symAddr("clCreateCommandQueueWithProperties"))
  clCreateBuffer = cast[clCreateBuffer_fn](clLib.symAddr("clCreateBuffer"))
  clCreateProgramWithSource = cast[clCreateProgramWithSource_fn](clLib.symAddr("clCreateProgramWithSource"))
  clBuildProgram = cast[clBuildProgram_fn](clLib.symAddr("clBuildProgram"))
  clGetProgramBuildInfo = cast[clGetProgramBuildInfo_fn](clLib.symAddr("clGetProgramBuildInfo"))
  clCreateKernel = cast[clCreateKernel_fn](clLib.symAddr("clCreateKernel"))
  clSetKernelArg = cast[clSetKernelArg_fn](clLib.symAddr("clSetKernelArg"))
  clEnqueueNDRangeKernel = cast[clEnqueueNDRangeKernel_fn](clLib.symAddr("clEnqueueNDRangeKernel"))
  clEnqueueReadBuffer = cast[clEnqueueReadBuffer_fn](clLib.symAddr("clEnqueueReadBuffer"))
  clEnqueueWriteBuffer = cast[clEnqueueWriteBuffer_fn](clLib.symAddr("clEnqueueWriteBuffer"))
  clFinish = cast[clFinish_fn](clLib.symAddr("clFinish"))
  clReleaseKernel = cast[clReleaseKernel_fn](clLib.symAddr("clReleaseKernel"))
  clReleaseProgram = cast[clReleaseProgram_fn](clLib.symAddr("clReleaseProgram"))
  clReleaseCommandQueue = cast[clReleaseCommandQueue_fn](clLib.symAddr("clReleaseCommandQueue"))
  clReleaseContext = cast[clReleaseContext_fn](clLib.symAddr("clReleaseContext"))
  clReleaseMemObject = cast[clReleaseMemObject_fn](clLib.symAddr("clReleaseMemObject"))
  clReleaseEvent = cast[clReleaseEvent_fn](clLib.symAddr("clReleaseEvent"))
  clGetEventProfilingInfo = cast[clGetEventProfilingInfo_fn](clLib.symAddr("clGetEventProfilingInfo"))
  clGetEventInfo = cast[clGetEventInfo_fn](clLib.symAddr("clGetEventInfo"))

  return clGetPlatformIDs != nil and clGetDeviceIDs != nil and clCreateCommandQueueWithProperties != nil
