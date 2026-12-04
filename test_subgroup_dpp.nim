import opencl_wrapper
import std/[strformat, monotimes, times, os]

proc main() =
  if not initOpenCL(): quit(1)
  var platform: cl_platform_id
  var numP: cl_uint
  discard clGetPlatformIDs(1, addr platform, addr numP)
  var device: cl_device_id
  var numD: cl_uint
  discard clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, 1, addr device, addr numD)

  var err: cl_int = 0
  var context = clCreateContext(nil, 1, addr device, nil, nil, addr err)
  var queueProps: cl_command_queue_properties = CL_QUEUE_PROFILING_ENABLE
  var queue = clCreateCommandQueue(context, device, queueProps, addr err)

  let clSource = """
#pragma OPENCL EXTENSION cl_khr_subgroups : enable

__kernel void test_dpp_reduce(
    __global float* out,
    __global const float* in,
    int dim
) {
    int tid = get_local_id(0); // 0 .. 31
    float val = in[tid];

    // Redução em hardware via RDNA2 DPP (sem memória local!)
    float wave_sum = sub_group_reduce_add(val);

    if (tid == 0) {
        out[get_group_id(0)] = wave_sum;
    }
}
"""

  var cSrc = clSource.cstring
  var srcLen = csize_t(clSource.len)
  var prog = clCreateProgramWithSource(context, 1, cast[cstringArray](addr cSrc), addr srcLen, addr err)
  let bStatus = clBuildProgram(prog, 1, addr device, nil, nil, nil)
  if bStatus != CL_SUCCESS:
    var logLen: csize_t = 0
    discard clGetProgramBuildInfo(prog, device, CL_PROGRAM_BUILD_LOG, 0, nil, addr logLen)
    var log = newString(int(logLen))
    discard clGetProgramBuildInfo(prog, device, CL_PROGRAM_BUILD_LOG, logLen, addr log[0], nil)
    echo "[!] Erro Build DPP:\n", log
    quit(1)

  var kDpp = clCreateKernel(prog, "test_dpp_reduce", addr err)
  echo "[+] cl_khr_subgroups & RDNA2 DPP compilados com sucesso absoluto!"

  var inBuf = clCreateBuffer(context, CL_MEM_READ_WRITE, 32 * 4, nil, addr err)
  var outBuf = clCreateBuffer(context, CL_MEM_READ_WRITE, 4, nil, addr err)

  var inHost = newSeq[float32](32)
  for i in 0 ..< 32: inHost[i] = 1.0f # Soma esperada = 32.0
  discard clEnqueueWriteBuffer(queue, inBuf, 1, 0, 32 * 4, addr inHost[0], 0, nil, nil)

  var dimArg: int32 = 32
  discard clSetKernelArg(kDpp, 0, csize_t(sizeof(cl_mem)), addr outBuf)
  discard clSetKernelArg(kDpp, 1, csize_t(sizeof(cl_mem)), addr inBuf)
  discard clSetKernelArg(kDpp, 2, csize_t(sizeof(int32)), addr dimArg)

  var gSize: csize_t = 32
  var lSize: csize_t = 32
  discard clEnqueueNDRangeKernel(queue, kDpp, 1, nil, addr gSize, addr lSize, 0, nil, nil)
  discard clFinish(queue)

  var outHost: float32 = 0.0f
  discard clEnqueueReadBuffer(queue, outBuf, 1, 0, 4, addr outHost, 0, nil, nil)
  echo fmt"[+] Resultado da Redução de Hardware DPP: {outHost:.2f} (Esperado: 32.00)"

main()
