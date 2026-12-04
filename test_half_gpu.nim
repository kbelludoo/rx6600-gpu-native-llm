import opencl_wrapper
import std/[strformat, math]

const clKernelSrc = """
inline float half_to_float_gpu(ushort h) {
    uint sign = ((uint)h & 0x8000u) << 16;
    uint exp  = ((uint)h & 0x7C00u) >> 10;
    uint mant = ((uint)h & 0x03FFu);
    if (exp == 0) {
        if (mant == 0) return as_float(sign);
        while ((mant & 0x0400u) == 0) { mant <<= 1; exp--; }
        exp++;
        mant &= ~0x0400u;
    } else if (exp == 31) {
        return as_float(sign | 0x7F800000u | (mant << 13));
    }
    exp = exp + (127 - 15);
    return as_float(sign | (exp << 23) | (mant << 13));
}

__kernel void test_half_gpu(
    __global const ushort* in_half,
    __global float* out_float,
    int count
) {
    int gid = get_global_id(0);
    if (gid < count) {
        out_float[gid] = half_to_float_gpu(in_half[gid]);
    }
}
"""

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
  var queue = clCreateCommandQueue(context, device, 0, addr err)

  var cSrc = clKernelSrc.cstring
  var srcLen = csize_t(clKernelSrc.len)
  var program = clCreateProgramWithSource(context, 1, cast[cstringArray](addr cSrc), addr srcLen, addr err)
  err = clBuildProgram(program, 1, addr device, nil, nil, nil)
  if err != CL_SUCCESS:
    echo "Erro compilação"
    quit(1)

  var kernel = clCreateKernel(program, "test_half_gpu", addr err)

  let count = 65536
  var inHalf = newSeq[uint16](count)
  for i in 0 ..< count: inHalf[i] = uint16(i)

  var bIn = clCreateBuffer(context, CL_MEM_READ_ONLY or CL_MEM_COPY_HOST_PTR, csize_t(count * 2), addr inHalf[0], addr err)
  var bOut = clCreateBuffer(context, CL_MEM_WRITE_ONLY, csize_t(count * 4), nil, addr err)

  var countArg = int32(count)
  discard clSetKernelArg(kernel, 0, csize_t(sizeof(cl_mem)), addr bIn)
  discard clSetKernelArg(kernel, 1, csize_t(sizeof(cl_mem)), addr bOut)
  discard clSetKernelArg(kernel, 2, csize_t(sizeof(int32)), addr countArg)

  var gSize: csize_t = csize_t(count)
  discard clEnqueueNDRangeKernel(queue, kernel, 1, nil, addr gSize, nil, 0, nil, nil)
  discard clFinish(queue)

  var outFloat = newSeq[float32](count)
  discard clEnqueueReadBuffer(queue, bOut, 1, 0, csize_t(count * 4), addr outFloat[0], 0, nil, nil)

  var gpuMismatches = 0
  for i in 0 ..< count:
    let h = uint16(i)
    let sign = (h and 0x8000'u16) != 0
    let exp = int((h and 0x7C00'u16) shr 10)
    let mant = int(h and 0x03FF'u16)
    var refVal: float32 = 0.0
    if exp == 0:
      if mant == 0: refVal = if sign: -0.0f else: 0.0f
      else: refVal = pow(2.0f, -14.0f) * (float32(mant) / 1024.0f)
    elif exp == 31:
      continue
    else:
      refVal = pow(2.0f, float32(exp - 15)) * (1.0f + float32(mant) / 1024.0f)
    if sign: refVal = -refVal

    let gpuVal = outFloat[i]
    if abs(gpuVal - refVal) > 1e-6:
      gpuMismatches += 1
      if gpuMismatches <= 5:
        echo fmt"  [MISMATCH GPU] h=0x{h:04X}: Ref={refVal} | GPU={gpuVal}"

  echo fmt" -> Total de divergencias na GPU AMD: {gpuMismatches} de 65536"

main()
