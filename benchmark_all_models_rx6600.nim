import opencl_wrapper, src/gguf_reader
import std/[streams, strformat, monotimes, times, os, tables]

proc main() =
  echo "================================================================================"
  echo "       COMPARAÇÃO DEFINITIVA DE SILÍCIO NA AMD RADEON RX 6600 (RDNA2)           "
  echo "    Gemma 4 E2B (2.85 GB) vs BitNet 2B (1.13 GB) vs Falcon3 7B (3.28 GB)        "
  echo "================================================================================"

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

  # Compila shaders Wave32
  let clSource = """
inline float half_to_float(ushort h) {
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

// 1. Q2_K Coalescido (Gemma 4)
__kernel __attribute__((reqd_work_group_size(32, 1, 1)))
void k_q2k_bench(
    __global float* y,
    __global const float* x,
    __global const uchar* w,
    int out_dim, int in_dim
) {
    int row = get_group_id(0);
    if (row >= out_dim) return;
    int tid = get_local_id(0);
    int b_sub = tid >> 4;
    int is    = tid & 15;

    int blocks_per_row = in_dim / 256;
    ulong row_stride = (ulong)blocks_per_row * 84ul;
    __global const uchar* row_ptr = w + (ulong)row * row_stride;

    float my_sum = 0.0f;
    for (int b = 0; b < blocks_per_row; b += 2) {
        int cur_b = b + b_sub;
        if (cur_b < blocks_per_row) {
            __global const uchar* blk = row_ptr + (ulong)cur_b * 84ul;
            ushort d_raw  = (ushort)blk[80] | ((ushort)blk[81] << 8);
            ushort dm_raw = (ushort)blk[82] | ((ushort)blk[83] << 8);
            float d    = half_to_float(d_raw);
            float dmin = half_to_float(dm_raw);
            uchar sc = blk[is];
            float dl = d * (float)(sc & 0x0F);
            float ml = dmin * (float)(sc >> 4);
            uint q_val = ((__global const uint*)(blk + 16))[is];
            int x_off = cur_b * 256 + is * 16;
            #pragma unroll 4
            for (int k = 0; k < 4; k++) {
                uchar q = (uchar)((q_val >> (k * 8)) & 0xFF);
                my_sum += (dl * (float)(q & 0x03) - ml) * x[x_off + k * 4 + 0];
                my_sum += (dl * (float)((q >> 2) & 0x03) - ml) * x[x_off + k * 4 + 1];
                my_sum += (dl * (float)((q >> 4) & 0x03) - ml) * x[x_off + k * 4 + 2];
                my_sum += (dl * (float)((q >> 6) & 0x03) - ml) * x[x_off + k * 4 + 3];
            }
        }
    }
    __local float lmem[32];
    lmem[tid] = my_sum;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (tid < 16) lmem[tid] += lmem[tid + 16];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (tid < 8)  lmem[tid] += lmem[tid + 8];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (tid < 4)  lmem[tid] += lmem[tid + 4];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (tid < 2)  lmem[tid] += lmem[tid + 2];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (tid == 0) y[row] = lmem[0] + lmem[1];
}

// 2. I2_S Ternário (BitNet & Falcon3)
__kernel __attribute__((reqd_work_group_size(32, 1, 1)))
void k_i2s_bench(
    __global float* y,
    __global const float* x,
    __global const uchar* w,
    __global const float* s,
    int out_dim, int in_dim
) {
    int row = get_group_id(0);
    if (row >= out_dim) return;
    int tid = get_local_id(0);
    int blocks_per_row = in_dim / 128;
    ulong row_stride = (ulong)blocks_per_row * 32ul;
    __global const uchar* row_ptr = w + (ulong)row * row_stride;
    int scale_base = row * blocks_per_row;

    float my_sum = 0.0f;
    for (int b = 0; b < blocks_per_row; b++) {
        __global const uchar* blk = row_ptr + (ulong)b * 32ul;
        float scale = s[scale_base + b];
        int x_base = b * 128;
        uchar byte_val = blk[tid];
        uchar tr0 = (byte_val >> 6) & 0x03;
        float w0 = (float)(tr0 & 1) - (float)((tr0 >> 1) & 1);
        uchar tr1 = (byte_val >> 4) & 0x03;
        float w1 = (float)(tr1 & 1) - (float)((tr1 >> 1) & 1);
        uchar tr2 = (byte_val >> 2) & 0x03;
        float w2 = (float)(tr2 & 1) - (float)((tr2 >> 1) & 1);
        uchar tr3 = byte_val & 0x03;
        float w3 = (float)(tr3 & 1) - (float)((tr3 >> 1) & 1);
        my_sum += scale * (w0 * x[x_base + tid] + w1 * x[x_base + 32 + tid] +
                           w2 * x[x_base + 64 + tid] + w3 * x[x_base + 96 + tid]);
    }
    __local float lmem[32];
    lmem[tid] = my_sum;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (tid < 16) lmem[tid] += lmem[tid + 16];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (tid < 8)  lmem[tid] += lmem[tid + 8];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (tid < 4)  lmem[tid] += lmem[tid + 4];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (tid < 2)  lmem[tid] += lmem[tid + 2];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (tid == 0) y[row] = lmem[0] + lmem[1];
}
"""

  var cSrc = clSource.cstring
  var srcLen = csize_t(clSource.len)
  var prog = clCreateProgramWithSource(context, 1, cast[cstringArray](addr cSrc), addr srcLen, addr err)
  discard clBuildProgram(prog, 1, addr device, "-cl-mad-enable -cl-fast-relaxed-math", nil, nil)

  var kQ2 = clCreateKernel(prog, "k_q2k_bench", addr err)
  var kI2 = clCreateKernel(prog, "k_i2s_bench", addr err)

  echo "[+] Shaders de Benchmark RDNA2 compilados com sucesso!"

  # 1. Benchmark Gemma 4 E2B Matriz Gate (1536 -> 6144)
  let gIn: int32 = 1536
  let gOut: int32 = 6144
  let gBytes = int(gOut) * (gIn div 256) * 84
  var gW = newSeq[uint8](gBytes)
  var gWBuf = clCreateBuffer(context, CL_MEM_READ_ONLY or CL_MEM_COPY_HOST_PTR, csize_t(gBytes), addr gW[0], addr err)
  var gXBuf = clCreateBuffer(context, CL_MEM_READ_WRITE, csize_t(gIn * 4), nil, addr err)
  var gYBuf = clCreateBuffer(context, CL_MEM_READ_WRITE, csize_t(gOut * 4), nil, addr err)
  discard clSetKernelArg(kQ2, 0, csize_t(sizeof(cl_mem)), addr gYBuf)
  discard clSetKernelArg(kQ2, 1, csize_t(sizeof(cl_mem)), addr gXBuf)
  discard clSetKernelArg(kQ2, 2, csize_t(sizeof(cl_mem)), addr gWBuf)
  discard clSetKernelArg(kQ2, 3, csize_t(sizeof(int32)), addr gOut)
  discard clSetKernelArg(kQ2, 4, csize_t(sizeof(int32)), addr gIn)
  var gWave: csize_t = csize_t(gOut * 32)
  var lWave: csize_t = 32
  discard clEnqueueNDRangeKernel(queue, kQ2, 1, nil, addr gWave, addr lWave, 0, nil, nil)
  discard clFinish(queue)

  let runs = 30
  var nsG: uint64 = 0
  for _ in 0 ..< runs:
    var ev: cl_event
    discard clEnqueueNDRangeKernel(queue, kQ2, 1, nil, addr gWave, addr lWave, 0, nil, addr ev)
    discard clFinish(queue)
    var s, e: cl_ulong
    discard clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_START, csize_t(sizeof(cl_ulong)), addr s, nil)
    discard clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_END, csize_t(sizeof(cl_ulong)), addr e, nil)
    nsG += uint64(e - s)
    discard clReleaseEvent(ev)
  let usG = float(nsG div uint64(runs)) / 1000.0

  # 2. Benchmark BitNet 2B Matriz (2560 -> 2560)
  let bIn: int32 = 2560
  let bOut: int32 = 2560
  let bBytes = int(bOut) * (bIn div 128) * 32
  let bScaleBytes = int(bOut) * (bIn div 128) * 4
  var bW = newSeq[uint8](bBytes)
  var bS = newSeq[float32](int(bOut) * (bIn div 128))
  var bWBuf = clCreateBuffer(context, CL_MEM_READ_ONLY or CL_MEM_COPY_HOST_PTR, csize_t(bBytes), addr bW[0], addr err)
  var bSBuf = clCreateBuffer(context, CL_MEM_READ_ONLY or CL_MEM_COPY_HOST_PTR, csize_t(bScaleBytes), addr bS[0], addr err)
  var bXBuf = clCreateBuffer(context, CL_MEM_READ_WRITE, csize_t(bIn * 4), nil, addr err)
  var bYBuf = clCreateBuffer(context, CL_MEM_READ_WRITE, csize_t(bOut * 4), nil, addr err)
  discard clSetKernelArg(kI2, 0, csize_t(sizeof(cl_mem)), addr bYBuf)
  discard clSetKernelArg(kI2, 1, csize_t(sizeof(cl_mem)), addr bXBuf)
  discard clSetKernelArg(kI2, 2, csize_t(sizeof(cl_mem)), addr bWBuf)
  discard clSetKernelArg(kI2, 3, csize_t(sizeof(cl_mem)), addr bSBuf)
  discard clSetKernelArg(kI2, 4, csize_t(sizeof(int32)), addr bOut)
  discard clSetKernelArg(kI2, 5, csize_t(sizeof(int32)), addr bIn)
  var bWave: csize_t = csize_t(bOut * 32)
  discard clEnqueueNDRangeKernel(queue, kI2, 1, nil, addr bWave, addr lWave, 0, nil, nil)
  discard clFinish(queue)

  var nsB: uint64 = 0
  for _ in 0 ..< runs:
    var ev: cl_event
    discard clEnqueueNDRangeKernel(queue, kI2, 1, nil, addr bWave, addr lWave, 0, nil, addr ev)
    discard clFinish(queue)
    var s, e: cl_ulong
    discard clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_START, csize_t(sizeof(cl_ulong)), addr s, nil)
    discard clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_END, csize_t(sizeof(cl_ulong)), addr e, nil)
    nsB += uint64(e - s)
    discard clReleaseEvent(ev)
  let usB = float(nsB div uint64(runs)) / 1000.0

  # 3. Benchmark Falcon3 7B Matriz (3072 -> 3072)
  let fIn: int32 = 3072
  let fOut: int32 = 3072
  let fBytes = int(fOut) * (fIn div 128) * 32
  let fScaleBytes = int(fOut) * (fIn div 128) * 4
  var fW = newSeq[uint8](fBytes)
  var fS = newSeq[float32](int(fOut) * (fIn div 128))
  var fWBuf = clCreateBuffer(context, CL_MEM_READ_ONLY or CL_MEM_COPY_HOST_PTR, csize_t(fBytes), addr fW[0], addr err)
  var fSBuf = clCreateBuffer(context, CL_MEM_READ_ONLY or CL_MEM_COPY_HOST_PTR, csize_t(fScaleBytes), addr fS[0], addr err)
  var fXBuf = clCreateBuffer(context, CL_MEM_READ_WRITE, csize_t(fIn * 4), nil, addr err)
  var fYBuf = clCreateBuffer(context, CL_MEM_READ_WRITE, csize_t(fOut * 4), nil, addr err)
  discard clSetKernelArg(kI2, 0, csize_t(sizeof(cl_mem)), addr fYBuf)
  discard clSetKernelArg(kI2, 1, csize_t(sizeof(cl_mem)), addr fXBuf)
  discard clSetKernelArg(kI2, 2, csize_t(sizeof(cl_mem)), addr fWBuf)
  discard clSetKernelArg(kI2, 3, csize_t(sizeof(cl_mem)), addr fSBuf)
  discard clSetKernelArg(kI2, 4, csize_t(sizeof(int32)), addr fOut)
  discard clSetKernelArg(kI2, 5, csize_t(sizeof(int32)), addr fIn)
  var fWave: csize_t = csize_t(fOut * 32)
  discard clEnqueueNDRangeKernel(queue, kI2, 1, nil, addr fWave, addr lWave, 0, nil, nil)
  discard clFinish(queue)

  var nsF: uint64 = 0
  for _ in 0 ..< runs:
    var ev: cl_event
    discard clEnqueueNDRangeKernel(queue, kI2, 1, nil, addr fWave, addr lWave, 0, nil, addr ev)
    discard clFinish(queue)
    var s, e: cl_ulong
    discard clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_START, csize_t(sizeof(cl_ulong)), addr s, nil)
    discard clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_END, csize_t(sizeof(cl_ulong)), addr e, nil)
    nsF += uint64(e - s)
    discard clReleaseEvent(ev)
  let usF = float(nsF div uint64(runs)) / 1000.0

  echo "\n================================================================================"
  echo "         RESULTADO DO BENCHMARK CRUZADO DE SILÍCIO NA AMD RX 6600               "
  echo "================================================================================"
  echo fmt"1. Gemma 4 E2B (Q2_K 1536x6144 - 9.4M pesos):   {usG:.2f} µs ({usG/1000.0:.4f} ms) | Silício: {1000.0/(usG/1000.0*7.0*35.0):.1f} tok/s"
  echo fmt"2. BitNet 2B   (I2_S 2560x2560 - 6.5M pesos):   {usB:.2f} µs ({usB/1000.0:.4f} ms) | Silício: {1000.0/(usB/1000.0*7.0*30.0):.1f} tok/s"
  echo fmt"3. Falcon3 7B  (I2_S 3072x3072 - 9.4M pesos):   {usF:.2f} µs ({usF/1000.0:.4f} ms) | Silício: {1000.0/(usF/1000.0*7.0*28.0):.1f} tok/s"
  echo "================================================================================"

main()
