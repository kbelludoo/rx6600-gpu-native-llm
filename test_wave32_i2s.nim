import opencl_wrapper
import std/[strformat, monotimes, times, os, random]

proc main() =
  echo "================================================================================"
  echo "      TESTE DE SILÍCIO: I2_S TERNÁRIO (1.58-BIT) COM WAVE32 NA RX 6600          "
  echo "         32 Threads por Linha - 1 Bloco de 128 Pesos por Ciclo!                "
  echo "================================================================================"

  let inDim = 2560
  let outDim = 2560
  let numWeights = inDim * outDim # 6.553.600 pesos
  let numBlocks = numWeights div 128
  let bytesWeights = numBlocks * 32
  let bytesScales  = numBlocks * 4

  var rawBytes = newSeq[uint8](bytesWeights)
  for i in 0 ..< bytesWeights:
    rawBytes[i] = 0b01100001'u8 # +1, -1, 0, +1

  var scales = newSeq[float32](numBlocks)
  for i in 0 ..< numBlocks: scales[i] = 0.015f

  var xHost = newSeq[float32](inDim)
  for i in 0 ..< inDim: xHost[i] = 1.0f / float32(inDim)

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
// Kernel Wave32 Ternário I2_S: Cada thread da onda cuida de 1 byte (4 pesos)
__kernel __attribute__((reqd_work_group_size(32, 1, 1)))
void k_matmul_i2s_wave32(
    __global float* y,
    __global const float* x,
    __global const uchar* weights_bytes,
    __global const float* scales,
    int out_dim,
    int in_dim
) {
    int row = get_group_id(0);
    if (row >= out_dim) return;

    int tid = get_local_id(0); // 0 .. 31
    int blocks_per_row = in_dim / 128;
    ulong row_stride_bytes = (ulong)blocks_per_row * 32ul;
    __global const uchar* row_ptr = weights_bytes + (ulong)row * row_stride_bytes;
    int scale_base = row * blocks_per_row;

    float my_sum = 0.0f;

    for (int b = 0; b < blocks_per_row; b++) {
        __global const uchar* block_ptr = row_ptr + (ulong)b * 32ul;
        float scale = scales[scale_base + b];
        int x_base = b * 128;

        uchar byte_val = block_ptr[tid];

        uchar tr0 = (byte_val >> 6) & 0x03;
        float w0 = (float)(tr0 & 1) - (float)((tr0 >> 1) & 1);

        uchar tr1 = (byte_val >> 4) & 0x03;
        float w1 = (float)(tr1 & 1) - (float)((tr1 >> 1) & 1);

        uchar tr2 = (byte_val >> 2) & 0x03;
        float w2 = (float)(tr2 & 1) - (float)((tr2 >> 1) & 1);

        uchar tr3 = byte_val & 0x03;
        float w3 = (float)(tr3 & 1) - (float)((tr3 >> 1) & 1);

        float block_part = w0 * x[x_base + tid] +
                           w1 * x[x_base + 32 + tid] +
                           w2 * x[x_base + 64 + tid] +
                           w3 * x[x_base + 96 + tid];

        my_sum += scale * block_part;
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

    if (tid == 0) {
        y[row] = lmem[0] + lmem[1];
    }
}
"""

  var cSrc = clSource.cstring
  var srcLen = csize_t(clSource.len)
  var prog = clCreateProgramWithSource(context, 1, cast[cstringArray](addr cSrc), addr srcLen, addr err)
  let bStatus = clBuildProgram(prog, 1, addr device, "-cl-mad-enable -cl-fast-relaxed-math", nil, nil)
  if bStatus != CL_SUCCESS:
    var logLen: csize_t = 0
    discard clGetProgramBuildInfo(prog, device, CL_PROGRAM_BUILD_LOG, 0, nil, addr logLen)
    var log = newString(int(logLen))
    discard clGetProgramBuildInfo(prog, device, CL_PROGRAM_BUILD_LOG, logLen, addr log[0], nil)
    echo "[!] Erro Build I2_S Wave32:\n", log
    quit(1)

  var kI2s = clCreateKernel(prog, "k_matmul_i2s_wave32", addr err)

  var wBuf = clCreateBuffer(context, CL_MEM_READ_ONLY or CL_MEM_COPY_HOST_PTR, csize_t(bytesWeights), addr rawBytes[0], addr err)
  var sBuf = clCreateBuffer(context, CL_MEM_READ_ONLY or CL_MEM_COPY_HOST_PTR, csize_t(bytesScales), addr scales[0], addr err)
  var xBuf = clCreateBuffer(context, CL_MEM_READ_WRITE, csize_t(inDim * 4), nil, addr err)
  var yBuf = clCreateBuffer(context, CL_MEM_READ_WRITE, csize_t(outDim * 4), nil, addr err)

  discard clEnqueueWriteBuffer(queue, xBuf, 1, 0, csize_t(inDim * 4), addr xHost[0], 0, nil, nil)

  var outDimArg: int32 = int32(outDim)
  var inDimArg: int32  = int32(inDim)

  discard clSetKernelArg(kI2s, 0, csize_t(sizeof(cl_mem)), addr yBuf)
  discard clSetKernelArg(kI2s, 1, csize_t(sizeof(cl_mem)), addr xBuf)
  discard clSetKernelArg(kI2s, 2, csize_t(sizeof(cl_mem)), addr wBuf)
  discard clSetKernelArg(kI2s, 3, csize_t(sizeof(cl_mem)), addr sBuf)
  discard clSetKernelArg(kI2s, 4, csize_t(sizeof(int32)), addr outDimArg)
  discard clSetKernelArg(kI2s, 5, csize_t(sizeof(int32)), addr inDimArg)

  var gWave: csize_t = csize_t(outDim * 32)
  var lWave: csize_t = 32

  # Warmup
  discard clEnqueueNDRangeKernel(queue, kI2s, 1, nil, addr gWave, addr lWave, 0, nil, nil)
  discard clFinish(queue)

  # Profiling
  let runs = 50
  var nsTotal: uint64 = 0
  for _ in 0 ..< runs:
    var ev: cl_event
    discard clEnqueueNDRangeKernel(queue, kI2s, 1, nil, addr gWave, addr lWave, 0, nil, addr ev)
    discard clFinish(queue)
    var s, e: cl_ulong
    discard clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_START, csize_t(sizeof(cl_ulong)), addr s, nil)
    discard clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_END, csize_t(sizeof(cl_ulong)), addr e, nil)
    nsTotal += uint64(e - s)
    discard clReleaseEvent(ev)
  let usI2s = float(nsTotal div uint64(runs)) / 1000.0

  echo fmt"[+] Matriz I2_S 2560x2560 (6.55 Milhões de Pesos): {usI2s:.2f} µs ({usI2s / 1000.0:.4f} ms)"
  let effectiveGb = (float(bytesWeights + bytesScales) / (usI2s / 1_000_000.0)) / (1024.0 * 1024.0 * 1024.0)
  echo fmt"[+] Largura de Banda Efetiva de Silício: {effectiveGb:.2f} GB/s"
  echo fmt"[+] Throughput Teórico em Modelo 2B Ternário (30 Camadas): {1000.0 / (usI2s / 1000.0 * 7.0 * 30.0):.1f} tokens/s"

main()
