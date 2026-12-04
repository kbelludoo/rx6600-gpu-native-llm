import opencl_wrapper, src/gguf_reader
import std/[streams, strformat, monotimes, times, os, tables]

proc main() =
  echo "================================================================================"
  echo "        TESTE DE FUSÃO Q + K PROJECTION (2304 LINHAS) NA RX 6600                "
  echo "================================================================================"

  let modelPath = "models/gemma-4-e2b-Q2_K.gguf"
  if not fileExists(modelPath): quit(1)
  let mi = inspectLlamaGguf(modelPath)
  let qTensor = mi.tensors["blk.0.attn_q.weight"]
  let kTensor = mi.tensors["blk.0.attn_k.weight"]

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

// Kernel Fundido Q + K: 2304 Linhas Totais (0..2047: Q, 2048..2303: K)
__kernel __attribute__((reqd_work_group_size(32, 1, 1)))
void k_matmul_qk_fused(
    __global float* q_out,
    __global float* k_out,
    __global const float* x,
    __global const uchar* weights_vram,
    ulong q_offset,
    ulong k_offset,
    int q_rows,
    int k_rows,
    int in_dim
) {
    int gid = get_group_id(0);
    if (gid >= (q_rows + k_rows)) return;

    int tid   = get_local_id(0);
    int b_sub = tid >> 4;
    int is    = tid & 15;

    int blocks_per_row = in_dim / 256;
    ulong row_stride = (ulong)blocks_per_row * 84ul;

    ulong cur_offset;
    int cur_row;
    bool is_q = (gid < q_rows);

    if (is_q) {
        cur_offset = q_offset;
        cur_row    = gid;
    } else {
        cur_offset = k_offset;
        cur_row    = gid - q_rows;
    }

    __global const uchar* row_ptr = weights_vram + cur_offset + (ulong)cur_row * row_stride;

    float my_sum = 0.0f;

    for (int b = 0; b < blocks_per_row; b += 2) {
        int cur_b = b + b_sub;
        if (cur_b < blocks_per_row) {
            __global const uchar* block_ptr = row_ptr + (ulong)cur_b * 84ul;

            ushort d_raw    = (ushort)block_ptr[80] | ((ushort)block_ptr[81] << 8);
            ushort dmin_raw = (ushort)block_ptr[82] | ((ushort)block_ptr[83] << 8);
            float d    = half_to_float(d_raw);
            float dmin = half_to_float(dmin_raw);

            uchar sc_byte = block_ptr[is];
            float dl = d * (float)(sc_byte & 0x0F);
            float ml = dmin * (float)(sc_byte >> 4);

            __global const uint* qs32 = (__global const uint*)(block_ptr + 16);
            uint q_val = qs32[is];

            int x_offset = cur_b * 256 + is * 16;

            #pragma unroll 4
            for (int k = 0; k < 4; k++) {
                uchar q_byte = (uchar)((q_val >> (k * 8)) & 0xFF);
                my_sum += (dl * (float)(q_byte & 0x03) - ml) * x[x_offset + k * 4 + 0];
                my_sum += (dl * (float)((q_byte >> 2) & 0x03) - ml) * x[x_offset + k * 4 + 1];
                my_sum += (dl * (float)((q_byte >> 4) & 0x03) - ml) * x[x_offset + k * 4 + 2];
                my_sum += (dl * (float)((q_byte >> 6) & 0x03) - ml) * x[x_offset + k * 4 + 3];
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

    if (tid == 0) {
        float res = lmem[0] + lmem[1];
        if (is_q) {
            q_out[cur_row] = res;
        } else {
            k_out[cur_row] = res;
        }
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
    echo "[!] Erro Build QK:\n", log
    quit(1)

  var kFusedQK = clCreateKernel(prog, "k_matmul_qk_fused", addr err)

  let inDim: int32 = 1536
  let qRows: int32 = 2048
  let kRows: int32 = 256
  let totalRows: int32 = qRows + kRows # 2304

  let qBytes = int(qRows) * (inDim div 256) * 84
  let kBytes = int(kRows) * (inDim div 256) * 84

  let fs = newFileStream(modelPath, fmRead)
  var rawWeights = newSeq[uint8](qBytes + kBytes)
  fs.setPosition(int(mi.dataOffset + qTensor.offset))
  discard fs.readData(addr rawWeights[0], qBytes)
  fs.setPosition(int(mi.dataOffset + kTensor.offset))
  discard fs.readData(addr rawWeights[qBytes], kBytes)
  fs.close()

  var wBuf = clCreateBuffer(context, CL_MEM_READ_ONLY or CL_MEM_COPY_HOST_PTR, csize_t(qBytes + kBytes), addr rawWeights[0], addr err)
  var xBuf = clCreateBuffer(context, CL_MEM_READ_WRITE, csize_t(inDim * 4), nil, addr err)
  var qBuf = clCreateBuffer(context, CL_MEM_READ_WRITE, csize_t(qRows * 4), nil, addr err)
  var kBuf = clCreateBuffer(context, CL_MEM_READ_WRITE, csize_t(kRows * 4), nil, addr err)

  var xHost = newSeq[float32](inDim)
  for i in 0 ..< inDim: xHost[i] = 1.0f / float32(inDim)
  discard clEnqueueWriteBuffer(queue, xBuf, 1, 0, csize_t(inDim * 4), addr xHost[0], 0, nil, nil)

  var qOff: uint64 = 0
  var kOff: uint64 = uint64(qBytes)
  var qRowsArg = qRows
  var kRowsArg = kRows
  var inDimArg = inDim

  discard clSetKernelArg(kFusedQK, 0, csize_t(sizeof(cl_mem)), addr qBuf)
  discard clSetKernelArg(kFusedQK, 1, csize_t(sizeof(cl_mem)), addr kBuf)
  discard clSetKernelArg(kFusedQK, 2, csize_t(sizeof(cl_mem)), addr xBuf)
  discard clSetKernelArg(kFusedQK, 3, csize_t(sizeof(cl_mem)), addr wBuf)
  discard clSetKernelArg(kFusedQK, 4, csize_t(sizeof(uint64)), addr qOff)
  discard clSetKernelArg(kFusedQK, 5, csize_t(sizeof(uint64)), addr kOff)
  discard clSetKernelArg(kFusedQK, 6, csize_t(sizeof(int32)), addr qRowsArg)
  discard clSetKernelArg(kFusedQK, 7, csize_t(sizeof(int32)), addr kRowsArg)
  discard clSetKernelArg(kFusedQK, 8, csize_t(sizeof(int32)), addr inDimArg)

  var gWave: csize_t = csize_t(totalRows * 32)
  var lWave: csize_t = 32

  # Warmup
  discard clEnqueueNDRangeKernel(queue, kFusedQK, 1, nil, addr gWave, addr lWave, 0, nil, nil)
  discard clFinish(queue)

  # Profiling
  let runs = 50
  var nsTotal: uint64 = 0
  for _ in 0 ..< runs:
    var ev: cl_event
    discard clEnqueueNDRangeKernel(queue, kFusedQK, 1, nil, addr gWave, addr lWave, 0, nil, addr ev)
    discard clFinish(queue)
    var s, e: cl_ulong
    discard clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_START, csize_t(sizeof(cl_ulong)), addr s, nil)
    discard clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_END, csize_t(sizeof(cl_ulong)), addr e, nil)
    nsTotal += uint64(e - s)
    discard clReleaseEvent(ev)
  let usFused = float(nsTotal div uint64(runs)) / 1000.0

  echo fmt"[+] Kernel Fundido Q + K (2304 Linhas): {usFused:.2f} µs ({usFused / 1000.0:.4f} ms)"
  echo fmt"[+] Economia: 35 despachos de kernel eliminados por token!"

main()
