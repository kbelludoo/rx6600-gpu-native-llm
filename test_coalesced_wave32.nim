import opencl_wrapper, src/gguf_reader
import std/[streams, strformat, monotimes, times, os, tables]

proc main() =
  echo "================================================================================"
  echo "      TESTE DE COALESCÊNCIA DE MEMÓRIA E VETORIZAÇÃO UINT NA RX 6600            "
  echo "================================================================================"

  let modelPath = "models/gemma-4-e2b-Q2_K.gguf"
  if not fileExists(modelPath): quit(1)
  let mi = inspectLlamaGguf(modelPath)
  let gateTensor = mi.tensors["blk.0.ffn_gate.weight"]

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

  # Kernel Coalescido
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

// Versão A: Atual
__kernel __attribute__((reqd_work_group_size(32, 1, 1)))
void k_matmul_q2_k_current(
    __global float* y,
    __global const float* x,
    __global const uchar* weights_vram,
    ulong byte_offset,
    int out_dim,
    int in_dim
) {
    int row = get_group_id(0);
    if (row >= out_dim) return;

    int tid = get_local_id(0);
    int is       = tid >> 1;
    int sub_part = tid & 1;

    int blocks_per_row = in_dim / 256;
    ulong row_stride_bytes = (ulong)blocks_per_row * 84ul;
    __global const uchar* row_ptr = weights_vram + byte_offset + (ulong)row * row_stride_bytes;

    float my_sum = 0.0f;

    for (int b = 0; b < blocks_per_row; b++) {
        __global const uchar* block_ptr = row_ptr + (ulong)b * 84ul;
        ushort d_raw    = (ushort)block_ptr[80] | ((ushort)block_ptr[81] << 8);
        ushort dmin_raw = (ushort)block_ptr[82] | ((ushort)block_ptr[83] << 8);
        float d    = half_to_float(d_raw);
        float dmin = half_to_float(dmin_raw);

        __global const uchar* scales_ptr = block_ptr;
        __global const uchar* qs_ptr     = block_ptr + 16;
        int x_base = b * 256;

        uchar sc_byte = scales_ptr[is];
        float d1 = d * (float)(sc_byte & 0x0F);
        float m1 = dmin * (float)(sc_byte >> 4);

        int qs_offset = is * 4 + sub_part * 2;
        int x_offset  = x_base + is * 16 + sub_part * 8;

        #pragma unroll 2
        for (int l = 0; l < 2; l++) {
            uchar q = qs_ptr[qs_offset + l];
            my_sum += (d1 * (float)(q & 0x03) - m1) * x[x_offset + l * 4 + 0];
            my_sum += (d1 * (float)((q >> 2) & 0x03) - m1) * x[x_offset + l * 4 + 1];
            my_sum += (d1 * (float)((q >> 4) & 0x03) - m1) * x[x_offset + l * 4 + 2];
            my_sum += (d1 * (float)((q >> 6) & 0x03) - m1) * x[x_offset + l * 4 + 3];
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
        y[row] = lmem[0] + lmem[1];
    }
}

// Versão B: 2 Blocos Concorrentes (Threads 0..15 cuidam do bloco b, Threads 16..31 cuidam do bloco b+1)
// Cargas de 32-bits (uint) Coalescidas!
__kernel __attribute__((reqd_work_group_size(32, 1, 1)))
void k_matmul_q2_k_coalesced(
    __global float* y,
    __global const float* x,
    __global const uchar* weights_vram,
    ulong byte_offset,
    int out_dim,
    int in_dim
) {
    int row = get_group_id(0);
    if (row >= out_dim) return;

    int tid = get_local_id(0); // 0 .. 31
    int b_sub = tid >> 4;      // 0 para threads 0..15, 1 para threads 16..31
    int is    = tid & 15;      // 0 .. 15

    int blocks_per_row = in_dim / 256;
    ulong row_stride_bytes = (ulong)blocks_per_row * 84ul;
    __global const uchar* row_ptr = weights_vram + byte_offset + (ulong)row * row_stride_bytes;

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

            // Carrega 32 BITS de uma vez só da VRAM!
            __global const uint* qs32 = (__global const uint*)(block_ptr + 16);
            uint q_val = qs32[is];

            int x_offset = cur_b * 256 + is * 16;

            // Descompacta 4 bytes = 16 pesos diretamente dos registradores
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
    echo "[!] Erro Build:\n", log
    quit(1)

  var kCur = clCreateKernel(prog, "k_matmul_q2_k_current", addr err)
  var kCoalesced = clCreateKernel(prog, "k_matmul_q2_k_coalesced", addr err)

  let inDim: int32 = int32(gateTensor.dims[0])   # 1536
  let outDim: int32 = int32(gateTensor.dims[1])  # 6144
  let blocksPerRow = inDim div 256
  let tensorBytes = int(outDim) * blocksPerRow * 84

  let fs = newFileStream(modelPath, fmRead)
  fs.setPosition(int(mi.dataOffset + gateTensor.offset))
  var rawWeights = newSeq[uint8](tensorBytes)
  discard fs.readData(addr rawWeights[0], tensorBytes)
  fs.close()

  var wBuf = clCreateBuffer(context, CL_MEM_READ_ONLY or CL_MEM_COPY_HOST_PTR, csize_t(tensorBytes), addr rawWeights[0], addr err)
  var xBuf = clCreateBuffer(context, CL_MEM_READ_WRITE, csize_t(inDim * 4), nil, addr err)
  var yBuf1 = clCreateBuffer(context, CL_MEM_READ_WRITE, csize_t(outDim * 4), nil, addr err)
  var yBuf2 = clCreateBuffer(context, CL_MEM_READ_WRITE, csize_t(outDim * 4), nil, addr err)

  var xHost = newSeq[float32](inDim)
  for i in 0 ..< inDim: xHost[i] = 1.0f / float32(inDim)
  discard clEnqueueWriteBuffer(queue, xBuf, 1, 0, csize_t(inDim * 4), addr xHost[0], 0, nil, nil)

  var zeroOffset: uint64 = 0
  var inDimArg = inDim
  var outDimArg = outDim

  # Setup Cur
  discard clSetKernelArg(kCur, 0, csize_t(sizeof(cl_mem)), addr yBuf1)
  discard clSetKernelArg(kCur, 1, csize_t(sizeof(cl_mem)), addr xBuf)
  discard clSetKernelArg(kCur, 2, csize_t(sizeof(cl_mem)), addr wBuf)
  discard clSetKernelArg(kCur, 3, csize_t(sizeof(uint64)), addr zeroOffset)
  discard clSetKernelArg(kCur, 4, csize_t(sizeof(int32)), addr outDimArg)
  discard clSetKernelArg(kCur, 5, csize_t(sizeof(int32)), addr inDimArg)

  # Setup Coalesced
  discard clSetKernelArg(kCoalesced, 0, csize_t(sizeof(cl_mem)), addr yBuf2)
  discard clSetKernelArg(kCoalesced, 1, csize_t(sizeof(cl_mem)), addr xBuf)
  discard clSetKernelArg(kCoalesced, 2, csize_t(sizeof(cl_mem)), addr wBuf)
  discard clSetKernelArg(kCoalesced, 3, csize_t(sizeof(uint64)), addr zeroOffset)
  discard clSetKernelArg(kCoalesced, 4, csize_t(sizeof(int32)), addr outDimArg)
  discard clSetKernelArg(kCoalesced, 5, csize_t(sizeof(int32)), addr inDimArg)

  var gWave: csize_t = csize_t(outDim * 32)
  var lWave: csize_t = 32

  # Warmup
  discard clEnqueueNDRangeKernel(queue, kCur, 1, nil, addr gWave, addr lWave, 0, nil, nil)
  discard clEnqueueNDRangeKernel(queue, kCoalesced, 1, nil, addr gWave, addr lWave, 0, nil, nil)
  discard clFinish(queue)

  # Profile Cur
  let runs = 50
  var nsCur: uint64 = 0
  for _ in 0 ..< runs:
    var ev: cl_event
    discard clEnqueueNDRangeKernel(queue, kCur, 1, nil, addr gWave, addr lWave, 0, nil, addr ev)
    discard clFinish(queue)
    var s, e: cl_ulong
    discard clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_START, csize_t(sizeof(cl_ulong)), addr s, nil)
    discard clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_END, csize_t(sizeof(cl_ulong)), addr e, nil)
    nsCur += uint64(e - s)
    discard clReleaseEvent(ev)
  let usCur = float(nsCur div uint64(runs)) / 1000.0

  # Profile Coalesced
  var nsCoalesced: uint64 = 0
  for _ in 0 ..< runs:
    var ev: cl_event
    discard clEnqueueNDRangeKernel(queue, kCoalesced, 1, nil, addr gWave, addr lWave, 0, nil, addr ev)
    discard clFinish(queue)
    var s, e: cl_ulong
    discard clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_START, csize_t(sizeof(cl_ulong)), addr s, nil)
    discard clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_END, csize_t(sizeof(cl_ulong)), addr e, nil)
    nsCoalesced += uint64(e - s)
    discard clReleaseEvent(ev)
  let usCoalesced = float(nsCoalesced div uint64(runs)) / 1000.0

  # Valida saída
  var y1 = newSeq[float32](outDim)
  var y2 = newSeq[float32](outDim)
  discard clEnqueueReadBuffer(queue, yBuf1, 1, 0, csize_t(outDim * 4), addr y1[0], 0, nil, nil)
  discard clEnqueueReadBuffer(queue, yBuf2, 1, 0, csize_t(outDim * 4), addr y2[0], 0, nil, nil)

  var maxDiff: float32 = 0.0
  for i in 0 ..< outDim:
    let diff = abs(y1[i] - y2[i])
    if diff > maxDiff: maxDiff = diff

  echo fmt"[+] Versão Atual Wave32:            {usCur:.2f} µs"
  echo fmt"[+] Versão Coalescida uint32:       {usCoalesced:.2f} µs"
  echo fmt"[+] Diferença Máxima de Precisão:   {maxDiff:.6f}"
  echo fmt"[+] Ganho de Desempenho:            {usCur / usCoalesced:.2f}x mais rápido!"

main()
