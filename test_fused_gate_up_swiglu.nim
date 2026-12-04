import opencl_wrapper, src/gguf_reader
import std/[streams, strformat, monotimes, times, os, tables]

proc main() =
  echo "================================================================================"
  echo "   TESTE DE FUSÃO WAVE32: GATE + UP + SWIGLU EM UM ÚNICO KERNEL NA RX 6600      "
  echo "================================================================================"

  let modelPath = "models/gemma-4-e2b-Q2_K.gguf"
  if not fileExists(modelPath): quit(1)
  let mi = inspectLlamaGguf(modelPath)
  let gateTensor = mi.tensors["blk.0.ffn_gate.weight"]
  let upTensor   = mi.tensors["blk.0.ffn_up.weight"]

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

// Kernel Fundido: Calcula Gate e Up simultaneamente e grava o SwiGLU diretamente!
__kernel __attribute__((reqd_work_group_size(32, 1, 1)))
void k_fused_gate_up_swiglu(
    __global float* act_out,
    __global const float* x,
    __global const uchar* weights_vram,
    ulong gate_offset,
    ulong up_offset,
    int out_dim,
    int in_dim
) {
    int row = get_group_id(0);
    if (row >= out_dim) return;

    int tid = get_local_id(0); // 0 .. 31
    int b_sub = tid >> 4;      // 0 ou 1
    int is    = tid & 15;      // 0 .. 15

    int blocks_per_row = in_dim / 256;
    ulong row_stride = (ulong)blocks_per_row * 84ul;
    __global const uchar* g_row_ptr = weights_vram + gate_offset + (ulong)row * row_stride;
    __global const uchar* u_row_ptr = weights_vram + up_offset   + (ulong)row * row_stride;

    float sum_g = 0.0f;
    float sum_u = 0.0f;

    for (int b = 0; b < blocks_per_row; b += 2) {
        int cur_b = b + b_sub;
        if (cur_b < blocks_per_row) {
            __global const uchar* g_blk = g_row_ptr + (ulong)cur_b * 84ul;
            __global const uchar* u_blk = u_row_ptr + (ulong)cur_b * 84ul;

            // Escalas Gate
            ushort gd_raw  = (ushort)g_blk[80] | ((ushort)g_blk[81] << 8);
            ushort gm_raw  = (ushort)g_blk[82] | ((ushort)g_blk[83] << 8);
            float gd       = half_to_float(gd_raw);
            float gm       = half_to_float(gm_raw);
            uchar g_sc     = g_blk[is];
            float g_dl     = gd * (float)(g_sc & 0x0F);
            float g_ml     = gm * (float)(g_sc >> 4);

            // Escalas Up
            ushort ud_raw  = (ushort)u_blk[80] | ((ushort)u_blk[81] << 8);
            ushort um_raw  = (ushort)u_blk[82] | ((ushort)u_blk[83] << 8);
            float ud       = half_to_float(ud_raw);
            float um       = half_to_float(um_raw);
            uchar u_sc     = u_blk[is];
            float u_dl     = ud * (float)(u_sc & 0x0F);
            float u_ml     = um * (float)(u_sc >> 4);

            // Cargas uint32 coalescidas
            uint g_qval = ((__global const uint*)(g_blk + 16))[is];
            uint u_qval = ((__global const uint*)(u_blk + 16))[is];

            int x_offset = cur_b * 256 + is * 16;

            #pragma unroll 4
            for (int k = 0; k < 4; k++) {
                uchar gq = (uchar)((g_qval >> (k * 8)) & 0xFF);
                uchar uq = (uchar)((u_qval >> (k * 8)) & 0xFF);

                float x0 = x[x_offset + k * 4 + 0];
                float x1 = x[x_offset + k * 4 + 1];
                float x2 = x[x_offset + k * 4 + 2];
                float x3 = x[x_offset + k * 4 + 3];

                sum_g += (g_dl * (float)(gq & 0x03) - g_ml) * x0;
                sum_g += (g_dl * (float)((gq >> 2) & 0x03) - g_ml) * x1;
                sum_g += (g_dl * (float)((gq >> 4) & 0x03) - g_ml) * x2;
                sum_g += (g_dl * (float)((gq >> 6) & 0x03) - g_ml) * x3;

                sum_u += (u_dl * (float)(uq & 0x03) - u_ml) * x0;
                sum_u += (u_dl * (float)((uq >> 2) & 0x03) - u_ml) * x1;
                sum_u += (u_dl * (float)((uq >> 4) & 0x03) - u_ml) * x2;
                sum_u += (u_dl * (float)((uq >> 6) & 0x03) - u_ml) * x3;
            }
        }
    }

    __local float lmem_g[32];
    __local float lmem_u[32];
    lmem_g[tid] = sum_g;
    lmem_u[tid] = sum_u;
    barrier(CLK_LOCAL_MEM_FENCE);

    if (tid < 16) {
        lmem_g[tid] += lmem_g[tid + 16];
        lmem_u[tid] += lmem_u[tid + 16];
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (tid < 8) {
        lmem_g[tid] += lmem_g[tid + 8];
        lmem_u[tid] += lmem_u[tid + 8];
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (tid < 4) {
        lmem_g[tid] += lmem_g[tid + 4];
        lmem_u[tid] += lmem_u[tid + 4];
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (tid < 2) {
        lmem_g[tid] += lmem_g[tid + 2];
        lmem_u[tid] += lmem_u[tid + 2];
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (tid == 0) {
        float final_g = lmem_g[0] + lmem_g[1];
        float final_u = lmem_u[0] + lmem_u[1];
        // SwiGLU: final_g / (1.0 + native_exp(-final_g)) * final_u
        float sw = final_g / (1.0f + native_exp(-final_g));
        act_out[row] = sw * final_u;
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

  var kFused = clCreateKernel(prog, "k_fused_gate_up_swiglu", addr err)

  let inDim: int32 = int32(gateTensor.dims[0])   # 1536
  let outDim: int32 = int32(gateTensor.dims[1])  # 6144
  let blocksPerRow = inDim div 256
  let tensorBytes = int(outDim) * blocksPerRow * 84

  # Carrega ambos os tensores Gate e Up do arquivo
  let fs = newFileStream(modelPath, fmRead)
  var rawWeights = newSeq[uint8](tensorBytes * 2)

  fs.setPosition(int(mi.dataOffset + gateTensor.offset))
  discard fs.readData(addr rawWeights[0], tensorBytes)

  fs.setPosition(int(mi.dataOffset + upTensor.offset))
  discard fs.readData(addr rawWeights[tensorBytes], tensorBytes)
  fs.close()

  var wBuf = clCreateBuffer(context, CL_MEM_READ_ONLY or CL_MEM_COPY_HOST_PTR, csize_t(tensorBytes * 2), addr rawWeights[0], addr err)
  var xBuf = clCreateBuffer(context, CL_MEM_READ_WRITE, csize_t(inDim * 4), nil, addr err)
  var actBuf = clCreateBuffer(context, CL_MEM_READ_WRITE, csize_t(outDim * 4), nil, addr err)

  var xHost = newSeq[float32](inDim)
  for i in 0 ..< inDim: xHost[i] = 1.0f / float32(inDim)
  discard clEnqueueWriteBuffer(queue, xBuf, 1, 0, csize_t(inDim * 4), addr xHost[0], 0, nil, nil)

  var gateOff: uint64 = 0
  var upOff: uint64 = uint64(tensorBytes)
  var inDimArg = inDim
  var outDimArg = outDim

  discard clSetKernelArg(kFused, 0, csize_t(sizeof(cl_mem)), addr actBuf)
  discard clSetKernelArg(kFused, 1, csize_t(sizeof(cl_mem)), addr xBuf)
  discard clSetKernelArg(kFused, 2, csize_t(sizeof(cl_mem)), addr wBuf)
  discard clSetKernelArg(kFused, 3, csize_t(sizeof(uint64)), addr gateOff)
  discard clSetKernelArg(kFused, 4, csize_t(sizeof(uint64)), addr upOff)
  discard clSetKernelArg(kFused, 5, csize_t(sizeof(int32)), addr outDimArg)
  discard clSetKernelArg(kFused, 6, csize_t(sizeof(int32)), addr inDimArg)

  var gWave: csize_t = csize_t(outDim * 32)
  var lWave: csize_t = 32

  # Warmup
  discard clEnqueueNDRangeKernel(queue, kFused, 1, nil, addr gWave, addr lWave, 0, nil, nil)
  discard clFinish(queue)

  # Profiling
  let runs = 50
  var nsFused: uint64 = 0
  for _ in 0 ..< runs:
    var ev: cl_event
    discard clEnqueueNDRangeKernel(queue, kFused, 1, nil, addr gWave, addr lWave, 0, nil, addr ev)
    discard clFinish(queue)
    var s, e: cl_ulong
    discard clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_START, csize_t(sizeof(cl_ulong)), addr s, nil)
    discard clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_END, csize_t(sizeof(cl_ulong)), addr e, nil)
    nsFused += uint64(e - s)
    discard clReleaseEvent(ev)
  let usFused = float(nsFused div uint64(runs)) / 1000.0

  echo fmt"[+] Kernel Fundido (Gate + Up + SwiGLU): {usFused:.2f} µs ({usFused / 1000.0:.4f} ms)"
  echo fmt"[+] Antes: Gate (30.4 µs) + Up (24.8 µs) + SwiGLU (1.1 µs) = 56.3 µs"
  echo fmt"[+] Aceleração Silício: {56.3 / usFused:.2f}x mais rápido!"
  echo fmt"[+] Redução de Despachos: 3 kernels substituídos por apenas 1 kernel!"

main()
