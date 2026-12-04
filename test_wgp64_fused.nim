import opencl_wrapper, src/gguf_reader
import std/[streams, strformat, monotimes, times, os, tables]

proc main() =
  echo "================================================================================"
  echo "    TESTE RDNA2 WGP-64: DUAL-WAVE (2 ONDAS POR WORKGROUP) NA RX 6600           "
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

// Versão WGP-64: 2 Ondas de 32 threads por Workgroup (Mapeamento Nativo para Dual CU do RDNA2)
__kernel __attribute__((reqd_work_group_size(64, 1, 1)))
void k_fused_gate_up_wgp64(
    __global float* act_out,
    __global const float* x,
    __global const uchar* weights_vram,
    ulong gate_offset,
    ulong up_offset,
    int out_dim,
    int in_dim
) {
    int lid = get_local_id(0); // 0 .. 63
    int wave_id = lid >> 5;    // 0 ou 1
    int lane_id = lid & 31;    // 0 .. 31

    int row = get_group_id(0) * 2 + wave_id;
    if (row >= out_dim) return;

    int b_sub = lane_id >> 4; // 0 ou 1
    int is    = lane_id & 15; // 0 .. 15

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

            ushort gd_raw  = (ushort)g_blk[80] | ((ushort)g_blk[81] << 8);
            ushort gm_raw  = (ushort)g_blk[82] | ((ushort)g_blk[83] << 8);
            float gd       = half_to_float(gd_raw);
            float gm       = half_to_float(gm_raw);
            uchar g_sc     = g_blk[is];
            float g_dl     = gd * (float)(g_sc & 0x0F);
            float g_ml     = gm * (float)(g_sc >> 4);

            ushort ud_raw  = (ushort)u_blk[80] | ((ushort)u_blk[81] << 8);
            ushort um_raw  = (ushort)u_blk[82] | ((ushort)u_blk[83] << 8);
            float ud       = half_to_float(ud_raw);
            float um       = half_to_float(um_raw);
            uchar u_sc     = u_blk[is];
            float u_dl     = ud * (float)(u_sc & 0x0F);
            float u_ml     = um * (float)(u_sc >> 4);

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

    __local float lmem_g[64];
    __local float lmem_u[64];
    lmem_g[lid] = sum_g;
    lmem_u[lid] = sum_u;
    barrier(CLK_LOCAL_MEM_FENCE);

    int wave_base = wave_id * 32;

    if (lane_id < 16) {
        lmem_g[wave_base + lane_id] += lmem_g[wave_base + lane_id + 16];
        lmem_u[wave_base + lane_id] += lmem_u[wave_base + lane_id + 16];
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (lane_id < 8) {
        lmem_g[wave_base + lane_id] += lmem_g[wave_base + lane_id + 8];
        lmem_u[wave_base + lane_id] += lmem_u[wave_base + lane_id + 8];
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (lane_id < 4) {
        lmem_g[wave_base + lane_id] += lmem_g[wave_base + lane_id + 4];
        lmem_u[wave_base + lane_id] += lmem_u[wave_base + lane_id + 4];
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (lane_id < 2) {
        lmem_g[wave_base + lane_id] += lmem_g[wave_base + lane_id + 2];
        lmem_u[wave_base + lane_id] += lmem_u[wave_base + lane_id + 2];
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (lane_id == 0) {
        float final_g = lmem_g[wave_base + 0] + lmem_g[wave_base + 1];
        float final_u = lmem_u[wave_base + 0] + lmem_u[wave_base + 1];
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

  var kWgp = clCreateKernel(prog, "k_fused_gate_up_wgp64", addr err)

  let inDim: int32 = int32(gateTensor.dims[0])   # 1536
  let outDim: int32 = int32(gateTensor.dims[1])  # 6144
  let blocksPerRow = inDim div 256
  let tensorBytes = int(outDim) * blocksPerRow * 84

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

  discard clSetKernelArg(kWgp, 0, csize_t(sizeof(cl_mem)), addr actBuf)
  discard clSetKernelArg(kWgp, 1, csize_t(sizeof(cl_mem)), addr xBuf)
  discard clSetKernelArg(kWgp, 2, csize_t(sizeof(cl_mem)), addr wBuf)
  discard clSetKernelArg(kWgp, 3, csize_t(sizeof(uint64)), addr gateOff)
  discard clSetKernelArg(kWgp, 4, csize_t(sizeof(uint64)), addr upOff)
  discard clSetKernelArg(kWgp, 5, csize_t(sizeof(int32)), addr outDimArg)
  discard clSetKernelArg(kWgp, 6, csize_t(sizeof(int32)), addr inDimArg)

  # Para outDim = 6144, com 2 linhas por workgroup: 3072 workgroups * 64 threads = 196608
  var gWgp: csize_t = csize_t((outDim div 2) * 64)
  var lWgp: csize_t = 64

  # Warmup
  discard clEnqueueNDRangeKernel(queue, kWgp, 1, nil, addr gWgp, addr lWgp, 0, nil, nil)
  discard clFinish(queue)

  # Profiling
  let runs = 50
  var nsWgp: uint64 = 0
  for _ in 0 ..< runs:
    var ev: cl_event
    discard clEnqueueNDRangeKernel(queue, kWgp, 1, nil, addr gWgp, addr lWgp, 0, nil, addr ev)
    discard clFinish(queue)
    var s, e: cl_ulong
    discard clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_START, csize_t(sizeof(cl_ulong)), addr s, nil)
    discard clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_END, csize_t(sizeof(cl_ulong)), addr e, nil)
    nsWgp += uint64(e - s)
    discard clReleaseEvent(ev)
  let usWgp = float(nsWgp div uint64(runs)) / 1000.0

  echo fmt"[+] Kernel Dual-Wave WGP-64 (Gate + Up + SwiGLU): {usWgp:.2f} µs ({usWgp / 1000.0:.4f} ms)"
  echo fmt"[+] Throughput WGP-64: {1000.0 / (usWgp / 1000.0 * 35.0):.1f} tokens/s no bloco FFN!"

main()
