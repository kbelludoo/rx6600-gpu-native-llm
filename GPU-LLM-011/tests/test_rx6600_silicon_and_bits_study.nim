# GPU-LLM-011: Auditoria de Silicio RX 6600 & Estudo Empirico Completo de Bits (1-bit a FP32)
# Mede no hardware real AMD Radeon RX 6600 (gfx1032, 14 WGPs / 28 CUs, Wave32):
#   - Propriedades fisicas, extensoes, subgrupos e barreira cooperativa vs enqueue_kernel
#   - MatMul 4096x4096 (16.777.216 pesos) em 7 precisoes: FP32, FP16, Q8_0, Q4_0, 2-bit, I2_S (1.58-bit), 1-bit Binary
#   - Metricas reais: VRAM (MB), Compressao, Latencia (us), GWeights/s, Bandwidth (GB/s), MSE, L_inf e Cosine Similarity

import opencl_f_wrapper
import std/[strformat, strutils, monotimes, times, math, random, json, os]

const
  CL_DEVICE_MAX_COMPUTE_UNITS = 0x1002'u32
  CL_DEVICE_MAX_WORK_GROUP_SIZE = 0x1004'u32
  CL_DEVICE_MAX_CLOCK_FREQUENCY = 0x100C'u32
  CL_DEVICE_GLOBAL_MEM_CACHE_SIZE = 0x101E'u32
  CL_DEVICE_GLOBAL_MEM_SIZE = 0x101F'u32
  CL_DEVICE_LOCAL_MEM_SIZE = 0x1023'u32
  CL_DEVICE_EXTENSIONS = 0x1030'u32
  CL_DEVICE_OPENCL_C_VERSION = 0x103D'u32
  CL_DEVICE_BOARD_NAME_AMD = 0x4038'u32
  CL_DEVICE_SIMD_PER_COMPUTE_UNIT_AMD = 0x4040'u32
  CL_DEVICE_SIMD_WIDTH_AMD = 0x4041'u32
  CL_DEVICE_WAVEFRONT_WIDTH_AMD = 0x4043'u32
  CL_DEVICE_GFXIP_MAJOR_AMD = 0x404A'u32
  CL_DEVICE_GFXIP_MINOR_AMD = 0x404B'u32

const KERNEL_BITS_SRC = """
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_khr_subgroups : enable

inline float h2f(ushort h) {
    uint sign = ((uint)h & 0x8000u) << 16;
    uint exp  = ((uint)h & 0x7C00u) >> 10;
    uint mant = ((uint)h & 0x03FFu);
    if (exp == 0) {
        if (mant == 0) return as_float(sign);
        while ((mant & 0x0400u) == 0) { mant <<= 1; exp--; }
        exp++; mant &= ~0x0400u;
    } else if (exp == 31) return as_float(sign | 0x7F800000u | (mant << 13));
    exp = exp + (127 - 15);
    return as_float(sign | (exp << 23) | (mant << 13));
}

kernel __attribute__((reqd_work_group_size(128, 1, 1)))
void k_probe_subgroup(global int* out_info) {
    if (get_global_id(0) == 0) {
        out_info[0] = (int)get_sub_group_size();
        out_info[1] = (int)get_num_sub_groups();
    }
}

// 1. FP32 (32 bits/peso) - 2 rows/pair, 16 rows/WG, vload4
kernel __attribute__((reqd_work_group_size(128, 1, 1)))
void k_mm_fp32(global float* y, global const float* x, global const float* w, int out_d, int in_d) {
    local float lr[256];
    int tid = get_local_id(0), rp = tid >> 4, lane = tid & 15;
    int r0 = (get_group_id(0) * 8 + rp) * 2;
    float s0 = 0.0f, s1 = 0.0f;
    if (r0 < out_d) {
        global const float* p0 = w + (ulong)r0 * (ulong)in_d;
        global const float* p1 = p0 + in_d;
        for (int i = lane * 4; i < in_d; i += 64) {
            float4 xv = vload4(0, x + i);
            float4 w0 = vload4(0, p0 + i);
            float4 w1 = vload4(0, p1 + i);
            s0 += w0.s0*xv.s0 + w0.s1*xv.s1 + w0.s2*xv.s2 + w0.s3*xv.s3;
            s1 += w1.s0*xv.s0 + w1.s1*xv.s1 + w1.s2*xv.s2 + w1.s3*xv.s3;
        }
    }
    lr[tid] = s0; lr[128+tid] = s1; barrier(CLK_LOCAL_MEM_FENCE);
    if (lane < 8) { lr[tid] += lr[tid+8]; lr[128+tid] += lr[128+tid+8]; } barrier(CLK_LOCAL_MEM_FENCE);
    if (lane < 4) { lr[tid] += lr[tid+4]; lr[128+tid] += lr[128+tid+4]; } barrier(CLK_LOCAL_MEM_FENCE);
    if (lane < 2) { lr[tid] += lr[tid+2]; lr[128+tid] += lr[128+tid+2]; } barrier(CLK_LOCAL_MEM_FENCE);
    if (lane == 0 && r0 < out_d) { y[r0] = lr[tid]+lr[tid+1]; y[r0+1] = lr[128+tid]+lr[128+tid+1]; }
}

// 2. FP16 (16 bits/peso) - 2 rows/pair, vload8
kernel __attribute__((reqd_work_group_size(128, 1, 1)))
void k_mm_fp16(global float* y, global const float* x, global const ushort* w, int out_d, int in_d) {
    local float lr[256];
    int tid = get_local_id(0), rp = tid >> 4, lane = tid & 15;
    int r0 = (get_group_id(0) * 8 + rp) * 2;
    float s0 = 0.0f, s1 = 0.0f;
    if (r0 < out_d) {
        global const ushort* p0 = w + (ulong)r0 * (ulong)in_d;
        global const ushort* p1 = p0 + in_d;
        for (int i = lane * 8; i < in_d; i += 128) {
            float8 xv = vload8(0, x + i);
            ushort8 w0 = vload8(0, p0 + i);
            ushort8 w1 = vload8(0, p1 + i);
            s0 += h2f(w0.s0)*xv.s0 + h2f(w0.s1)*xv.s1 + h2f(w0.s2)*xv.s2 + h2f(w0.s3)*xv.s3
                + h2f(w0.s4)*xv.s4 + h2f(w0.s5)*xv.s5 + h2f(w0.s6)*xv.s6 + h2f(w0.s7)*xv.s7;
            s1 += h2f(w1.s0)*xv.s0 + h2f(w1.s1)*xv.s1 + h2f(w1.s2)*xv.s2 + h2f(w1.s3)*xv.s3
                + h2f(w1.s4)*xv.s4 + h2f(w1.s5)*xv.s5 + h2f(w1.s6)*xv.s6 + h2f(w1.s7)*xv.s7;
        }
    }
    lr[tid] = s0; lr[128+tid] = s1; barrier(CLK_LOCAL_MEM_FENCE);
    if (lane < 8) { lr[tid] += lr[tid+8]; lr[128+tid] += lr[128+tid+8]; } barrier(CLK_LOCAL_MEM_FENCE);
    if (lane < 4) { lr[tid] += lr[tid+4]; lr[128+tid] += lr[128+tid+4]; } barrier(CLK_LOCAL_MEM_FENCE);
    if (lane < 2) { lr[tid] += lr[tid+2]; lr[128+tid] += lr[128+tid+2]; } barrier(CLK_LOCAL_MEM_FENCE);
    if (lane == 0 && r0 < out_d) { y[r0] = lr[tid]+lr[tid+1]; y[r0+1] = lr[128+tid]+lr[128+tid+1]; }
}

// 3. Q8_0 (8.5 bits/peso: 34B/32) - F2 RDNA2 vload16
kernel __attribute__((reqd_work_group_size(128, 1, 1)))
void k_mm_q8_0(global float* y, global const float* x, global const uchar* w, int out_d, int in_d) {
    local float lr[256];
    int tid = get_local_id(0), rp = tid >> 4, lane = tid & 15;
    int r0 = (get_group_id(0) * 8 + rp) * 2;
    float s0 = 0.0f, s1 = 0.0f;
    if (r0 < out_d) {
        int blocks = in_d >> 5;
        ulong rb = (ulong)blocks * 34ul;
        global const uchar* p0 = w + (ulong)r0 * rb;
        global const uchar* p1 = p0 + rb;
        int bg = lane >> 1, sub = lane & 1;
        for (int b = bg; b < blocks; b += 8) {
            int xb = (b << 5) + (sub << 4);
            float4 x0 = vload4(0, x+xb); float4 x1 = vload4(0, x+xb+4);
            float4 x2 = vload4(0, x+xb+8); float4 x3 = vload4(0, x+xb+12);
            global const uchar* b0 = p0 + (ulong)b * 34ul;
            float d0 = h2f((ushort)b0[0] | ((ushort)b0[1] << 8));
            char16 q0 = vload16(0, (global const char*)(b0 + 2 + sub * 16));
            s0 += d0 * ((float)q0.s0*x0.s0+(float)q0.s1*x0.s1+(float)q0.s2*x0.s2+(float)q0.s3*x0.s3
                      + (float)q0.s4*x1.s0+(float)q0.s5*x1.s1+(float)q0.s6*x1.s2+(float)q0.s7*x1.s3
                      + (float)q0.s8*x2.s0+(float)q0.s9*x2.s1+(float)q0.sa*x2.s2+(float)q0.sb*x2.s3
                      + (float)q0.sc*x3.s0+(float)q0.sd*x3.s1+(float)q0.se*x3.s2+(float)q0.sf*x3.s3);
            global const uchar* b1 = p1 + (ulong)b * 34ul;
            float d1 = h2f((ushort)b1[0] | ((ushort)b1[1] << 8));
            char16 q1 = vload16(0, (global const char*)(b1 + 2 + sub * 16));
            s1 += d1 * ((float)q1.s0*x0.s0+(float)q1.s1*x0.s1+(float)q1.s2*x0.s2+(float)q1.s3*x0.s3
                      + (float)q1.s4*x1.s0+(float)q1.s5*x1.s1+(float)q1.s6*x1.s2+(float)q1.s7*x1.s3
                      + (float)q1.s8*x2.s0+(float)q1.s9*x2.s1+(float)q1.sa*x2.s2+(float)q1.sb*x2.s3
                      + (float)q1.sc*x3.s0+(float)q1.sd*x3.s1+(float)q1.se*x3.s2+(float)q1.sf*x3.s3);
        }
    }
    lr[tid] = s0; lr[128+tid] = s1; barrier(CLK_LOCAL_MEM_FENCE);
    if (lane < 8) { lr[tid] += lr[tid+8]; lr[128+tid] += lr[128+tid+8]; } barrier(CLK_LOCAL_MEM_FENCE);
    if (lane < 4) { lr[tid] += lr[tid+4]; lr[128+tid] += lr[128+tid+4]; } barrier(CLK_LOCAL_MEM_FENCE);
    if (lane < 2) { lr[tid] += lr[tid+2]; lr[128+tid] += lr[128+tid+2]; } barrier(CLK_LOCAL_MEM_FENCE);
    if (lane == 0 && r0 < out_d) { y[r0] = lr[tid]+lr[tid+1]; y[r0+1] = lr[128+tid]+lr[128+tid+1]; }
}

// 4. Q4_0 vectorized (4.5 bits/peso: 2B fp16 scale + 16B nibbles per 32 weights, vload8 + vload4)
kernel __attribute__((reqd_work_group_size(128, 1, 1)))
void k_mm_q4_0(global float* y, global const float* x, global const uchar* w, int out_d, int in_d) {
    local float lr[256];
    int tid = get_local_id(0), rp = tid >> 4, lane = tid & 15;
    int r0 = (get_group_id(0) * 8 + rp) * 2;
    float s0 = 0.0f, s1 = 0.0f;
    if (r0 < out_d) {
        int blocks = in_d >> 5;
        ulong rb = (ulong)blocks * 18ul;
        global const uchar* p0 = w + (ulong)r0 * rb;
        global const uchar* p1 = p0 + rb;
        int bg = lane >> 1, sub = lane & 1;
        for (int b = bg; b < blocks; b += 8) {
            int xb = (b << 5) + (sub << 3);
            float4 xlo0 = vload4(0, x + xb);
            float4 xlo1 = vload4(0, x + xb + 4);
            float4 xhi0 = vload4(0, x + xb + 16);
            float4 xhi1 = vload4(0, x + xb + 20);

            global const uchar* bp0 = p0 + (ulong)b * 18ul;
            float d0 = h2f((ushort)bp0[0] | ((ushort)bp0[1] << 8));
            uchar8 q0 = vload8(0, bp0 + 2 + sub * 8);
            float ls0 =
                ((float)(q0.s0 & 0xF) - 8.0f)*xlo0.s0 + ((float)(q0.s0 >> 4) - 8.0f)*xhi0.s0 +
                ((float)(q0.s1 & 0xF) - 8.0f)*xlo0.s1 + ((float)(q0.s1 >> 4) - 8.0f)*xhi0.s1 +
                ((float)(q0.s2 & 0xF) - 8.0f)*xlo0.s2 + ((float)(q0.s2 >> 4) - 8.0f)*xhi0.s2 +
                ((float)(q0.s3 & 0xF) - 8.0f)*xlo0.s3 + ((float)(q0.s3 >> 4) - 8.0f)*xhi0.s3 +
                ((float)(q0.s4 & 0xF) - 8.0f)*xlo1.s0 + ((float)(q0.s4 >> 4) - 8.0f)*xhi1.s0 +
                ((float)(q0.s5 & 0xF) - 8.0f)*xlo1.s1 + ((float)(q0.s5 >> 4) - 8.0f)*xhi1.s1 +
                ((float)(q0.s6 & 0xF) - 8.0f)*xlo1.s2 + ((float)(q0.s6 >> 4) - 8.0f)*xhi1.s2 +
                ((float)(q0.s7 & 0xF) - 8.0f)*xlo1.s3 + ((float)(q0.s7 >> 4) - 8.0f)*xhi1.s3;
            s0 += d0 * ls0;

            global const uchar* bp1 = p1 + (ulong)b * 18ul;
            float d1 = h2f((ushort)bp1[0] | ((ushort)bp1[1] << 8));
            uchar8 q1 = vload8(0, bp1 + 2 + sub * 8);
            float ls1 =
                ((float)(q1.s0 & 0xF) - 8.0f)*xlo0.s0 + ((float)(q1.s0 >> 4) - 8.0f)*xhi0.s0 +
                ((float)(q1.s1 & 0xF) - 8.0f)*xlo0.s1 + ((float)(q1.s1 >> 4) - 8.0f)*xhi0.s1 +
                ((float)(q1.s2 & 0xF) - 8.0f)*xlo0.s2 + ((float)(q1.s2 >> 4) - 8.0f)*xhi0.s2 +
                ((float)(q1.s3 & 0xF) - 8.0f)*xlo0.s3 + ((float)(q1.s3 >> 4) - 8.0f)*xhi0.s3 +
                ((float)(q1.s4 & 0xF) - 8.0f)*xlo1.s0 + ((float)(q1.s4 >> 4) - 8.0f)*xhi1.s0 +
                ((float)(q1.s5 & 0xF) - 8.0f)*xlo1.s1 + ((float)(q1.s5 >> 4) - 8.0f)*xhi1.s1 +
                ((float)(q1.s6 & 0xF) - 8.0f)*xlo1.s2 + ((float)(q1.s6 >> 4) - 8.0f)*xhi1.s2 +
                ((float)(q1.s7 & 0xF) - 8.0f)*xlo1.s3 + ((float)(q1.s7 >> 4) - 8.0f)*xhi1.s3;
            s1 += d1 * ls1;
        }
    }
    lr[tid] = s0; lr[128+tid] = s1; barrier(CLK_LOCAL_MEM_FENCE);
    if (lane < 8) { lr[tid] += lr[tid+8]; lr[128+tid] += lr[128+tid+8]; } barrier(CLK_LOCAL_MEM_FENCE);
    if (lane < 4) { lr[tid] += lr[tid+4]; lr[128+tid] += lr[128+tid+4]; } barrier(CLK_LOCAL_MEM_FENCE);
    if (lane < 2) { lr[tid] += lr[tid+2]; lr[128+tid] += lr[128+tid+2]; } barrier(CLK_LOCAL_MEM_FENCE);
    if (lane == 0 && r0 < out_d) { y[r0] = lr[tid]+lr[tid+1]; y[r0+1] = lr[128+tid]+lr[128+tid+1]; }
}

// 5. 2-Bit per-32-block vectorized (2.5 bits/peso: 2B fp16 scale + 8B packed via vload4/vload8)
kernel __attribute__((reqd_work_group_size(128, 1, 1)))
void k_mm_2bit_blk(global float* y, global const float* x, global const uchar* w, int out_d, int in_d) {
    local float lr[256];
    int tid = get_local_id(0), rp = tid >> 4, lane = tid & 15;
    int r0 = (get_group_id(0) * 8 + rp) * 2;
    float s0 = 0.0f, s1 = 0.0f;
    if (r0 < out_d) {
        int blocks = in_d >> 5;
        ulong rb = (ulong)blocks * 10ul;
        global const uchar* p0 = w + (ulong)r0 * rb;
        global const uchar* p1 = p0 + rb;
        int bg = lane >> 1, sub = lane & 1;
        for (int b = bg; b < blocks; b += 8) {
            int xb = (b << 5) + (sub << 4);
            float4 x0 = vload4(0, x + xb);
            float4 x1 = vload4(0, x + xb + 4);
            float4 x2 = vload4(0, x + xb + 8);
            float4 x3 = vload4(0, x + xb + 12);

            global const uchar* bp0 = p0 + (ulong)b * 10ul;
            float d0 = h2f((ushort)bp0[0] | ((ushort)bp0[1] << 8));
            uchar4 q0 = vload4(0, bp0 + 2 + sub * 4);
            float ls0 =
                ((float)(q0.s0&3)-1.5f)*x0.s0 + ((float)((q0.s0>>2)&3)-1.5f)*x0.s1 + ((float)((q0.s0>>4)&3)-1.5f)*x0.s2 + ((float)((q0.s0>>6)&3)-1.5f)*x0.s3 +
                ((float)(q0.s1&3)-1.5f)*x1.s0 + ((float)((q0.s1>>2)&3)-1.5f)*x1.s1 + ((float)((q0.s1>>4)&3)-1.5f)*x1.s2 + ((float)((q0.s1>>6)&3)-1.5f)*x1.s3 +
                ((float)(q0.s2&3)-1.5f)*x2.s0 + ((float)((q0.s2>>2)&3)-1.5f)*x2.s1 + ((float)((q0.s2>>4)&3)-1.5f)*x2.s2 + ((float)((q0.s2>>6)&3)-1.5f)*x2.s3 +
                ((float)(q0.s3&3)-1.5f)*x3.s0 + ((float)((q0.s3>>2)&3)-1.5f)*x3.s1 + ((float)((q0.s3>>4)&3)-1.5f)*x3.s2 + ((float)((q0.s3>>6)&3)-1.5f)*x3.s3;
            s0 += d0 * ls0;

            global const uchar* bp1 = p1 + (ulong)b * 10ul;
            float d1 = h2f((ushort)bp1[0] | ((ushort)bp1[1] << 8));
            uchar4 q1 = vload4(0, bp1 + 2 + sub * 4);
            float ls1 =
                ((float)(q1.s0&3)-1.5f)*x0.s0 + ((float)((q1.s0>>2)&3)-1.5f)*x0.s1 + ((float)((q1.s0>>4)&3)-1.5f)*x0.s2 + ((float)((q1.s0>>6)&3)-1.5f)*x0.s3 +
                ((float)(q1.s1&3)-1.5f)*x1.s0 + ((float)((q1.s1>>2)&3)-1.5f)*x1.s1 + ((float)((q1.s1>>4)&3)-1.5f)*x1.s2 + ((float)((q1.s1>>6)&3)-1.5f)*x1.s3 +
                ((float)(q1.s2&3)-1.5f)*x2.s0 + ((float)((q1.s2>>2)&3)-1.5f)*x2.s1 + ((float)((q1.s2>>4)&3)-1.5f)*x2.s2 + ((float)((q1.s2>>6)&3)-1.5f)*x2.s3 +
                ((float)(q1.s3&3)-1.5f)*x3.s0 + ((float)((q1.s3>>2)&3)-1.5f)*x3.s1 + ((float)((q1.s3>>4)&3)-1.5f)*x3.s2 + ((float)((q1.s3>>6)&3)-1.5f)*x3.s3;
            s1 += d1 * ls1;
        }
    }
    lr[tid] = s0; lr[128+tid] = s1; barrier(CLK_LOCAL_MEM_FENCE);
    if (lane < 8) { lr[tid] += lr[tid+8]; lr[128+tid] += lr[128+tid+8]; } barrier(CLK_LOCAL_MEM_FENCE);
    if (lane < 4) { lr[tid] += lr[tid+4]; lr[128+tid] += lr[128+tid+4]; } barrier(CLK_LOCAL_MEM_FENCE);
    if (lane < 2) { lr[tid] += lr[tid+2]; lr[128+tid] += lr[128+tid+2]; } barrier(CLK_LOCAL_MEM_FENCE);
    if (lane == 0 && r0 < out_d) { y[r0] = lr[tid]+lr[tid+1]; y[r0+1] = lr[128+tid]+lr[128+tid+1]; }
}

// 6. I2_S 1.58-bit (2.00 bits/peso: 32B/128 + 1 fp32 scale per tensor, uint coalesced)
kernel __attribute__((reqd_work_group_size(128, 1, 1)))
void k_mm_i2s(global float* y, global const float* x, global const uchar* w, float scale, int out_d, int in_d) {
    local float lr[256];
    int tid = get_local_id(0), rp = tid >> 4, lane = tid & 15;
    int r0 = (get_group_id(0) * 8 + rp) * 2;
    float s0 = 0.0f, s1 = 0.0f;
    if (r0 < out_d) {
        int blocks = in_d >> 7;
        ulong rb = (ulong)blocks * 32ul;
        global const uchar* p0 = w + (ulong)r0 * rb;
        global const uchar* p1 = p0 + rb;
        int sub_b = lane >> 3, gp0 = (lane & 7) << 2;
        for (int b = sub_b; b < blocks; b += 2) {
            int xb = b << 7;
            float4 x0 = vload4(0, x + xb + gp0);
            float4 x1 = vload4(0, x + xb + 32 + gp0);
            float4 x2 = vload4(0, x + xb + 64 + gp0);
            float4 x3 = vload4(0, x + xb + 96 + gp0);
            uint w0 = *(global const uint*)(p0 + (ulong)b * 32ul + (ulong)gp0);
            uchar b00 = (uchar)w0, b01 = (uchar)(w0>>8), b02 = (uchar)(w0>>16), b03 = (uchar)(w0>>24);
            s0 += ((float)((b00>>6)&3)-1.f)*x0.s0 + ((float)((b00>>4)&3)-1.f)*x1.s0 + ((float)((b00>>2)&3)-1.f)*x2.s0 + ((float)(b00&3)-1.f)*x3.s0
                + ((float)((b01>>6)&3)-1.f)*x0.s1 + ((float)((b01>>4)&3)-1.f)*x1.s1 + ((float)((b01>>2)&3)-1.f)*x2.s1 + ((float)(b01&3)-1.f)*x3.s1
                + ((float)((b02>>6)&3)-1.f)*x0.s2 + ((float)((b02>>4)&3)-1.f)*x1.s2 + ((float)((b02>>2)&3)-1.f)*x2.s2 + ((float)(b02&3)-1.f)*x3.s2
                + ((float)((b03>>6)&3)-1.f)*x0.s3 + ((float)((b03>>4)&3)-1.f)*x1.s3 + ((float)((b03>>2)&3)-1.f)*x2.s3 + ((float)(b03&3)-1.f)*x3.s3;
            uint w1 = *(global const uint*)(p1 + (ulong)b * 32ul + (ulong)gp0);
            uchar b10 = (uchar)w1, b11 = (uchar)(w1>>8), b12 = (uchar)(w1>>16), b13 = (uchar)(w1>>24);
            s1 += ((float)((b10>>6)&3)-1.f)*x0.s0 + ((float)((b10>>4)&3)-1.f)*x1.s0 + ((float)((b10>>2)&3)-1.f)*x2.s0 + ((float)(b10&3)-1.f)*x3.s0
                + ((float)((b11>>6)&3)-1.f)*x0.s1 + ((float)((b11>>4)&3)-1.f)*x1.s1 + ((float)((b11>>2)&3)-1.f)*x2.s1 + ((float)(b11&3)-1.f)*x3.s1
                + ((float)((b12>>6)&3)-1.f)*x0.s2 + ((float)((b12>>4)&3)-1.f)*x1.s2 + ((float)((b12>>2)&3)-1.f)*x2.s2 + ((float)(b12&3)-1.f)*x3.s2
                + ((float)((b13>>6)&3)-1.f)*x0.s3 + ((float)((b13>>4)&3)-1.f)*x1.s3 + ((float)((b13>>2)&3)-1.f)*x2.s3 + ((float)(b13&3)-1.f)*x3.s3;
        }
    }
    lr[tid] = s0; lr[128+tid] = s1; barrier(CLK_LOCAL_MEM_FENCE);
    if (lane < 8) { lr[tid] += lr[tid+8]; lr[128+tid] += lr[128+tid+8]; } barrier(CLK_LOCAL_MEM_FENCE);
    if (lane < 4) { lr[tid] += lr[tid+4]; lr[128+tid] += lr[128+tid+4]; } barrier(CLK_LOCAL_MEM_FENCE);
    if (lane < 2) { lr[tid] += lr[tid+2]; lr[128+tid] += lr[128+tid+2]; } barrier(CLK_LOCAL_MEM_FENCE);
    if (lane == 0 && r0 < out_d) { y[r0] = (lr[tid]+lr[tid+1]) * scale; y[r0+1] = (lr[128+tid]+lr[128+tid+1]) * scale; }
}

// 7. 1-Bit Binary vectorized (1.25 bits/peso: 1B/8 + 2B fp16 scale per 64 weights, uint4 bit-parallel)
inline float dot_byte8(uchar b, float4 x0, float4 x1) {
    return ((b & 1u) ? x0.s0 : -x0.s0) + ((b & 2u) ? x0.s1 : -x0.s1) + ((b & 4u) ? x0.s2 : -x0.s2) + ((b & 8u) ? x0.s3 : -x0.s3)
         + ((b & 16u) ? x1.s0 : -x1.s0) + ((b & 32u) ? x1.s1 : -x1.s1) + ((b & 64u) ? x1.s2 : -x1.s2) + ((b & 128u) ? x1.s3 : -x1.s3);
}

kernel __attribute__((reqd_work_group_size(128, 1, 1)))
void k_mm_1bit(global float* y, global const float* x, global const uchar* w, int out_d, int in_d) {
    local float lr[256];
    int tid = get_local_id(0), rp = tid >> 4, lane = tid & 15;
    int r0 = (get_group_id(0) * 8 + rp) * 2;
    float s0 = 0.0f, s1 = 0.0f;
    if (r0 < out_d) {
        int blocks = in_d >> 6; // 64 weights = 10 bytes (2B scale + 8B bits)
        ulong rb = (ulong)blocks * 10ul;
        global const uchar* p0 = w + (ulong)r0 * rb;
        global const uchar* p1 = p0 + rb;
        int bg = lane >> 1, sub = lane & 1; // each sub processes 4 bytes = 32 weights via float4
        for (int b = bg; b < blocks; b += 8) {
            int xb = (b << 6) + (sub << 5);
            float4 x0 = vload4(0, x + xb);      float4 x1 = vload4(0, x + xb + 4);
            float4 x2 = vload4(0, x + xb + 8);  float4 x3 = vload4(0, x + xb + 12);
            float4 x4 = vload4(0, x + xb + 16); float4 x5 = vload4(0, x + xb + 20);
            float4 x6 = vload4(0, x + xb + 24); float4 x7 = vload4(0, x + xb + 28);

            global const uchar* bp0 = p0 + (ulong)b * 10ul;
            float d0 = h2f((ushort)bp0[0] | ((ushort)bp0[1] << 8));
            uchar4 b0 = vload4(0, bp0 + 2 + sub * 4);
            s0 += d0 * (dot_byte8(b0.s0, x0, x1) + dot_byte8(b0.s1, x2, x3) + dot_byte8(b0.s2, x4, x5) + dot_byte8(b0.s3, x6, x7));

            global const uchar* bp1 = p1 + (ulong)b * 10ul;
            float d1 = h2f((ushort)bp1[0] | ((ushort)bp1[1] << 8));
            uchar4 b1 = vload4(0, bp1 + 2 + sub * 4);
            s1 += d1 * (dot_byte8(b1.s0, x0, x1) + dot_byte8(b1.s1, x2, x3) + dot_byte8(b1.s2, x4, x5) + dot_byte8(b1.s3, x6, x7));
        }
    }
    lr[tid] = s0; lr[128+tid] = s1; barrier(CLK_LOCAL_MEM_FENCE);
    if (lane < 8) { lr[tid] += lr[tid+8]; lr[128+tid] += lr[128+tid+8]; } barrier(CLK_LOCAL_MEM_FENCE);
    if (lane < 4) { lr[tid] += lr[tid+4]; lr[128+tid] += lr[128+tid+4]; } barrier(CLK_LOCAL_MEM_FENCE);
    if (lane < 2) { lr[tid] += lr[tid+2]; lr[128+tid] += lr[128+tid+2]; } barrier(CLK_LOCAL_MEM_FENCE);
    if (lane == 0 && r0 < out_d) { y[r0] = lr[tid]+lr[tid+1]; y[r0+1] = lr[128+tid]+lr[128+tid+1]; }
}
"""

proc floatToHalfBits(f: float32): uint16 =
  var u: uint32
  copyMem(addr u, unsafeAddr f, 4)
  let s = uint16((u shr 16) and 0x8000'u32)
  let e = int((u shr 23) and 0xFF'u32) - 127 + 15
  let m = uint16((u shr 13) and 0x03FF'u32)
  if e <= 0: return s
  if e >= 31: return s or 0x7C00'u16
  return s or uint16(e shl 10) or m

proc halfToFloat(h: uint16): float32 =
  let s = (uint32(h) and 0x8000'u32) shl 16
  var e = (uint32(h) and 0x7C00'u32) shr 10
  var m = uint32(h) and 0x03FF'u32
  if e == 0:
    if m == 0:
      copyMem(addr result, unsafeAddr s, 4); return
    while (m and 0x0400'u32) == 0: m = m shl 1; e.dec
    e.inc; m = m and (not 0x0400'u32)
  let u = s or ((e + 112'u32) shl 23) or (m shl 13)
  copyMem(addr result, unsafeAddr u, 4)

proc cosSim(a, b: seq[float32]): float64 =
  var d, na, nb = 0.0
  for i in 0 ..< a.len:
    d += float64(a[i]) * float64(b[i])
    na += float64(a[i]) * float64(a[i])
    nb += float64(b[i]) * float64(b[i])
  result = d / (sqrt(na) * sqrt(nb))

proc main() =
  echo "================================================================================"
  echo "  ESTUDO COMPLETO DE SILICIO & PRECISAO DE BITS — AMD RADEON RX 6600 (gfx1032)"
  echo "================================================================================"
  if not initOpenCL2(): quit(1)
  var np: cl_uint; discard clGetPlatformIDs(0, nil, addr np)
  var ps = newSeq[cl_platform_id](np); discard clGetPlatformIDs(np, addr ps[0], nil)
  var dev: cl_device_id
  for p in ps:
    var nd: cl_uint
    if clGetDeviceIDs(p, CL_DEVICE_TYPE_GPU, 0, nil, addr nd) == CL_SUCCESS and nd > 0:
      var ds = newSeq[cl_device_id](nd); discard clGetDeviceIDs(p, CL_DEVICE_TYPE_GPU, nd, addr ds[0], nil)
      dev = ds[0]; break

  var err: cl_int
  let ctx = clCreateContext(nil, 1, addr dev, nil, nil, addr err)
  let hq = clCreateCommandQueue(ctx, dev, CL_QUEUE_PROFILING_ENABLE, addr err)
  var cSrc = cstring(KERNEL_BITS_SRC); var cL = KERNEL_BITS_SRC.len.csize_t
  let prog = clCreateProgramWithSource(ctx, 1, cast[cstringArray](addr cSrc), addr cL, addr err)
  if clBuildProgram(prog, 1, addr dev, "-cl-std=CL2.0", nil, nil) != CL_SUCCESS:
    var ls: csize_t; discard clGetProgramBuildInfo(prog, dev, CL_PROGRAM_BUILD_LOG, 0, nil, addr ls)
    var lb = newString(ls); discard clGetProgramBuildInfo(prog, dev, CL_PROGRAM_BUILD_LOG, ls, addr lb[0], nil)
    echo lb; quit(1)

  # Probe exact OpenCL subgroup size for WG=128
  let kSg = clCreateKernel(prog, "k_probe_subgroup", addr err)
  let bInfo = clCreateBuffer(ctx, CL_MEM_READ_WRITE, 16, nil, addr err)
  var g128: csize_t = 128; var l128: csize_t = 128
  discard clSetKernelArg(kSg, 0, 8, addr bInfo)
  discard clEnqueueNDRangeKernel(hq, kSg, 1, nil, addr g128, addr l128, 0, nil, nil); discard clFinish(hq)
  var sgInfo: array[2, int32]
  discard clEnqueueReadBuffer(hq, bInfo, 1, 0, 8, addr sgInfo[0], 0, nil, nil)
  echo fmt"[*] SubGroup size in OpenCL 2.0 (WG=128): get_sub_group_size={sgInfo[0]}, num_sub_groups={sgInfo[1]}"

  const
    OUT_D = 16384
    IN_D = 16384
    N = OUT_D * IN_D # 268,435,456 weights (FP32 = 1024 MB; smallest 1-bit = 40 MB)
    ITERS = 32
    MIN_POOL_BYTES = 512 * 1024 * 1024 # 16x RX 6600's 32 MB Infinity Cache!

  echo fmt"[*] Inicializando matriz 16384x16384 ({N} pesos) e referencia CPU FP64..."
  randomize(2026)
  var wFp32 = newSeq[float32](N)
  for i in 0 ..< N:
    let u1 = max(1e-7, rand(1.0)); let u2 = rand(1.0)
    wFp32[i] = float32(sqrt(-2.0 * ln(u1)) * cos(2.0 * PI * u2) * 0.04)
  var x = newSeq[float32](IN_D)
  for i in 0 ..< IN_D: x[i] = float32(rand(2.0) - 1.0)

  var refCpuY = newSeq[float32](OUT_D)
  for r in 0 ..< OUT_D:
    var s = 0.0
    let base = r * IN_D
    for c in 0 ..< IN_D:
      s += float64(wFp32[base + c]) * float64(x[c])
    refCpuY[r] = float32(s)

  # Encode all 6 quantized buffers from exact wFp32
  var wFp16 = newSeq[uint16](N)
  for i in 0 ..< N: wFp16[i] = floatToHalfBits(wFp32[i])

  let blk32 = N div 32
  var wQ8 = newSeq[uint8](blk32 * 34)
  var wQ4 = newSeq[uint8](blk32 * 18)
  var w2b = newSeq[uint8](blk32 * 10)
  for b in 0 ..< blk32:
    var amax = 0.0f
    for k in 0 ..< 32: amax = max(amax, abs(wFp32[b*32 + k]))
    # Q8_0
    let d8 = if amax > 0: amax / 127.0f else: 0.0f
    let dh8 = floatToHalfBits(d8)
    wQ8[b*34] = uint8(dh8 and 0xFF); wQ8[b*34 + 1] = uint8(dh8 shr 8)
    let id8 = if d8 > 0: 1.0f / halfToFloat(dh8) else: 0.0f
    for k in 0 ..< 32:
      let q = clamp(int(round(wFp32[b*32 + k] * id8)), -127, 127)
      wQ8[b*34 + 2 + k] = uint8(int8(q))
    # Q4_0
    let d4 = if amax > 0: amax / 7.0f else: 0.0f
    let dh4 = floatToHalfBits(d4)
    wQ4[b*18] = uint8(dh4 and 0xFF); wQ4[b*18 + 1] = uint8(dh4 shr 8)
    let id4 = if d4 > 0: 1.0f / halfToFloat(dh4) else: 0.0f
    for k in 0 ..< 16:
      let q0 = clamp(int(round(wFp32[b*32 + k] * id4)) + 8, 0, 15)
      let q1 = clamp(int(round(wFp32[b*32 + 16 + k] * id4)) + 8, 0, 15)
      wQ4[b*18 + 2 + k] = uint8(q0 or (q1 shl 4))
    # 2-bit per 32-block
    let d2 = if amax > 0: amax / 1.5f else: 0.0f
    let dh2 = floatToHalfBits(d2)
    w2b[b*10] = uint8(dh2 and 0xFF); w2b[b*10 + 1] = uint8(dh2 shr 8)
    let id2 = if d2 > 0: 1.0f / halfToFloat(dh2) else: 0.0f
    for k in 0 ..< 8:
      var pv = 0'u8
      for j in 0 ..< 4:
        let q = clamp(int(round(wFp32[b*32 + k*4 + j] * id2 + 1.5f)), 0, 3)
        pv = pv or uint8(q shl (j * 2))
      w2b[b*10 + 2 + k] = pv

  # I2_S 1.58-bit: scale = mean(|w|), ternary {-1,0,+1} mapped to {0,1,2} interleaved in 128-elem blocks
  var sumAbs = 0.0
  for v in wFp32: sumAbs += abs(float64(v))
  let i2sScale = float32(sumAbs / float64(N))
  let blk128 = N div 128
  var wI2s = newSeq[uint8](blk128 * 32)
  for b in 0 ..< blk128:
    let base = b * 128
    for gp in 0 ..< 32:
      template tCode(val: float32): uint8 =
        let r = clamp(int(round(val / i2sScale)), -1, 1)
        uint8(r + 1) # -1->0, 0->1, +1->2
      let c0 = tCode(wFp32[base + gp])
      let c1 = tCode(wFp32[base + 32 + gp])
      let c2 = tCode(wFp32[base + 64 + gp])
      let c3 = tCode(wFp32[base + 96 + gp])
      wI2s[b*32 + gp] = (c0 shl 6) or (c1 shl 4) or (c2 shl 2) or c3

  # 1-Bit Binary (64 weights: 2B fp16 scale + 8B bitmask)
  let blk64 = N div 64
  var w1b = newSeq[uint8](blk64 * 10)
  for b in 0 ..< blk64:
    var sa = 0.0f
    for k in 0 ..< 64: sa += abs(wFp32[b*64 + k])
    let dh1 = floatToHalfBits(sa / 64.0f)
    w1b[b*10] = uint8(dh1 and 0xFF); w1b[b*10 + 1] = uint8(dh1 shr 8)
    var bits = 0'u64
    for k in 0 ..< 64:
      if wFp32[b*64 + k] >= 0.0f: bits = bits or (1'u64 shl k)
    copyMem(addr w1b[b*10 + 2], addr bits, 8)

  let bX = clCreateBuffer(ctx, CL_MEM_READ_WRITE, (IN_D*4).csize_t, nil, addr err)
  let bY = clCreateBuffer(ctx, CL_MEM_READ_WRITE, (OUT_D*4).csize_t, nil, addr err)
  discard clEnqueueWriteBuffer(hq, bX, 1, 0, (IN_D*4).csize_t, addr x[0], 0, nil, nil)

  var gGrid: csize_t = (((OUT_D + 15) div 16) * 128).csize_t
  var od = OUT_D.int32; var id = IN_D.int32

  proc runKernel(k: cl_kernel, name: string, bpw: float64, bufPtr: pointer, bufBytes: int, hasScale: bool, refY: seq[float32]): JsonNode =
    let poolCopies = max(2, (MIN_POOL_BYTES + bufBytes - 1) div bufBytes)
    var pool = newSeq[cl_mem](poolCopies)
    pool[0] = clCreateBuffer(ctx, CL_MEM_READ_WRITE, bufBytes.csize_t, nil, addr err)
    doAssert err == CL_SUCCESS, "alloc pool[0] failed for " & name
    discard clEnqueueWriteBuffer(hq, pool[0], 1, 0, bufBytes.csize_t, bufPtr, 0, nil, nil)
    for cIdx in 1 ..< poolCopies:
      pool[cIdx] = clCreateBuffer(ctx, CL_MEM_READ_WRITE, bufBytes.csize_t, nil, addr err)
      doAssert err == CL_SUCCESS, "alloc pool[c] failed for " & name
      discard clEnqueueWriteBuffer(hq, pool[cIdx], 1, 0, bufBytes.csize_t, bufPtr, 0, nil, nil)
    discard clFinish(hq)

    discard clSetKernelArg(k, 0, 8, addr bY)
    discard clSetKernelArg(k, 1, 8, addr bX)
    if hasScale:
      var sc = i2sScale
      discard clSetKernelArg(k, 3, 4, addr sc)
      discard clSetKernelArg(k, 4, 4, addr od)
      discard clSetKernelArg(k, 5, 4, addr id)
    else:
      discard clSetKernelArg(k, 3, 4, addr od)
      discard clSetKernelArg(k, 4, 4, addr id)

    for wIdx in 0 ..< poolCopies:
      var bW = pool[wIdx]
      discard clSetKernelArg(k, 2, 8, addr bW)
      discard clEnqueueNDRangeKernel(hq, k, 1, nil, addr gGrid, addr l128, 0, nil, nil)
    discard clFinish(hq)

    var totalNs = 0'u64
    let wt0 = getMonoTime()
    for it in 0 ..< ITERS:
      var bW = pool[it mod poolCopies]
      discard clSetKernelArg(k, 2, 8, addr bW)
      var ev: cl_event
      discard clEnqueueNDRangeKernel(hq, k, 1, nil, addr gGrid, addr l128, 0, nil, addr ev)
      discard clFinish(hq)
      var stNs, enNs: cl_ulong
      discard clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_START, 8, addr stNs, nil)
      discard clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_END, 8, addr enNs, nil)
      totalNs += (enNs - stNs)
      discard clReleaseEvent(ev)
    let wallUs = float64((getMonoTime() - wt0).inMicroseconds) / float64(ITERS)
    let silUs = float64(totalNs) / (float64(ITERS) * 1000.0)

    var y = newSeq[float32](OUT_D)
    discard clEnqueueReadBuffer(hq, bY, 1, 0, (OUT_D*4).csize_t, addr y[0], 0, nil, nil)
    for cIdx in 0 ..< poolCopies: discard clReleaseMemObject(pool[cIdx])

    var mse = 0.0; var maxD = 0.0; var cs = 1.0
    if refY.len > 0:
      for i in 0 ..< OUT_D:
        let d = abs(float64(y[i]) - float64(refY[i]))
        if d > maxD: maxD = d
        mse += d * d
      mse /= float64(OUT_D)
      cs = cosSim(y, refY)

    let mb = float64(bufBytes) / (1024.0 * 1024.0)
    let poolMb = mb * float64(poolCopies)
    let bwGbs = float64(bufBytes) / (silUs * 1000.0)
    let gweightsSec = float64(N) / (silUs * 1000.0)
    echo fmt"  {name:<16} | {bpw:>5.2f} bpw | {mb:>7.2f} MB (x{poolCopies}={poolMb:>6.0f} MB) | {silUs:>8.1f} us (wall {wallUs:>7.1f}) | {bwGbs:>6.1f} GB/s | {gweightsSec:>6.1f} GW/s | Cos={cs:>8.6f} MSE={mse:.6f}"
    return %*{
      "format": name, "bits_per_weight": bpw, "vram_mb": mb,
      "pool_copies": poolCopies, "pool_vram_mb": poolMb,
      "silicon_us": silUs, "wall_us": wallUs, "bandwidth_gbs": bwGbs,
      "gweights_per_sec": gweightsSec, "cosine_sim": cs, "mse": mse, "linf": maxD
    }

  echo fmt"\nMatriz 16384x16384 ({N} pesos, cyclic pool >= 512 MB > 32 MB Infinity Cache, uniform vectorization):\n"
  let kFp32 = clCreateKernel(prog, "k_mm_fp32", addr err)
  let rFp32 = runKernel(kFp32, "FP32", 32.0, addr wFp32[0], N * 4, false, refCpuY)

  var rows = @[rFp32]
  rows.add(runKernel(clCreateKernel(prog, "k_mm_fp16", addr err), "FP16", 16.0, addr wFp16[0], N * 2, false, refCpuY))
  rows.add(runKernel(clCreateKernel(prog, "k_mm_q8_0", addr err), "Q8_0 (TinyLlama)", 8.5, addr wQ8[0], wQ8.len, false, refCpuY))
  rows.add(runKernel(clCreateKernel(prog, "k_mm_q4_0", addr err), "Q4_0", 4.5, addr wQ4[0], wQ4.len, false, refCpuY))
  rows.add(runKernel(clCreateKernel(prog, "k_mm_2bit_blk", addr err), "2-Bit Blk32", 2.5, addr w2b[0], w2b.len, false, refCpuY))
  rows.add(runKernel(clCreateKernel(prog, "k_mm_i2s", addr err), "I2_S 1.58-bit", 2.0, addr wI2s[0], wI2s.len, true, refCpuY))
  rows.add(runKernel(clCreateKernel(prog, "k_mm_1bit", addr err), "1-Bit Binary", 1.25, addr w1b[0], w1b.len, false, refCpuY))

  let reportJson = %*{
    "device": "AMD Radeon RX 6600 (gfx1032, 14 WGPs / 28 CUs, Wave32)",
    "opencl_subgroup_size_wg128": sgInfo[0],
    "matrix": "16384x16384 (268,435,456 weights, cyclic >= 512 MB uncached pool)",
    "timestamp": $now(),
    "results": rows
  }
  writeFile("GPU-LLM-011/metrics/rx6600_silicon_bits_study.json", pretty(reportJson))
  echo "\n[OK] Estudo completo salvo em GPU-LLM-011/metrics/rx6600_silicon_bits_study.json"

main()
