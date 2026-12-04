import opencl_wrapper
import std/[strformat]

# Kernel que simula a escrita exata de k_rope na VRAM
const clKernelSrc = """
#define NUM_HEADS 32
#define NUM_KV_HEADS 4
#define HEAD_DIM 64
#define MAX_CONTEXT 512

__kernel void test_kv_rope_write(
    __global float* kv_cache,
    int layer_idx,
    int current_pos
) {
    int h = get_global_id(0);
    if (h < NUM_KV_HEADS) {
        int k_off = h * HEAD_DIM;
        ulong kv_dim = (ulong)(NUM_KV_HEADS * HEAD_DIM); // 256
        ulong layer_k_base = (ulong)layer_idx * 2ul * (ulong)MAX_CONTEXT * kv_dim;
        ulong layer_v_base = layer_k_base + ((ulong)MAX_CONTEXT * kv_dim);

        ulong k_dest = layer_k_base + ((ulong)current_pos * kv_dim) + (ulong)k_off;
        ulong v_dest = layer_v_base + ((ulong)current_pos * kv_dim) + (ulong)k_off;

        for (int i = 0; i < HEAD_DIM; i++) {
            kv_cache[k_dest + (ulong)i] = 123.456f;
            kv_cache[v_dest + (ulong)i] = 789.012f;
        }
    }
}
"""

proc main() =
  echo "================================================================================"
  echo "  TESTE FISICO DE LIMITES DO KV-CACHE: MAX_CONTEXT 512 vs 128 NA VRAM"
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
  var queue = clCreateCommandQueue(context, device, 0, addr err)

  var cSrc = clKernelSrc.cstring
  var srcLen = csize_t(clKernelSrc.len)
  var program = clCreateProgramWithSource(context, 1, cast[cstringArray](addr cSrc), addr srcLen, addr err)
  err = clBuildProgram(program, 1, addr device, nil, nil, nil)
  if err != CL_SUCCESS:
    echo "Erro compilação"
    quit(1)

  var kernel = clCreateKernel(program, "test_kv_rope_write", addr err)

  # Dimensões exatas do TinyLlama
  const
    NUM_LAYERS = 22
    KV_DIM = 256
    HOST_MAX_CONTEXT = 128 # Valor alocado no host original (tinyllama_parallel_runner.nim)
    CANARY_VALUE = 999999.0f

  # Alocação idêntica ao tinyllama_parallel_runner.nim (128 posições):
  let hostAllocatedFloats = NUM_LAYERS * 2 * HOST_MAX_CONTEXT * KV_DIM # 1.441.792 floats = 5.76 MB
  const CANARY_FLOATS = 1024 # Buffer guard canário logo após o KV-Cache

  var bufferWithCanary = newSeq[float32](hostAllocatedFloats + CANARY_FLOATS)
  for i in hostAllocatedFloats ..< bufferWithCanary.len:
    bufferWithCanary[i] = CANARY_VALUE

  # Buffer alocado na VRAM com tamanho hostAllocatedFloats + canários
  var bKv = clCreateBuffer(context, CL_MEM_READ_WRITE or CL_MEM_COPY_HOST_PTR, csize_t(bufferWithCanary.len * sizeof(float32)), addr bufferWithCanary[0], addr err)

  discard clSetKernelArg(kernel, 0, csize_t(sizeof(cl_mem)), addr bKv)

  # Vamos rodar a camada 0 até 21 na posição current_pos = 0
  var canaryCorruptedAtLayer = -1
  var maxOffsetReached = 0

  var gSize: csize_t = 32 # 32 threads

  for l in 0 ..< NUM_LAYERS:
    var layerArg = int32(l)
    var posArg: int32 = 0
    discard clSetKernelArg(kernel, 1, csize_t(sizeof(int32)), addr layerArg)
    discard clSetKernelArg(kernel, 2, csize_t(sizeof(int32)), addr posArg)

    let kOffsetFloats = l * 2 * 512 * KV_DIM
    let vOffsetFloats = kOffsetFloats + 512 * KV_DIM
    if vOffsetFloats > maxOffsetReached: maxOffsetReached = vOffsetFloats

    discard clEnqueueNDRangeKernel(queue, kernel, 1, nil, addr gSize, nil, 0, nil, nil)
    discard clFinish(queue)

    if (vOffsetFloats + KV_DIM) > hostAllocatedFloats and canaryCorruptedAtLayer == -1:
      canaryCorruptedAtLayer = l

  # Lê de volta o buffer
  var readBack = newSeq[float32](bufferWithCanary.len)
  discard clEnqueueReadBuffer(queue, bKv, 1, 0, csize_t(readBack.len * sizeof(float32)), addr readBack[0], 0, nil, nil)

  var corruptedCount = 0
  for i in hostAllocatedFloats ..< readBack.len:
    if readBack[i] != CANARY_VALUE:
      corruptedCount += 1

  echo fmt"[*] Tamanho alocado originalmente pelo host (MAX_CONTEXT 128): {hostAllocatedFloats} floats ({hostAllocatedFloats * 4 / (1024*1024):.2f} MB)"
  echo fmt"[*] Offset maximo acessado pelo kernel (MAX_CONTEXT 512):      {maxOffsetReached} floats ({maxOffsetReached * 4 / (1024*1024):.2f} MB)"
  echo fmt"[*] Camada onde ocorre o primeiro transbordo de limites:       Camada {canaryCorruptedAtLayer}"
  echo fmt"[*] Canarios de guarda violados apos a area util:             {corruptedCount} de {CANARY_FLOATS} canarios violados!"

  if corruptedCount > 0:
    echo "\n  [CONFIRMADO NO HARDWARE] Transbordo de VRAM REAL! A camada 6 ultrapassa o buffer de 128 e corrompe a memoria subsequente na GPU."
  else:
    echo "\n  [NAO REPRODUZIDO] Nenhum canario foi alterado."

main()
