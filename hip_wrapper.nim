import std/[dynlib, strformat]

type
  hipError_t* = int32
  hipDevice_t* = int32
  hipStream_t* = pointer
  hipEvent_t* = pointer
  hipModule_t* = pointer
  hipFunction_t* = pointer

  hipMemcpyKind* = enum
    hipMemcpyHostToHost = 0
    hipMemcpyHostToDevice = 1
    hipMemcpyDeviceToHost = 2
    hipMemcpyDeviceToDevice = 3
    hipMemcpyDefault = 4

const
  hipSuccess* = 0'i32

var
  hipInit*: proc(flags: uint32): hipError_t {.cdecl.}
  hipGetDeviceCount*: proc(count: ptr int32): hipError_t {.cdecl.}
  hipSetDevice*: proc(device: int32): hipError_t {.cdecl.}
  hipGetDevice*: proc(device: ptr int32): hipError_t {.cdecl.}
  hipDeviceGetName*: proc(name: cstring, len: int32, device: int32): hipError_t {.cdecl.}
  hipDeviceTotalMem*: proc(bytes: ptr csize_t, device: int32): hipError_t {.cdecl.}
  hipDeviceSynchronize*: proc(): hipError_t {.cdecl.}
  hipMemGetInfo*: proc(free: ptr csize_t, total: ptr csize_t): hipError_t {.cdecl.}

  hipMalloc*: proc(dptr: ptr pointer, size: csize_t): hipError_t {.cdecl.}
  hipFree*: proc(dptr: pointer): hipError_t {.cdecl.}
  hipMemcpy*: proc(dst: pointer, src: pointer, size: csize_t, kind: hipMemcpyKind): hipError_t {.cdecl.}
  hipMemcpyAsync*: proc(dst: pointer, src: pointer, size: csize_t, kind: hipMemcpyKind, stream: hipStream_t): hipError_t {.cdecl.}
  hipMemset*: proc(dst: pointer, value: int32, size: csize_t): hipError_t {.cdecl.}
  hipMemsetAsync*: proc(dst: pointer, value: int32, size: csize_t, stream: hipStream_t): hipError_t {.cdecl.}

  hipStreamCreate*: proc(stream: ptr hipStream_t): hipError_t {.cdecl.}
  hipStreamDestroy*: proc(stream: hipStream_t): hipError_t {.cdecl.}
  hipStreamSynchronize*: proc(stream: hipStream_t): hipError_t {.cdecl.}

  hipEventCreate*: proc(event: ptr hipEvent_t): hipError_t {.cdecl.}
  hipEventDestroy*: proc(event: hipEvent_t): hipError_t {.cdecl.}
  hipEventRecord*: proc(event: hipEvent_t, stream: hipStream_t): hipError_t {.cdecl.}
  hipEventSynchronize*: proc(event: hipEvent_t): hipError_t {.cdecl.}
  hipEventElapsedTime*: proc(ms: ptr float32, start: hipEvent_t, stop: hipEvent_t): hipError_t {.cdecl.}

  hipModuleLoad*: proc(module: ptr hipModule_t, fname: cstring): hipError_t {.cdecl.}
  hipModuleLoadData*: proc(module: ptr hipModule_t, image: pointer): hipError_t {.cdecl.}
  hipModuleUnload*: proc(module: hipModule_t): hipError_t {.cdecl.}
  hipModuleGetFunction*: proc(function: ptr hipFunction_t, module: hipModule_t, kname: cstring): hipError_t {.cdecl.}
  hipModuleLaunchKernel*: proc(
    f: hipFunction_t,
    gridDimX, gridDimY, gridDimZ: uint32,
    blockDimX, blockDimY, blockDimZ: uint32,
    sharedMemBytes: uint32,
    stream: hipStream_t,
    kernelParams: ptr pointer,
    extra: ptr pointer
  ): hipError_t {.cdecl.}

  hipGetErrorString*: proc(error: hipError_t): cstring {.cdecl.}
  hipGetErrorName*: proc(error: hipError_t): cstring {.cdecl.}

var hipLib: LibHandle = nil

proc initHIP*(): bool =
  if hipLib != nil: return true

  let dllNames = ["amdhip64_6.dll", "amdhip64.dll"]
  for name in dllNames:
    hipLib = loadLib(name)
    if hipLib != nil: break

  if hipLib == nil:
    echo "[!] Falha ao carregar amdhip64_6.dll / amdhip64.dll"
    return false

  hipInit = cast[typeof(hipInit)](hipLib.symAddr("hipInit"))
  hipGetDeviceCount = cast[typeof(hipGetDeviceCount)](hipLib.symAddr("hipGetDeviceCount"))
  hipSetDevice = cast[typeof(hipSetDevice)](hipLib.symAddr("hipSetDevice"))
  hipGetDevice = cast[typeof(hipGetDevice)](hipLib.symAddr("hipGetDevice"))
  hipDeviceGetName = cast[typeof(hipDeviceGetName)](hipLib.symAddr("hipDeviceGetName"))
  hipDeviceTotalMem = cast[typeof(hipDeviceTotalMem)](hipLib.symAddr("hipDeviceTotalMem"))
  hipDeviceSynchronize = cast[typeof(hipDeviceSynchronize)](hipLib.symAddr("hipDeviceSynchronize"))
  hipMemGetInfo = cast[typeof(hipMemGetInfo)](hipLib.symAddr("hipMemGetInfo"))

  hipMalloc = cast[typeof(hipMalloc)](hipLib.symAddr("hipMalloc"))
  hipFree = cast[typeof(hipFree)](hipLib.symAddr("hipFree"))
  hipMemcpy = cast[typeof(hipMemcpy)](hipLib.symAddr("hipMemcpy"))
  hipMemcpyAsync = cast[typeof(hipMemcpyAsync)](hipLib.symAddr("hipMemcpyAsync"))
  hipMemset = cast[typeof(hipMemset)](hipLib.symAddr("hipMemset"))
  hipMemsetAsync = cast[typeof(hipMemsetAsync)](hipLib.symAddr("hipMemsetAsync"))

  hipStreamCreate = cast[typeof(hipStreamCreate)](hipLib.symAddr("hipStreamCreate"))
  hipStreamDestroy = cast[typeof(hipStreamDestroy)](hipLib.symAddr("hipStreamDestroy"))
  hipStreamSynchronize = cast[typeof(hipStreamSynchronize)](hipLib.symAddr("hipStreamSynchronize"))

  hipEventCreate = cast[typeof(hipEventCreate)](hipLib.symAddr("hipEventCreate"))
  hipEventDestroy = cast[typeof(hipEventDestroy)](hipLib.symAddr("hipEventDestroy"))
  hipEventRecord = cast[typeof(hipEventRecord)](hipLib.symAddr("hipEventRecord"))
  hipEventSynchronize = cast[typeof(hipEventSynchronize)](hipLib.symAddr("hipEventSynchronize"))
  hipEventElapsedTime = cast[typeof(hipEventElapsedTime)](hipLib.symAddr("hipEventElapsedTime"))

  hipModuleLoad = cast[typeof(hipModuleLoad)](hipLib.symAddr("hipModuleLoad"))
  hipModuleLoadData = cast[typeof(hipModuleLoadData)](hipLib.symAddr("hipModuleLoadData"))
  hipModuleUnload = cast[typeof(hipModuleUnload)](hipLib.symAddr("hipModuleUnload"))
  hipModuleGetFunction = cast[typeof(hipModuleGetFunction)](hipLib.symAddr("hipModuleGetFunction"))
  hipModuleLaunchKernel = cast[typeof(hipModuleLaunchKernel)](hipLib.symAddr("hipModuleLaunchKernel"))

  hipGetErrorString = cast[typeof(hipGetErrorString)](hipLib.symAddr("hipGetErrorString"))
  hipGetErrorName = cast[typeof(hipGetErrorName)](hipLib.symAddr("hipGetErrorName"))

  if hipInit == nil or hipMalloc == nil or hipMemcpy == nil:
    echo "[!] Falha ao resolver simbolos centrais do HIP"
    return false

  let err = hipInit(0)
  if err != hipSuccess:
    echo fmt"[!] hipInit falhou com erro: {err}"
    return false

  return true

proc hipCheck*(err: hipError_t, msg: string = "") =
  if err != hipSuccess:
    let errName = if hipGetErrorName != nil: $hipGetErrorName(err) else: $err
    let errStr = if hipGetErrorString != nil: $hipGetErrorString(err) else: ""
    echo fmt"[!] Erro HIP ({msg}): {errName} - {errStr}"
    quit(1)
