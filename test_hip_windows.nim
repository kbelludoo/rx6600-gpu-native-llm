import std/[dynlib, strformat]

type
  hipError_t = int32
  hipDevice_t = int32

let lib = loadLib("amdhip64_6.dll")
if lib == nil:
  echo "[!] Nao foi possivel carregar amdhip64_6.dll"
  quit(1)

echo "[+] amdhip64_6.dll (AMD ROCm/HIP Runtime para Windows) CARREGADA COM SUCESSO!"

var hipInit = cast[proc(flags: uint32): hipError_t {.cdecl.}](lib.symAddr("hipInit"))
var hipGetDeviceCount = cast[proc(count: ptr int32): hipError_t {.cdecl.}](lib.symAddr("hipGetDeviceCount"))
var hipDeviceGetName = cast[proc(name: cstring, len: int32, dev: hipDevice_t): hipError_t {.cdecl.}](lib.symAddr("hipDeviceGetName"))

if hipInit == nil or hipGetDeviceCount == nil:
  echo "[!] Simbolos basicos do HIP nao encontrados"
  quit(1)

let initRes = hipInit(0)
echo fmt"[+] hipInit(0): {initRes} (0 = Sucesso)"

var devCount: int32 = 0
let countRes = hipGetDeviceCount(addr devCount)
echo fmt"[+] Dispositivos ROCm/HIP detectados no Windows: {devCount} (Resultado: {countRes})"

if devCount > 0 and hipDeviceGetName != nil:
  var devName = newString(256)
  let nameRes = hipDeviceGetName(devName.cstring, 256, 0)
  echo fmt"[+] Nome da GPU HIP: {devName.cstring} (Resultado: {nameRes})"
