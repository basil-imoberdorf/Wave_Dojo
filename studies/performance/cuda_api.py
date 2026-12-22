"""Thin ctypes wrapper of the CUDA driver (nvcuda.dll) and of NVRTC, the run-time CUDA C compiler.

ctypes releases the GIL during every call, so waiting for the GPU doesn't stall other threads."""
import ctypes as ct, hashlib
from pathlib import Path
import numpy as np

cu = ct.WinDLL("nvcuda.dll")
ptr = ct.c_uint64
cu.cuLaunchKernel.argtypes = [ct.c_void_p] + [ct.c_uint] * 7 + [ct.c_void_p] * 3  # shared bytes is the 8th

def check(code):
    if code:
        text = ct.c_char_p(); cu.cuGetErrorString(code, ct.byref(text))
        raise RuntimeError(f"CUDA error {code}: {text.value.decode()}")

_context = None
def start():
    """One context per process, made current on the calling thread."""
    global _context
    if _context is None:
        check(cu.cuInit(0)); device = ct.c_int(); check(cu.cuDeviceGet(ct.byref(device), 0))
        _context = ct.c_void_p(); check(cu.cuCtxCreate_v2(ct.byref(_context), 0x04, device))  # blocking sync
    check(cu.cuCtxSetCurrent(_context))

def compile_ptx(source: str, options: tuple[str, ...], cache: Path) -> bytes:
    key = hashlib.sha256((source + repr(options)).encode()).hexdigest()[:24]
    path = cache / f"{key}.ptx"
    if path.exists(): return path.read_bytes()
    import nvidia.cuda_nvrtc as package  # only needed when the source has changed
    folder = Path(list(package.__path__)[0]) / "bin"
    import os
    os.environ["PATH"] = f"{folder}{os.pathsep}{os.environ['PATH']}"  # it loads its builtins DLL from there
    rtc = ct.CDLL(str(folder / "nvrtc64_120_0.dll"))
    program = ct.c_void_p()
    assert rtc.nvrtcCreateProgram(ct.byref(program), source.encode(), b"wave.cu", 0, None, None) == 0
    options_c = (ct.c_char_p * len(options))(*[o.encode() for o in options])
    failed = rtc.nvrtcCompileProgram(program, len(options), options_c)
    size = ct.c_size_t(); rtc.nvrtcGetProgramLogSize(program, ct.byref(size))
    log = ct.create_string_buffer(size.value); rtc.nvrtcGetProgramLog(program, log)
    if failed: raise RuntimeError(log.value.decode())
    rtc.nvrtcGetPTXSize(program, ct.byref(size)); ptx = ct.create_string_buffer(size.value)
    rtc.nvrtcGetPTX(program, ptx); cache.mkdir(exist_ok=True); path.write_bytes(ptx.raw)
    return ptx.raw

def load_module(ptx: bytes):
    module = ct.c_void_p()
    check(cu.cuModuleLoadDataEx(ct.byref(module), ptx, 0, None, None))
    return module

def function(module, name: str, shared_bytes: int = 0):
    f = ct.c_void_p(); check(cu.cuModuleGetFunction(ct.byref(f), module, name.encode()))
    if shared_bytes:
        check(cu.cuFuncSetAttribute(f, 8, shared_bytes))  # MAX_DYNAMIC_SHARED_SIZE_BYTES: 48 KiB by default, up to 64
    return f

def attribute(f, number):
    v = ct.c_int(); check(cu.cuFuncGetAttribute(ct.byref(v), number, f)); return v.value

def launch(f, grid, block, *arguments, shared=0):
    pointers = (ct.c_void_p * len(arguments))(*[ct.cast(ct.pointer(a), ct.c_void_p) for a in arguments])
    check(cu.cuLaunchKernel(f, *grid, *block, shared, None, pointers, None))

def allocate(nbytes):
    p = ptr(); check(cu.cuMemAlloc_v2(ct.byref(p), ct.c_size_t(max(int(nbytes), 4)))); return p
def free(p): check(cu.cuMemFree_v2(p))
def upload(p, array):
    array = np.ascontiguousarray(array)
    if array.nbytes: check(cu.cuMemcpyHtoD_v2(p, ct.c_void_p(array.ctypes.data), ct.c_size_t(array.nbytes)))
def download(p, array): check(cu.cuMemcpyDtoH_v2(ct.c_void_p(array.ctypes.data), p, ct.c_size_t(array.nbytes))); return array
def copy(target, source, nbytes): check(cu.cuMemcpyDtoD_v2(target, source, ct.c_size_t(nbytes)))
def clear(p, words): check(cu.cuMemsetD32_v2(p, 0, ct.c_size_t(words)))
def synchronize(): check(cu.cuCtxSynchronize())
def new_array(array):
    p = allocate(array.nbytes); upload(p, array); return p
