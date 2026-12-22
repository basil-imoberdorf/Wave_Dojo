"""Copies between host arrays and Taichi fields through the CUDA driver.

Taichi's own copies (``from_numpy``, ``to_numpy``, ``fill``) run a kernel that is compiled per
field and per grid shape, and stage the data in a second GPU buffer. A dense field of one float32
or integer per cell lies in GPU memory exactly as a C-ordered NumPy array, so the driver can copy
it in one piece. The calls work in the CUDA context that Taichi made current on its thread.
"""

import ctypes

import numpy as np
import taichi as ti
from taichi.lang.util import to_numpy_type

_driver = None


def _cuda() -> ctypes.CDLL:
    global _driver
    if _driver is None:
        _driver = ctypes.WinDLL("nvcuda.dll") if hasattr(ctypes, "WinDLL") else ctypes.CDLL("libcuda.so.1")
        size, pointer = ctypes.c_size_t, ctypes.c_void_p
        address = ctypes.c_uint64
        _driver.cuMemsetD32Async.argtypes = [address, ctypes.c_uint, size, pointer]
        _driver.cuMemcpyHtoD_v2.argtypes = [address, pointer, size]
        _driver.cuMemcpyDtoH_v2.argtypes = [pointer, address, size]
        _driver.cuMemcpyDtoD_v2.argtypes = [address, address, size]
        _driver.cuMemsetD8_v2.argtypes = [address, ctypes.c_ubyte, size]
        _driver.cuMemAlloc_v2.argtypes = [ctypes.POINTER(address), size]
        _driver.cuMemFree_v2.argtypes = [address]
        _driver.cuMemAllocHost_v2.argtypes = [ctypes.POINTER(pointer), size]
        _driver.cuMemFreeHost.argtypes = [pointer]
    return _driver


def _check(status: int) -> None:
    if status != 0:
        raise RuntimeError(f"CUDA driver call failed with status {status}")


@ti.kernel
def _addresses(a: ti.template(), b: ti.template(), c: ti.template(), d: ti.template()) -> (
    ti.types.vector(8, ti.u64)
):
    x, y = a.shape[0] - 1, a.shape[1] - 1
    return ti.Vector(
        [ti.get_addr(field, place) for field in (a, b, c, d) for place in ([0, 0], [x, y])], ti.u64
    )


def field_addresses(*fields) -> list[int]:
    """GPU address [byte] of four dense 2D fields of one shape, checked to be contiguous."""
    values = [int(value) for value in _addresses(*fields)]
    cell_count = fields[0].shape[0] * fields[0].shape[1]
    for field, first, last in zip(fields, values[::2], values[1::2], strict=True):
        if last - first != (cell_count - 1) * np.dtype(to_numpy_type(field.dtype)).itemsize:
            raise RuntimeError("the field is not contiguous")
    return values[::2]


def copy_to_gpu(address: int, array: np.ndarray) -> None:
    array = np.ascontiguousarray(array)
    _check(_cuda().cuMemcpyHtoD_v2(address, array.ctypes.data, array.nbytes))


def copy_to_host(array: np.ndarray, address: int) -> None:
    _check(_cuda().cuMemcpyDtoH_v2(array.ctypes.data, address, array.nbytes))


def copy_on_gpu(destination: int, source: int, size: int) -> None:
    _check(_cuda().cuMemcpyDtoD_v2(destination, source, size))


def clear(address: int, size: int) -> None:
    _check(_cuda().cuMemsetD8_v2(address, 0, size))


@ti.kernel
def _scalar_addresses(a: ti.template(), b: ti.template(), c: ti.template()) -> (
    ti.types.vector(3, ti.u64)
):
    return ti.Vector([ti.get_addr(field, []) for field in (a, b, c)], ti.u64)


def scalar_addresses(*fields) -> list[int]:
    """GPU address [byte] of three fields of shape ()."""
    return [int(value) for value in _scalar_addresses(*fields)]


def queue_int32(address: int, value: int) -> None:
    """Set one int32 on the GPU after everything queued so far, without waiting for it."""
    _check(_cuda().cuMemsetD32Async(address, value & 0xFFFFFFFF, 1, None))


def queue_int64(address: int, value: int) -> None:
    queue_int32(address, value)
    queue_int32(address + 4, value >> 32)
