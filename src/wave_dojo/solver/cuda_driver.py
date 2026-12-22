"""The calls of NVIDIA's CUDA driver that the ``CudaSolver`` needs, through ctypes (ADR 0007).

The driver comes with the graphics card's software (nvcuda.dll), so nothing has to be installed. The
functions are documented in NVIDIA's "CUDA Driver API". ``_SIGNATURES`` lists the ones used here.

**Contexts.** All GPU memory and code belong to a CUDA context. This module makes one per process,
at the first use, and every call needs it to be the calling thread's current one:

    with cuda_context():
        array = GpuArray(1024)

Afterwards the thread has the context it had before. That matters while Taichi, with a context of
its own, runs on the same thread (the tests, until WP3.6). It also doesn't matter which thread
calls.

**Failures** raise ``CudaError``, which names the call, or ``CudaUnavailableError`` if this computer
can't run the solver at all.

ctypes releases the GIL during every call, so waiting for the GPU stalls no other Python thread.
"""

import contextlib
import ctypes
import functools
import sys
from collections.abc import Iterator

import numpy as np

# The oldest hardware the kernels are compiled for (``cuda_kernels``)
OLDEST_COMPUTE_CAPABILITY = (7, 5)  # Turing, 2018: GeForce GTX 16 and RTX 20

_COMPUTE_CAPABILITY_MAJOR = 75  # CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR
_COMPUTE_CAPABILITY_MINOR = 76  # CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR
_WAIT_WITHOUT_LOAD = 0x04  # CU_CTX_SCHED_BLOCKING_SYNC: a waiting thread sleeps, it doesn't spin

_address = ctypes.c_uint64  # CUdeviceptr, a place in GPU memory
_handle = ctypes.c_void_p  # CUcontext, CUmodule, CUfunction, CUstream
_pointer = ctypes.POINTER
# The argument types of every function used. All return a CUresult, 0 for success. The names with
# _v2 are what cuda.h really calls under the plain names.
_SIGNATURES = {
    "cuInit": (ctypes.c_uint,),
    "cuGetErrorName": (ctypes.c_int, _pointer(ctypes.c_char_p)),
    "cuGetErrorString": (ctypes.c_int, _pointer(ctypes.c_char_p)),
    "cuDeviceGet": (_pointer(ctypes.c_int), ctypes.c_int),
    "cuDeviceGetName": (ctypes.c_char_p, ctypes.c_int, ctypes.c_int),
    "cuDeviceGetAttribute": (_pointer(ctypes.c_int), ctypes.c_int, ctypes.c_int),
    "cuCtxCreate_v2": (_pointer(_handle), ctypes.c_uint, ctypes.c_int),
    "cuCtxPushCurrent_v2": (_handle,),
    "cuCtxPopCurrent_v2": (_pointer(_handle),),
    "cuCtxSynchronize": (),
    "cuModuleLoadData": (_pointer(_handle), ctypes.c_char_p),
    "cuModuleGetFunction": (_pointer(_handle), _handle, ctypes.c_char_p),
    "cuMemAlloc_v2": (_pointer(_address), ctypes.c_size_t),
    "cuMemFree_v2": (_address,),
    "cuMemcpyHtoD_v2": (_address, ctypes.c_void_p, ctypes.c_size_t),
    "cuMemcpyDtoH_v2": (ctypes.c_void_p, _address, ctypes.c_size_t),
    "cuMemcpyDtoD_v2": (_address, _address, ctypes.c_size_t),
    "cuMemsetD32_v2": (_address, ctypes.c_uint, ctypes.c_size_t),
    "cuLaunchKernel": (
        _handle,
        *(ctypes.c_uint,) * 3,  # blocks along x, y, z
        *(ctypes.c_uint,) * 3,  # threads per block along x, y, z
        ctypes.c_uint,  # [byte] shared memory beyond what the kernel declares
        _handle,  # stream, None for the default one: everything runs in the order it was queued
        _pointer(ctypes.c_void_p),  # one pointer per kernel argument
        _pointer(ctypes.c_void_p),
    ),
}


# ============================================
# FAILURES
# ============================================


class CudaUnavailableError(RuntimeError):
    """This computer can't run the ``CudaSolver``. The message says why, for the user."""


class CudaError(RuntimeError):
    """A call of the CUDA driver failed.

    Args:
        call: the driver's function, such as cuMemAlloc_v2.
        name: the error's name in cuda.h, such as CUDA_ERROR_OUT_OF_MEMORY.
        description: the driver's own words for it.
    """

    def __init__(self, call: str, name: str, description: str) -> None:
        super().__init__(f"{call} failed: {description} ({name})")
        self.call = call
        self.name = name


@functools.cache
def _driver() -> ctypes.CDLL:
    """The driver's library, with the argument types set, so that ctypes passes 64 bits where the
    driver expects them."""
    try:
        library = ctypes.CDLL("nvcuda.dll" if sys.platform == "win32" else "libcuda.so.1")
    except OSError as error:
        raise CudaUnavailableError(
            "Wave Dojo needs an NVIDIA graphics card with NVIDIA's driver, and there is no such "
            "driver on this computer."
        ) from error
    for name, argument_types in _SIGNATURES.items():
        getattr(library, name).argtypes = argument_types
    return library


def _text(function_name: str, code: int) -> str:
    """The name or the description of an error code, from the driver."""
    text = ctypes.c_char_p()
    if getattr(_driver(), function_name)(code, ctypes.byref(text)) or text.value is None:
        return f"unknown error {code}"
    return text.value.decode()


def _call(name: str, *arguments: object) -> None:
    """Call a function of the driver. Raises CudaError if it reports a failure."""
    code = getattr(_driver(), name)(*arguments)
    if code != 0:
        raise CudaError(name, _text("cuGetErrorName", code), _text("cuGetErrorString", code))


# ============================================
# THE CONTEXT
# ============================================


def _check_compute_capability(device_name: str, capability: tuple[int, int]) -> None:
    """Refuse a card that is older than the kernels were compiled for."""
    if capability < OLDEST_COMPUTE_CAPABILITY:
        raise CudaUnavailableError(
            f"Wave Dojo needs an NVIDIA graphics card from 2018 or later (Turing: GeForce GTX 16, "
            f"RTX 20 or newer). The {device_name} in this computer is older."
        )


@functools.cache
def _device() -> ctypes.c_int:
    """The first GPU."""
    device = ctypes.c_int()
    try:
        _call("cuInit", 0)
        _call("cuDeviceGet", ctypes.byref(device), 0)
    except CudaError as error:
        raise CudaUnavailableError(
            f"Wave Dojo needs an NVIDIA graphics card, and the driver can't use one: {error}"
        ) from error
    return device


def device_name() -> str:
    """What the first GPU is called, such as "NVIDIA GeForce RTX 2070 SUPER"."""
    name = ctypes.create_string_buffer(256)
    _call("cuDeviceGetName", name, len(name), _device())
    return name.value.decode()


@functools.cache
def _context() -> _handle:
    """The process's one context, on the first GPU."""
    device = _device()
    major, minor = ctypes.c_int(), ctypes.c_int()
    _call("cuDeviceGetAttribute", ctypes.byref(major), _COMPUTE_CAPABILITY_MAJOR, device)
    _call("cuDeviceGetAttribute", ctypes.byref(minor), _COMPUTE_CAPABILITY_MINOR, device)
    _check_compute_capability(device_name(), (major.value, minor.value))
    context = _handle()
    _call("cuCtxCreate_v2", ctypes.byref(context), _WAIT_WITHOUT_LOAD, device)
    _call("cuCtxPopCurrent_v2", ctypes.byref(_handle()))  # creating it had made it current
    return context


@contextlib.contextmanager
def cuda_context() -> Iterator[None]:
    """Make the process's context the thread's current one, and restore the one before (module
    docstring). May be nested. Costs about 2 µs."""
    _call("cuCtxPushCurrent_v2", _context())
    try:
        yield
    finally:
        _call("cuCtxPopCurrent_v2", ctypes.byref(_handle()))


def synchronize() -> None:
    """Wait until the GPU has done everything that was queued."""
    _call("cuCtxSynchronize")


# ============================================
# MEMORY
# ============================================


class GpuArray:
    """A piece of GPU memory. Its content is undefined at first. ``free`` it explicitly: Python
    deleting the object frees nothing."""

    def __init__(self, byte_count: int) -> None:
        self.byte_count = byte_count  # [byte]
        self._address = _address()
        _call("cuMemAlloc_v2", ctypes.byref(self._address), max(byte_count, 1))  # 0 is an error

    @classmethod
    def holding(cls, values: np.ndarray) -> "GpuArray":
        """A new one with a copy of an array."""
        array = cls(values.nbytes)
        try:
            array.upload(values)
        except CudaError:
            array.free()
            raise
        return array

    @property
    def address(self) -> int:
        """Where it is in GPU memory, for a kernel's arguments."""
        return self._address.value

    def upload(self, values: np.ndarray) -> None:
        """Copy an array of the same number of bytes to the GPU."""
        values = np.ascontiguousarray(values)
        if values.nbytes != self.byte_count:
            raise ValueError(f"{values.nbytes} byte don't fill a GpuArray of {self.byte_count}")
        if values.nbytes > 0:
            _call("cuMemcpyHtoD_v2", self._address, values.ctypes.data, values.nbytes)

    def download(self, shape: tuple[int, ...], dtype: type = np.float32) -> np.ndarray:
        """Copy the first bytes to a new array, after everything queued has run."""
        values = np.empty(shape, dtype=dtype)
        if values.nbytes > self.byte_count:
            raise ValueError(f"a GpuArray of {self.byte_count} byte has no {values.nbytes}")
        _call("cuMemcpyDtoH_v2", values.ctypes.data, self._address, values.nbytes)
        return values

    def copy_from(
        self, source: "GpuArray", byte_count: int, start: int = 0, source_start: int = 0
    ) -> None:
        """Queue a copy within GPU memory, which waits for nothing on the CPU.

        Args:
            source: where the values come from.
            byte_count: how much to copy [byte].
            start, source_start: where it begins in this array and in the source [byte].
        """
        if start + byte_count > self.byte_count or source_start + byte_count > source.byte_count:
            raise ValueError(
                f"{byte_count} byte from {source_start} of {source.byte_count} to {start} of "
                f"{self.byte_count} reach beyond the end"
            )
        _call("cuMemcpyDtoD_v2", self.address + start, source.address + source_start, byte_count)

    def clear(self) -> None:
        """Set every 4-byte number in it to 0."""
        _call("cuMemsetD32_v2", self._address, 0, self.byte_count // 4)

    def free(self) -> None:
        """Give the memory back. Doing it again does nothing."""
        if self._address.value:
            _call("cuMemFree_v2", self._address)
            self._address = _address()


# ============================================
# KERNELS
# ============================================


class Kernel:
    """A program on the GPU that takes one struct as its argument.

    Args:
        module: from ``load_module``.
        name: the kernel's name in the CUDA C source.
        block_shape: threads per block along x and y [-].
    """

    def __init__(self, module: _handle, name: str, block_shape: tuple[int, int]) -> None:
        self.block_shape = block_shape
        self._function = _handle()
        _call("cuModuleGetFunction", ctypes.byref(self._function), module, name.encode())

    def launch(self, block_count: tuple[int, int], arguments: ctypes.Structure) -> None:
        """Queue a run with so many blocks along x and y. Returns before it has finished. The driver
        copies the arguments, so they may be changed right afterwards."""
        pointers = (ctypes.c_void_p * 1)(ctypes.addressof(arguments))
        _call("cuLaunchKernel", self._function, *block_count, 1, *self.block_shape, 1, 0, None,
              pointers, None)  # fmt: skip

    def launch_over(self, item_count: tuple[int, int], arguments: ctypes.Structure) -> None:
        """Queue a run with at least one thread per item along x and y."""
        blocks_x, blocks_y = (
            -(-items // threads)
            for items, threads in zip(item_count, self.block_shape, strict=True)
        )
        self.launch((blocks_x, blocks_y), arguments)


def load_module(ptx: str) -> _handle:
    """Hand compiled kernels (PTX) to the driver, which translates them for the card. It keeps the
    result on the disk, so this is slow (about 0.1 s) only the first time."""
    module = _handle()
    try:
        _call("cuModuleLoadData", ctypes.byref(module), ptx.encode() + b"\0")
    except CudaError as error:
        if error.name == "CUDA_ERROR_UNSUPPORTED_PTX_VERSION":
            raise CudaUnavailableError(
                "NVIDIA's driver on this computer is too old for Wave Dojo. Please update it."
            ) from error
        raise
    return module
