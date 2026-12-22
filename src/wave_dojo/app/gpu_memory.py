"""How much GPU memory is free, for the limit on automatic Precomputes (SPEC §4.1).

Read from NVML, the library that comes with NVIDIA's driver and that ``nvidia-smi`` uses. It needs
no CUDA context, so it works on any thread and depends on nothing in Taichi. Loading it takes
about 20 ms, once, and a reading 2 µs (WP2.4). It counts what every program has taken, and only
reads. (``cuMemGetInfo`` says the same to within 60 MiB, but only on the thread that has Taichi's
CUDA context current.)

It reads the first GPU, which is also the one Taichi takes unless ``CUDA_VISIBLE_DEVICES`` says
otherwise. Without an NVIDIA driver the free memory is unknown, and nothing is refused beforehand.
"""

import ctypes
import functools
import sys


class NotEnoughGpuMemoryError(RuntimeError):
    """A Scene needs more GPU memory than there is.

    Args:
        needed: what its solver takes [byte].
        available: what it could have [byte].
    """

    def __init__(self, needed: int, available: int) -> None:
        super().__init__(f"the Scene needs {needed} byte of GPU memory, {available} are available")
        self.needed = needed
        self.available = available


class _Memory(ctypes.Structure):
    """nvmlMemory_t [byte]."""

    _fields_ = [
        ("total", ctypes.c_ulonglong),
        ("free", ctypes.c_ulonglong),
        ("used", ctypes.c_ulonglong),
    ]


@functools.cache
def _open_nvml() -> tuple[ctypes.CDLL, ctypes.c_void_p] | None:
    """NVML and the handle of the first GPU, or None if there is no NVIDIA driver."""
    try:
        library = ctypes.CDLL("nvml.dll" if sys.platform == "win32" else "libnvidia-ml.so.1")
        device = ctypes.c_void_p()
        if library.nvmlInit_v2() or library.nvmlDeviceGetHandleByIndex_v2(0, ctypes.byref(device)):
            return None
    except (OSError, AttributeError):
        return None
    return library, device


def free_gpu_memory() -> int | None:
    """GPU memory [byte] that no program has taken, or None if it can't be read. The first call
    loads NVML, which the worker thread does when it starts."""
    nvml = _open_nvml()
    if nvml is None:
        return None
    library, device = nvml
    memory = _Memory()
    if library.nvmlDeviceGetMemoryInfo(device, ctypes.byref(memory)):
        return None
    return memory.free
