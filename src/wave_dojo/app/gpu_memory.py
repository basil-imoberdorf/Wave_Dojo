"""How much GPU memory the solver and its Checkpoints may take (SPEC §4.1), and how much an array
takes (SPEC §4.2).

**The rule** (``gpu_memory_limit``): they may take what is free, except 1 GB, which stays free for
the other programs. The more those use, the fewer Checkpoints there are. The limit is checked before
anything is allocated, because there is no error to rely on: on a GPU with 0.4 GB free, 1 GB more
was allocated without one (WP3.3, driver 616.92, Windows 10). Windows makes room, presumably by
moving memory that isn't in use to host RAM, which makes this program or another one slow.

**The free memory** is read from NVML, the library that comes with NVIDIA's driver and that
``nvidia-smi`` uses. It needs no CUDA context, so it works on any thread. Loading it takes about
20 ms, once, and a reading 2 µs (WP2.4). It counts what every program has taken, and only reads.
Freed memory shows at once. New memory may show only after its first use, so read it after freeing
and before allocating.

It reads the first GPU, which is also the one the solver takes unless ``CUDA_VISIBLE_DEVICES`` says
otherwise. If NVML can't be asked, 5 GB are assumed.

**What an array takes** (``allocated_memory``). CUDA hands out memory in blocks of 2 MiB. An array
above 1 MiB gets blocks of its own, and smaller ones share blocks. Measured with NVML (WP3.4, driver
616.92): 5 arrays of 4.65 MiB take 30 MiB instead of 23, 6 of 1.1 MiB take 12, and 6 of 0.9 MiB
take 6. At 1024² the solver takes 36 MiB, of which its arrays fill 26.

**The CUDA context** (``CUDA_CONTEXT_MEMORY``) exists before the first Precompute, so the free
memory that NVML reports is already without it. It belongs to what the program takes in all, but
must not be counted against ``gpu_memory_limit`` a second time.
"""

import ctypes
import functools
import math
import sys

GPU_MEMORY_KEPT_FREE = 10**9  # [byte] on the whole GPU, for the other programs
ASSUMED_MEMORY_LIMIT = 5 * 10**9  # [byte] where the free memory is unknown. It suits an 8 GB card
MEMORY_BLOCK = 2**21  # [byte] what CUDA hands out at a time
_LARGEST_SHARING_ARRAY = 2**20  # [byte] a larger array gets blocks of its own
# [byte] the context with the compiled kernels, once per process, before any array. Measured with
# NVML on the RTX 2070 SUPER (WP3.4). It is only shown, nothing is decided with it
CUDA_CONTEXT_MEMORY = 93 * 2**20


class NotEnoughGpuMemoryError(RuntimeError):
    """A Scene needs more GPU memory than it may have.

    Args:
        needed: what its solver takes, without any Checkpoint [byte].
        available: what it may have (``gpu_memory_limit``) [byte].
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


def whole_blocks(byte_count: int) -> int:
    """A size [byte] rounded up to whole blocks of GPU memory."""
    return math.ceil(byte_count / MEMORY_BLOCK) * MEMORY_BLOCK


def allocated_memory(byte_count: int) -> int:
    """GPU memory [byte] that one array of byte_count ≥ 1 takes: whole blocks, or its share of a
    block if it is small (module docstring)."""
    if byte_count > _LARGEST_SHARING_ARRAY:
        return whole_blocks(byte_count)
    return MEMORY_BLOCK // (MEMORY_BLOCK // byte_count)


def gpu_memory_limit(held: int) -> int:
    """GPU memory [byte] that the next solver and its Checkpoints may take together (module
    docstring). A few µs, on any thread.

    Args:
        held: what the present ones take [byte]. It counts as free, because they go first.
    """
    free = free_gpu_memory()  # [byte]
    if free is None:
        return ASSUMED_MEMORY_LIMIT
    return max(free + held - GPU_MEMORY_KEPT_FREE, 0)
