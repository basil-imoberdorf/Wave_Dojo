"""Compile the CUDA C kernels, wave_kernels.cu, to the committed file wave_kernels.ptx (ADR 0007).

Needed after every change of the source or of a constant it uses (``cuda_kernels.py``). Commit both
files together. NVIDIA's compiler library NVRTC comes with the development dependencies (package
nvidia-cuda-nvrtc-cu12). It needs no GPU.

Usage:
    uv run python -m wave_dojo.solver.compile_kernels

No arguments. Prints the compiler's messages, if there are any.
"""

import ctypes
import importlib.util
import os
from pathlib import Path

from wave_dojo.solver.cuda_kernels import (
    COMPILED_FILE,
    HASH_PREFIX,
    SOURCE_FILE,
    compiler_options,
    input_hash,
    kernel_source,
)

COMPILER_LIBRARY = "nvrtc64_120_0.dll"  # the same name in all versions 12.x


def _load_compiler() -> ctypes.CDLL:
    """NVRTC from the installed package."""
    package = importlib.util.find_spec("nvidia.cuda_nvrtc")
    if package is None:
        raise SystemExit("NVIDIA's compiler is missing. Install it with: uv sync")
    folder = Path(next(iter(package.submodule_search_locations))) / "bin"
    # it loads a second library, nvrtc-builtins, which Windows looks for along the PATH
    os.environ["PATH"] = f"{folder}{os.pathsep}{os.environ['PATH']}"
    return ctypes.CDLL(str(folder / COMPILER_LIBRARY))


def _read_text(get_size, get_text, program: ctypes.c_void_p) -> str:
    """A text that NVRTC returns through two calls: first its size [byte], then itself."""
    size = ctypes.c_size_t()
    get_size(program, ctypes.byref(size))
    text = ctypes.create_string_buffer(max(size.value, 1))
    get_text(program, text)
    return text.value.decode()


def compile_kernels() -> tuple[str, str]:
    """(PTX, compiler messages). Raises RuntimeError with the messages if the source has errors."""
    compiler = _load_compiler()
    program = ctypes.c_void_p()
    failure = compiler.nvrtcCreateProgram(
        ctypes.byref(program), kernel_source().encode(), SOURCE_FILE.name.encode(), 0, None, None
    )
    if failure:
        raise RuntimeError(f"nvrtcCreateProgram failed with error {failure}")
    options = [option.encode() for option in compiler_options()]
    failure = compiler.nvrtcCompileProgram(
        program, len(options), (ctypes.c_char_p * len(options))(*options)
    )
    messages = _read_text(compiler.nvrtcGetProgramLogSize, compiler.nvrtcGetProgramLog, program)
    if failure:
        raise RuntimeError(f"{SOURCE_FILE.name} doesn't compile:\n{messages}")
    return _read_text(compiler.nvrtcGetPTXSize, compiler.nvrtcGetPTX, program), messages


def main() -> None:
    ptx, messages = compile_kernels()
    if messages.strip():
        print(messages)
    header = f"{HASH_PREFIX}{input_hash()}\n// Made by compile_kernels.py. Don't edit.\n"
    COMPILED_FILE.write_text(header + ptx, encoding="utf-8", newline="\n")
    print(f"wrote {COMPILED_FILE} ({COMPILED_FILE.stat().st_size} byte)")


if __name__ == "__main__":
    main()
