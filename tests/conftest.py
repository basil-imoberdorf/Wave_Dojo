"""Shared pytest fixtures.

Taichi can only be initialized once per process in a useful way, so the GPU backend is
started once for the whole test session.
"""

import pytest

from wave_dojo.solver.taichi_solver import initialize_taichi


@pytest.fixture(scope="session")
def taichi_gpu():
    """Start Taichi on the GPU, float32 by default (SPEC §3.3). Returns the active arch.

    ``initialize_taichi`` checks that Taichi did not silently fall back to the CPU.
    """
    return initialize_taichi(require_gpu=False)  # test_smoke reports a CPU fallback itself
