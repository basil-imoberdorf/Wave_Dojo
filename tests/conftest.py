"""Shared pytest fixtures.

Taichi can only be initialized once per process in a useful way, so the GPU backend is
started once for the whole test session.
"""

import pytest
import taichi as ti


@pytest.fixture(scope="session")
def taichi_gpu():
    """Start Taichi on the GPU, float32 by default (SPEC §3.3). Returns the active arch."""
    ti.init(arch=ti.gpu, default_fp=ti.f32, log_level=ti.WARN)
    return ti.lang.impl.current_cfg().arch
