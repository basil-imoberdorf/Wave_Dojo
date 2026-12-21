"""Smoke tests: the package imports and Taichi really runs on the GPU (WP1.1)."""

import numpy as np
import taichi as ti

import wave_dojo

GPU_ARCHS = (ti.cuda, ti.vulkan, ti.opengl, ti.dx11, ti.metal)


def test_package_imports():
    assert wave_dojo.__version__


def test_taichi_runs_on_gpu(taichi_gpu):
    # ti.gpu silently falls back to the CPU when no GPU backend is found, so check explicitly.
    assert taichi_gpu in GPU_ARCHS, f"Taichi fell back to {taichi_gpu}, expected a GPU backend"


def test_gpu_kernel_computes_correctly(taichi_gpu):
    n_cells = 1024
    field = ti.field(ti.f32, shape=(n_cells, n_cells))

    @ti.kernel
    def fill_with_index_sum():
        for i, j in field:
            field[i, j] = ti.cast(i + j, ti.f32)

    fill_with_index_sum()
    result = field.to_numpy()
    expected = np.add.outer(np.arange(n_cells), np.arange(n_cells)).astype(np.float32)
    np.testing.assert_array_equal(result, expected)
