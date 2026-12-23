"""Smoke tests: the package imports, and this computer has a GPU that the solver can use (WP1.1)."""

import wave_dojo
from wave_dojo.solver.cuda_driver import device_name


def test_package_imports():
    assert wave_dojo.__version__


def test_there_is_a_gpu_for_the_solver(cuda_gpu):
    """Without one, or with one that is too old, the fixture's error says why."""
    assert device_name()
