"""Shared pytest fixtures: the solvers under test.

Every test of a solver builds it from ``solver_class``, so it runs once for each entry of
``SOLVERS``. Such a test may use only what the ``Solver`` interface promises. What concerns one
implementation alone is in a file of its own (``test_solver_taichi.py``).
"""

import pytest

from wave_dojo.solver import Solver
from wave_dojo.solver.taichi_solver import TaichiSolver, initialize_taichi


@pytest.fixture(scope="session")
def taichi_gpu():
    """Start Taichi on the GPU, float32 by default (SPEC §3.3). Returns the active arch.

    Taichi can only be initialized once per process in a useful way, so this happens once for the
    whole test session. ``initialize_taichi`` checks that Taichi did not silently fall back to the
    CPU.
    """
    return initialize_taichi(require_gpu=False)  # test_smoke reports a CPU fallback itself


# Every solver to test: its class, and the fixture that starts what it runs on
SOLVERS = {
    "TaichiSolver": (TaichiSolver, "taichi_gpu"),
}


@pytest.fixture(scope="session", params=SOLVERS)
def solver_class(request) -> type[Solver]:
    """The class of the solver under test, ready to use: ``solver_class(medium)`` makes one."""
    implementation, runtime = SOLVERS[request.param]
    request.getfixturevalue(runtime)
    return implementation
