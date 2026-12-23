"""Shared pytest fixtures: the solver under test.

Every test of a solver builds it from ``solver_class``, so it runs once for each entry of
``SOLVERS``. Such a test may use only what the ``Solver`` interface promises, so another solver
needs only another entry. What concerns the ``CudaSolver`` alone is in ``test_solver_cuda.py``.
"""

import pytest

from wave_dojo.solver import Solver
from wave_dojo.solver.cuda_driver import cuda_context
from wave_dojo.solver.cuda_solver import CudaSolver


@pytest.fixture(scope="session")
def cuda_gpu():
    """Check that there is a GPU for the CudaSolver, which starts by itself."""
    with cuda_context():
        pass


# Every solver to test: its class, and the fixture that starts what it runs on
SOLVERS = {
    "CudaSolver": (CudaSolver, "cuda_gpu"),
}


@pytest.fixture(scope="session", params=SOLVERS)
def solver_class(request) -> type[Solver]:
    """The class of the solver under test, ready to use: ``solver_class(medium)`` makes one."""
    implementation, runtime = SOLVERS[request.param]
    request.getfixturevalue(runtime)
    return implementation
