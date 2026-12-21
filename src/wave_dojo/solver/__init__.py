"""The wave solver: interface, discretization and the Taichi implementation (SPEC §3.3, §4).

This package's top level imports no Taichi, so app services can use the interface and the
scheme (time step, estimates) without a GPU runtime. The GPU solver lives in
``wave_dojo.solver.taichi_solver`` and needs Taichi initialized first
(``initialize_taichi()``).
"""

from wave_dojo.solver.interface import Medium, Quantity, Solver, SolverState
from wave_dojo.solver.scheme import (
    COURANT_NUMBER,
    COURANT_SQUARED,
    INTENSITY_TIME_CONSTANT_IN_PERIODS,
    discrete_angular_frequency,
    discrete_energy,
    intensity_time_constant,
    reference_step,
    stable_time_step,
)

__all__ = [
    "COURANT_NUMBER",
    "COURANT_SQUARED",
    "INTENSITY_TIME_CONSTANT_IN_PERIODS",
    "Medium",
    "Quantity",
    "Solver",
    "SolverState",
    "discrete_angular_frequency",
    "discrete_energy",
    "intensity_time_constant",
    "reference_step",
    "stable_time_step",
]
