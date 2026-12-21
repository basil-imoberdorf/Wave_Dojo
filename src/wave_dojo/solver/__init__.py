"""The wave solver: interface, discretization, Sources and the Taichi implementation
(SPEC §3.3, §3.5, §4).

This package's top level imports no Taichi, so app services can use the interface, the scheme
(time step, estimates) and the Source rasterization without a GPU runtime. The GPU solver lives in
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
    reference_laplacian,
    reference_step,
    stable_time_step,
    stencil_symbol,
    stencil_symbol_slope,
    updates_intensity,
)
from wave_dojo.solver.sources import GridSource, SignalKind, grid_source, source_increment

__all__ = [
    "COURANT_NUMBER",
    "COURANT_SQUARED",
    "INTENSITY_TIME_CONSTANT_IN_PERIODS",
    "GridSource",
    "Medium",
    "Quantity",
    "SignalKind",
    "Solver",
    "SolverState",
    "discrete_angular_frequency",
    "discrete_energy",
    "grid_source",
    "intensity_time_constant",
    "reference_laplacian",
    "reference_step",
    "source_increment",
    "stable_time_step",
    "stencil_symbol",
    "stencil_symbol_slope",
    "updates_intensity",
]
