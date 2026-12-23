"""The wave solver: interface, discretization, Sources and the implementation on the GPU
(SPEC §3.3, §3.5, §4).

This package's top level doesn't touch the GPU, so app services can use the interface, the scheme
(time step, estimates) and the Source rasterization without one. The solver itself is
``wave_dojo.solver.cuda_solver`` (ADR 0007). It needs nothing but NVIDIA's driver.
"""

from wave_dojo.solver.interface import Medium, Quantity, SavedState, Solver, SolverState
from wave_dojo.solver.scheme import (
    COURANT_NUMBER,
    COURANT_SQUARED,
    INTENSITY_TIME_CONSTANT_IN_PERIODS,
    discrete_angular_frequency,
    discrete_energy,
    index_on_grid,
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
    "SavedState",
    "SignalKind",
    "Solver",
    "SolverState",
    "discrete_angular_frequency",
    "discrete_energy",
    "grid_source",
    "index_on_grid",
    "intensity_time_constant",
    "reference_laplacian",
    "reference_step",
    "source_increment",
    "stable_time_step",
    "stencil_symbol",
    "stencil_symbol_slope",
    "updates_intensity",
]
