"""pytest plugin: run the repository's own solver tests against CudaSolver (-p native_plugin)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import cuda_api, cuda_solver
from wave_dojo.solver import taichi_solver
class PatchedSolver(cuda_solver.CudaSolver):
    def __init__(self, medium): super().__init__(medium)
taichi_solver.TaichiSolver = PatchedSolver
