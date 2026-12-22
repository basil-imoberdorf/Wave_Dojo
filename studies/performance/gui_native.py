"""tests/gui_scenarios.py of the copy with CudaSolver in place of TaichiSolver (same arguments)."""
import runpy, sys
from pathlib import Path
R = Path(__file__).parent.parent
sys.path[:0] = [str(R / "proto"), str(R / "repo/tests")]
import native_plugin
sys.argv[0] = str(R / "repo/tests/gui_scenarios.py"); runpy.run_path(sys.argv[0], run_name="__main__")
