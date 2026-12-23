"""The model, the raster, the solver interface and the app services don't import Qt, and importing
them doesn't touch the GPU (SPEC §4). The app services start it only when a Simulation or
SimulationWorker runs.

Checked in a fresh interpreter, because the test session itself has already used both.
"""

import subprocess
import sys

FORBIDDEN_PACKAGES = ("PySide6", "shiboken6", "pyqtgraph", "PyQt5", "PyQt6")

CHECK_SCRIPT = f"""
import sys
import wave_dojo.model
import wave_dojo.model.project_json
import wave_dojo.raster
import wave_dojo.solver
import wave_dojo.app
from wave_dojo.solver import cuda_driver
forbidden = {FORBIDDEN_PACKAGES!r}
loaded = sorted({{name.split(".")[0] for name in sys.modules}} & set(forbidden))
if cuda_driver._driver.cache_info().currsize:
    loaded.append("the CUDA driver")
print(",".join(loaded))
"""


def test_model_raster_solver_interface_and_app_import_no_qt_and_leave_the_gpu_alone():
    result = subprocess.run(
        [sys.executable, "-c", CHECK_SCRIPT], capture_output=True, text=True, check=True
    )
    assert result.stdout.strip() == "", (
        f"the model, raster, solver interface or app loaded: {result.stdout.strip()}"
    )
