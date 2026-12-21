"""The model, the raster and the solver interface know nothing about Taichi or Qt (SPEC §4).

Checked in a fresh interpreter, because the test session itself has already imported Taichi.
"""

import subprocess
import sys

FORBIDDEN_PACKAGES = ("taichi", "PySide6", "shiboken6", "pyqtgraph", "PyQt5", "PyQt6")

CHECK_SCRIPT = f"""
import sys
import wave_dojo.model
import wave_dojo.model.project_json
import wave_dojo.raster
import wave_dojo.solver
forbidden = {FORBIDDEN_PACKAGES!r}
loaded = sorted({{name.split(".")[0] for name in sys.modules}} & set(forbidden))
print(",".join(loaded))
"""


def test_model_raster_and_solver_interface_import_neither_taichi_nor_qt():
    result = subprocess.run(
        [sys.executable, "-c", CHECK_SCRIPT], capture_output=True, text=True, check=True
    )
    assert result.stdout.strip() == "", (
        f"the model, raster or solver interface imported: {result.stdout.strip()}"
    )
