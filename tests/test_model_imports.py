"""The model and the raster know nothing about Taichi or Qt (SPEC §4, WP1.2, WP1.4).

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
forbidden = {FORBIDDEN_PACKAGES!r}
loaded = sorted({{name.split(".")[0] for name in sys.modules}} & set(forbidden))
print(",".join(loaded))
"""


def test_model_and_raster_import_neither_taichi_nor_qt():
    result = subprocess.run(
        [sys.executable, "-c", CHECK_SCRIPT], capture_output=True, text=True, check=True
    )
    assert result.stdout.strip() == "", f"the model or raster imported: {result.stdout.strip()}"
