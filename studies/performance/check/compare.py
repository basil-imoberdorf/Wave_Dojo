"""Differences between the two solvers after the complete runs."""
import sys
from pathlib import Path
import numpy as np
for path in sorted(Path(sys.argv[1]).glob("present_*.npz")):
    a, b = np.load(path), np.load(path.with_name(path.name.replace("present", "native")))
    assert a["step"] == b["step"] and a["field"].shape == b["field"].shape
    row = [path.stem[8:], str(a["field"].shape), f"step {a['step']}"]
    for key in ("field", "intensity"):
        x, y = a[key].astype(float), b[key].astype(float)
        row.append(f"{key}: max |present| {np.abs(x).max():.2f}, max difference {np.abs(x - y).max():.1e}, rms relative {np.sqrt(((x-y)**2).mean() / (x**2).mean()):.1e}")
    print(" | ".join(row))
