"""The graphical interface: PySide6 and pyqtgraph (ADR 0001).

M1 has the minimal viewer (WP1.10): open a Project from the command line, Precompute it and play
it back in the Field view and Intensity view. The full editor follows in M2 (SPEC §6).

The GUI never calls Taichi. Everything that touches the solver runs on the ``SimulationWorker``
thread, and results come back through Qt signals (``viewer.py``).

Run it with ``wave-dojo PROJECT.json`` or ``python -m wave_dojo PROJECT.json`` (``main.py``).
"""
