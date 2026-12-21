"""Command-line entry point of the minimal viewer (WP1.10).

Usage:
    wave-dojo PROJECT
    python -m wave_dojo PROJECT

Arguments:
    PROJECT  path to a Project file (str, JSON, SPEC §5), e.g. examples/plano_convex_lens.json

Opens the Project, Precomputes it on the GPU and plays it back. Space plays and pauses, the
mouse wheel zooms about the cursor and dragging pans.
"""

import argparse
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="wave-dojo", description="Precompute a Wave Dojo Project and play it back."
    )
    parser.add_argument("project", type=Path, help="path to a Project file (JSON)")
    arguments = parser.parse_args(argv)

    # Load and check the file before starting Qt and the GPU, so errors read plainly.
    from wave_dojo.model.project_json import load_project

    try:
        project = load_project(arguments.project)
    except (OSError, ValueError) as error:
        print(f"wave-dojo: cannot open {arguments.project}: {error}", file=sys.stderr)
        return 2

    import pyqtgraph as pg
    from PySide6.QtWidgets import QApplication

    from wave_dojo.app import SimulationWorker
    from wave_dojo.gui.viewer import ViewerWindow

    application = QApplication.instance() or QApplication(sys.argv[:1])
    pg.setConfigOptions(antialias=False)
    worker = SimulationWorker()  # starts Taichi on its own thread right away
    try:
        # ti.init holds the GIL for about 0.4 s: wait for it before the window shows
        worker.ready.result()
    except Exception as error:
        worker.close()
        print(f"wave-dojo: cannot start the GPU solver: {error}", file=sys.stderr)
        return 1
    window = ViewerWindow(project, worker, arguments.project.name)
    window.show()
    window.start()
    exit_code = application.exec()
    worker.close()
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
