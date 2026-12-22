"""Command-line entry point of the editor.

Usage:
    wave-dojo [PROJECT] [--user-folder FOLDER]
    python -m wave_dojo [PROJECT] [--user-folder FOLDER]

Arguments:
    PROJECT        path to a Project file (str, JSON, SPEC §5), e.g.
                   examples/plano_convex_lens.json. Without it, a new Project is opened.
    --user-folder  folder (str) for the settings, the window layout and the recovery copies,
                   default: the user's local application folder. Scripts that try out the
                   application pass a temporary one, to leave the user's own alone.
"""

import argparse
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="wave-dojo", description="Build 2D optical setups and watch waves travel through them."
    )
    parser.add_argument("project", type=Path, nargs="?", help="path to a Project file (JSON)")
    parser.add_argument(
        "--user-folder", type=Path, help="folder for the settings and the recovery copies"
    )
    arguments = parser.parse_args(argv)

    # Load and check the file before starting Qt and the GPU, so errors read plainly.
    from wave_dojo.model.project_json import load_project

    project = None
    if arguments.project is not None:
        try:
            project = load_project(arguments.project)
        except (OSError, ValueError) as error:
            print(f"wave-dojo: cannot open {arguments.project}: {error}", file=sys.stderr)
            return 2

    import pyqtgraph as pg
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QApplication

    from wave_dojo.app import SimulationWorker, default_user_folder
    from wave_dojo.gui.editor_window import EditorWindow
    from wave_dojo.gui.theme import apply_dark_theme

    application = QApplication.instance() or QApplication(sys.argv[:1])
    apply_dark_theme(application)
    pg.setConfigOptions(antialias=False)
    worker = SimulationWorker()  # prepares the GPU on its own thread right away
    try:
        # Loading Numba holds the GIL for a while: wait for it before the window shows
        worker.ready.result()
    except Exception as error:
        worker.close()
        print(f"wave-dojo: cannot start the GPU solver: {error}", file=sys.stderr)
        return 1
    user_folder = arguments.user_folder or default_user_folder()
    window = EditorWindow(worker, user_folder, project, arguments.project)
    if not window.restore_layout():
        window.setWindowState(Qt.WindowState.WindowMaximized)
    window.show()
    window.start()
    exit_code = application.exec()
    worker.close()
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
