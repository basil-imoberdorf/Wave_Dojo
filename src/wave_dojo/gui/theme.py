"""The dark theme of the whole window (SPEC §6): Qt's Fusion style with its own dark palette.

``setColorScheme(Dark)`` also makes Windows draw the title bars and the native file dialogs dark,
whatever the user's Windows theme is. The plots have their own colours (``views.py``).
"""

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication


def apply_dark_theme(application: QApplication) -> None:
    """Make every window, menu and dialog of the application dark. Call it before showing any."""
    application.setStyle("Fusion")
    application.styleHints().setColorScheme(Qt.ColorScheme.Dark)
