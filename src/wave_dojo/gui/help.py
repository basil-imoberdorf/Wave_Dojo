"""The help window (SPEC §6): the controls, the known limits and what the examples show.

The text is in ``help.md`` beside this file and nowhere else. The README links to it, and the
tooltips of File → Examples are taken from it. It is Markdown as GitHub and Qt both show it.
"""

import re
from pathlib import Path

from PySide6.QtCore import QSize, Qt
from PySide6.QtGui import QKeySequence, QPalette, QShortcut, QTextDocument, QTextTable
from PySide6.QtWidgets import QTextBrowser, QVBoxLayout, QWidget

HELP_FILE = Path(__file__).with_name("help.md")
DEFAULT_SIZE = QSize(860, 900)  # [px]
MARGIN = 20  # [px] around the text
CELL_PADDING = 5  # [px] in the tables


def help_text() -> str:
    """The whole text, as Markdown."""
    return HELP_FILE.read_text(encoding="utf-8")


def section_text(title: str) -> str:
    """The text below a heading, up to the next heading, as Markdown. Raises KeyError if there is no
    such heading."""
    sections = re.split(r"^#+ (.+)$", help_text(), flags=re.MULTILINE)
    texts = dict(zip(sections[1::2], sections[2::2], strict=True))
    return texts[title].strip()


class HelpWindow(QWidget):
    """A window of its own with the whole text. It can stay open beside the editor, or behind it,
    which is why it has no parent. Esc or F1 closes it, and so does the end of the editor."""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Help – Wave Dojo")
        self.browser = QTextBrowser()
        self.browser.setFrameShape(QTextBrowser.Shape.NoFrame)
        self.browser.document().setDocumentMargin(MARGIN)
        self.browser.setMarkdown(help_text())
        self._format_tables()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.browser)
        for key in (Qt.Key.Key_Escape, Qt.Key.Key_F1):
            QShortcut(QKeySequence(key), self, activated=self.close)
        self.resize(DEFAULT_SIZE.boundedTo(self.screen().availableSize() * 0.9))

    def _format_tables(self) -> None:
        """Thin lines and some room: Qt draws the tables of a Markdown text without either."""
        frames = self.browser.document().rootFrame().childFrames()
        for table in (frame for frame in frames if isinstance(frame, QTextTable)):
            layout = table.format()
            layout.setBorder(1)
            layout.setBorderCollapse(True)
            layout.setBorderBrush(self.palette().color(QPalette.ColorRole.Mid))
            layout.setCellPadding(CELL_PADDING)
            table.setFormat(layout)

    def bring_up(self) -> None:
        """Show the window, in front of the others and with the keyboard."""
        self.showNormal() if self.isMinimized() else self.show()
        self.raise_()
        self.activateWindow()


def as_tooltip(markdown: str) -> str:
    """A text of the help as rich text for a tooltip, which Qt then wraps."""
    document = QTextDocument()
    document.setMarkdown(markdown)
    return document.toHtml()
