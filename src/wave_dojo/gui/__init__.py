"""The graphical interface: PySide6 and pyqtgraph (ADR 0001, SPEC §6).

``main.py`` is the command line and ``editor_window.py`` the window, which connects the parts:
the views (``views.py``, ``scene_plot.py``, ``overlays.py``) with their headers
(``view_header.py``) and dragging (``node_dragging.py``), the Project tree (``project_tree.py``),
the Properties panel (``properties_panel.py``), the Builder (``builder.py``), playback
(``player.py``, ``transport.py``), Precomputes (``precompute_bar.py``), files (``file_menu.py``,
``dialogs.py``) and the dark theme (``theme.py``).

The GUI never calls the GPU. Everything that touches the solver runs on the ``SimulationWorker``
thread, and results come back through queued Qt signals. Editing itself is in ``wave_dojo.app``,
without Qt.
"""
