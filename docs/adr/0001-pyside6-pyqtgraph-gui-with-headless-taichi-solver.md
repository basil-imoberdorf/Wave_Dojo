# PySide6 + pyqtgraph GUI, with Taichi as a headless solver behind its own interface

*Partly replaced by [ADR 0007](0007-native-cuda-solver-replaces-taichi.md): a native CUDA solver has taken Taichi's place (WP3.6). It was exchanged behind the solver interface, as this decision intended. The GUI with PySide6 and pyqtgraph, and the solver interface, stay.*

Taichi's built-in window system (GGUI) cannot provide what the design requires: a menu bar, dockable left/middle/right panels, a project tree, drag-and-drop from a builder palette, and linked zoom between the Field view and the Intensity view. We therefore build the GUI with PySide6 (Qt) and pyqtgraph, and Taichi runs only as a compute backend with no window. The solver sits behind a small interface of its own, so Taichi can be replaced (for example by CuPy or NVIDIA Warp) without touching the GUI. Taichi's development has slowed considerably, which makes that escape route worth keeping.

## Considered Options

- **Taichi GGUI only:** the fewest dependencies, but it would mean giving up most of the GUI requirements.
- **Dear PyGui:** lighter and has docking, but it is weaker for the tree, property-editor and shape-editing work the builder needs.
