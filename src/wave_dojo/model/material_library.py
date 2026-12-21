"""The Material Library: the named transparent Materials a Project can refer to (SPEC §3.2).

WP1.2 only needs the names, to reject unknown Materials. WP1.3 adds the Sellmeier coefficients,
their cited primary sources and the evaluation of n at the Design Wavelength. The names here are
the keys stored in Project files: renaming one breaks existing files.
"""

MATERIAL_LIBRARY_NAMES = ("N-BK7", "N-SF11", "Fused silica", "CaF2")
