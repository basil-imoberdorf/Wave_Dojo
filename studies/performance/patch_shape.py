import sys
p = sys.argv[1]; s = open(p, encoding="utf-8").read()
def sub(old, new, count=1):
    global s
    assert s.count(old) >= 1, old
    s = s.replace(old, new) if count == 0 else s.replace(old, new, count)
a = s.index("@ti.func\ndef _laplacian("); b = s.index("@ti.func\ndef _next_value(")
s = s[:a] + '''@ti.func
def _laplacian(field, material_index, cell, ix, iy, cells_x, cells_y):
    """L u^n [u] at one cell in grid units (no 1/dx²): the fourth-order stencil, with a ±2
    neighbour left out where the ±1 neighbour between them is reflective (index 0; SPEC §3.3,
    ``scheme.reference_laplacian``). Cell (ix, iy) sits at ix · cells_y + iy."""
    total = cells_x * cells_y
    east = ti.select(ix + 1 < cells_x, cell + cells_y, cell + cells_y - total)
    west = ti.select(ix > 0, cell - cells_y, cell - cells_y + total)
    north = ti.select(iy + 1 < cells_y, cell + 1, cell + 1 - cells_y)
    south = ti.select(iy > 0, cell - 1, cell - 1 + cells_y)
    far_east = ti.select(ix + 2 < cells_x, cell + 2 * cells_y, cell + 2 * cells_y - total)
    far_west = ti.select(ix > 1, cell - 2 * cells_y, cell - 2 * cells_y + total)
    far_north = ti.select(iy + 2 < cells_y, cell + 2, cell + 2 - cells_y)
    far_south = ti.select(iy > 1, cell - 2, cell - 2 + cells_y)
    near_sum = field[east] + field[west] + field[north] + field[south]  # [u]
    far_sum = (
        ti.select(material_index[east] != 0, field[far_east], 0.0)
        + ti.select(material_index[west] != 0, field[far_west], 0.0)
        + ti.select(material_index[north] != 0, field[far_north], 0.0)
        + ti.select(material_index[south] != 0, field[far_south], 0.0)
    )  # [u] the ±2 neighbours
    return (
        2.0 * LAPLACIAN_CENTRE_WEIGHT * field[cell]
        + LAPLACIAN_NEAR_WEIGHT * near_sum
        + LAPLACIAN_FAR_WEIGHT * far_sum
    )


''' + s[b:]
sub("    active_box_value: ti.template(),\n", "    active_box_value: ti.template(),\n    grid_shape: ti.template(),\n", 0)
a = s.index("    for ix, iy in field:\n"); b = s.index("@ti.func\ndef _signal_rate(")
body = '''    for cell in field:
        intensity_rate = intensity_rate_value[None]
        cells_x, cells_y = grid_shape[0], grid_shape[1]
        ix = ti.raw_div(cell, cells_y)
        iy = cell - ix * cells_y
        if ix < cells_x and _in_box(active_box_value[None], ix, iy):
            material = ti.cast(material_index[cell], ti.i32)  # [-] entry of the two tables
            damping = (
                sponge_half_damping_x[ix] + sponge_half_damping_y[iy] + half_damping[material]
            )  # [-] d
            next_value = _next_value(
                field[cell],
                previous_field[cell],
                step_coefficient[material],
                damping,
                _laplacian(field, material_index, cell, ix, iy, cells_x, cells_y),
            )  # [u] u^(n+1)
            previous_field[cell] = next_value  # only this thread reads or writes this cell
            if ti.static(update_intensity):
                intensity[cell] += intensity_rate * (next_value * next_value - intensity[cell])
'''
s = s[:a] + body + "\n\n" + s[b:]
a = s.index("    for ix, iy in field:\n"); b = s.index("    # a fixed range: a bound read from the GPU")
s = s[:a] + body + s[b:]
sub("""        old_value = previous_field[ix, iy]  # [u] u^(n+1) without Sources
""", """        cell = ix * grid_shape[1] + iy
        old_value = previous_field[cell]  # [u] u^(n+1) without Sources
""")
sub("        previous_field[ix, iy] = new_value\n", "        previous_field[cell] = new_value\n")
sub("            intensity[ix, iy] = intensity[ix, iy] + intensity_rate * (", "            intensity[cell] = intensity[cell] + intensity_rate * (")
# render and sample
sub("    cells_x, cells_y = source.shape\n", "    cells_x, cells_y = grid_shape[0], grid_shape[1]\n", 0)
sub("    source: ti.template(),\n", "    source: ti.template(),\n    grid_shape: ti.template(),\n", 0)
for i, j in (("ix", "iy"), ("ix", "next_iy"), ("next_ix", "iy"), ("next_ix", "next_iy")):
    sub(f"source[{i}, {j}]", f"source[{i} * cells_y + {j}]", 0)
sub("""        automatic_high = _render(
            source,
""", """        automatic_high = _render(
            source,
            self._grid_shape,
""")
sub("            _render(source, output, table,", "            _render(source, self._grid_shape, output, table,")
sub("_sample_bilinear(source, centre_x", "_sample_bilinear(source, self._grid_shape, centre_x")
# solver
sub("def _allocate(self, shape: tuple[int, int], index_dtype) -> None:", "def _allocate(self, capacity: int, index_dtype) -> None:")
sub("""        if max(shape) > MAXIMUM_GRID_CELLS:
            raise ValueError(f"the grid {shape} has more than {MAXIMUM_GRID_CELLS} cells per axis")
""", "        self._cell_capacity = capacity\n")
sub("            builder.dense(ti.ij, shape).place(grid_field)", "            builder.dense(ti.i, capacity).place(grid_field)")
sub("builder.dense(ti.i, shape[0]).place", "builder.dense(ti.i, MAXIMUM_GRID_CELLS + 1).place")
sub("builder.dense(ti.i, shape[1]).place", "builder.dense(ti.i, MAXIMUM_GRID_CELLS + 1).place")
sub("        self._rate_value = ti.field(ti.f32)\n", "        self._grid_shape = ti.field(ti.i32)\n        builder.dense(ti.i, 2).place(self._grid_shape)\n        self._rate_value = ti.field(ti.f32)\n")
sub("""        if (
            self._medium is None
            or medium.shape != self._medium.shape
            or self._material_index.dtype != index_dtype
        ):
            self._free()
            self._allocate(medium.shape, index_dtype)
""", """        if max(medium.shape) > MAXIMUM_GRID_CELLS:
            raise ValueError(
                f"the grid {medium.shape} has more than {MAXIMUM_GRID_CELLS} cells per axis"
            )
        cell_count = medium.shape[0] * medium.shape[1]  # [-]
        if (
            self._snode_tree is None
            or not self._cell_capacity / 4 <= cell_count <= self._cell_capacity
            or self._material_index.dtype != index_dtype
        ):
            self._free()
            self._allocate(cell_capacity(cell_count), index_dtype)
        self._grid_shape.from_numpy(np.array(medium.shape, dtype=np.int32))
""")
sub("""        self._sponge_half_damping_x.from_numpy(sponge_x)
        self._sponge_half_damping_y.from_numpy(sponge_y)
""", """        for profile, values in (
            (self._sponge_half_damping_x, sponge_x),
            (self._sponge_half_damping_y, sponge_y),
        ):
            padded = np.zeros(MAXIMUM_GRID_CELLS + 1, dtype=np.float32)
            padded[: values.size] = values
            profile.from_numpy(padded)
""")
sub("""                self._box_value,
            )""", """                self._box_value,
                self._grid_shape,
            )""") if """                self._box_value,
            )""" in s else sub("                self._box_value,\n", "                self._box_value,\n                self._grid_shape,\n")
sub("# ============================================\n# SOLVER\n", '''def cell_capacity(cell_count: int) -> int:
    """The smallest 2^k or 3 · 2^k that holds so many cells: every grid up to there uses the same
    fields and the same compiled kernels."""
    power = 1 << max(cell_count - 1, 0).bit_length()
    return power * 3 // 4 if cell_count <= power * 3 // 4 else power


# ============================================
# SOLVER
''')
open(p, "w", encoding="utf-8", newline="\n").write(s)
q = p.replace("taichi_solver.py", "cuda_memory.py"); c = open(q, encoding="utf-8").read()
c = c.replace("    x, y = a.shape[0] - 1, a.shape[1] - 1\n", "    last = a.shape[0] - 1\n").replace("for place in ([0, 0], [x, y])", "for place in ([0], [last])").replace("fields[0].shape[0] * fields[0].shape[1]", "fields[0].shape[0]")
open(q, "w", encoding="utf-8", newline="\n").write(c)
