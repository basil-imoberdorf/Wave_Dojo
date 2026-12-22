import re, sys
p = sys.argv[1]; s = open(p, encoding="utf-8").read()
def sub(old, new, count=1):
    global s
    assert s.count(old) >= 1, old
    s = s.replace(old, new) if count == 0 else s.replace(old, new, count)
# --- kernels: palette instead of C and d_m
sub("def _laplacian(field, step_coefficient, ix, iy):", "def _laplacian(field, material_index, ix, iy):")
for a, b in (("[east, iy]", 0), ("[west, iy]", 0), ("[ix, north]", 0), ("[ix, south]", 0)):
    sub(f"step_coefficient{a} > 0.0", f"material_index{a} != 0")
sub("""    step_coefficient: ti.template(),
    half_damping: ti.template(),
""", """    material_index: ti.template(),
    step_coefficient: ti.template(),
    half_damping: ti.template(),
""", 0)
sub("    read_damping: ti.template(),\n", "", 0)
for indent in ("            ",):
    sub(f"""{indent}damping = sponge_half_damping_x[ix] + sponge_half_damping_y[iy]  # [-] d
{indent}if ti.static(read_damping):
{indent}    damping += half_damping[ix, iy]
""", f"""{indent}material = ti.cast(material_index[ix, iy], ti.i32)  # [-] entry of the two tables
{indent}damping = (
{indent}    sponge_half_damping_x[ix] + sponge_half_damping_y[iy] + half_damping[material]
{indent})  # [-] d
""", 0)
sub("step_coefficient[ix, iy],\n", "step_coefficient[material],\n", 0)
sub("_laplacian(field, step_coefficient, ix, iy)", "_laplacian(field, material_index, ix, iy)", 0)
# --- allocation
sub("""        fields = [ti.field(ti.f32) for _ in range(5)]
""", """        fields = [ti.field(ti.f32) for _ in range(3)]
        self._material_index = ti.field(index_dtype)
        fields.append(self._material_index)
""")
sub("def _allocate(self, shape: tuple[int, int]) -> None:", "def _allocate(self, shape: tuple[int, int], index_dtype) -> None:")
sub("""        self._snode_tree = builder.finalize()
        (
            self._first_buffer,
            self._second_buffer,
            self._intensity,
            self._step_coefficient,
            self._half_damping,  # the absorbing Materials' part d_m only
        ) = fields
""", """        self._step_coefficient = ti.field(ti.f32)  # C per kind of cell
        self._half_damping = ti.field(ti.f32)  # d_m per kind of cell
        kinds = 256 if index_dtype == ti.u8 else 65536
        builder.dense(ti.i, kinds).place(self._step_coefficient)
        builder.dense(ti.i, kinds).place(self._half_damping)
        self._snode_tree = builder.finalize()
        self._first_buffer, self._second_buffer, self._intensity, _ = fields
        self._addresses = dict(zip(fields, field_addresses(*fields), strict=True))
""")
sub("""        if self._medium is None or medium.shape != self._medium.shape:
            self._free()
            self._allocate(medium.shape)
        self._step_coefficient.from_numpy(medium.step_coefficient())
        self._half_damping.from_numpy(medium.material_half_damping())
""", """        index, coefficient, damping = medium_palette(medium.coefficient, medium.damping)
        index_dtype = ti.u8 if index.dtype == np.uint8 else ti.u16
        if (
            self._medium is None
            or medium.shape != self._medium.shape
            or self._material_index.dtype != index_dtype
        ):
            self._free()
            self._allocate(medium.shape, index_dtype)
        copy_to_gpu(self._addresses[self._material_index], index)
        self._step_coefficient.from_numpy(
            (COURANT_SQUARED * coefficient.astype(np.float64)).astype(np.float32)
        )
        self._half_damping.from_numpy(
            (damping.astype(np.float64) * (medium.time_step / 2.0)).astype(np.float32)
        )
""")
sub("        self._reads_damping = medium.has_absorbing_material\n", "")
sub("""        self._reflective_mask = medium.reflective_mask
        self._closed_axes = closed_axes(self._reflective_mask)
""", """        self._host_index = index
        self._closed_axes = closed_axes(index == 0)
""")
sub("""        self._first_buffer.fill(0.0)
        self._second_buffer.fill(0.0)
        self._intensity.fill(0.0)
""", """        for grid_field in (self._first_buffer, self._second_buffer, self._intensity):
            clear(self._addresses[grid_field], 4 * self.shape[0] * self.shape[1])
""")
sub("""        return SolverState(
            step_number=self._step_number,
            field=self._field.to_numpy(),
            previous_field=self._previous_field.to_numpy(),
            intensity=self._intensity.to_numpy(),
        )
""", """        ti.sync()  # a kernel Taichi has queued but not launched yet
        return SolverState(
            step_number=self._step_number,
            field=self._to_host(self._field),
            previous_field=self._to_host(self._previous_field),
            intensity=self._to_host(self._intensity),
        )

    def _to_host(self, grid_field) -> np.ndarray:
        array = np.empty(self.shape, dtype=np.float32)
        copy_to_host(array, self._addresses[grid_field])
        return array
""")
sub("""        reflective = self._reflective_mask
        if np.any(state.field[reflective] != 0.0) or np.any(
            state.previous_field[reflective] != 0.0
        ):
""", """        if nonzero_in_reflective_cells(self._host_index, state.field, state.previous_field):
""")
sub("""        self._field.from_numpy(state.field)
        self._previous_field.from_numpy(state.previous_field)
        self._intensity.from_numpy(state.intensity)
""", """        ti.sync()
        copy_to_gpu(self._addresses[self._field], state.field)
        copy_to_gpu(self._addresses[self._previous_field], state.previous_field)
        copy_to_gpu(self._addresses[self._intensity], state.intensity)
""")
sub("        key = (with_sources, field_is_first, self._reads_damping)\n", "        key = (with_sources, field_is_first)\n")
sub("""                self._intensity,
                self._step_coefficient,
""", """                self._intensity,
                self._material_index,
                self._step_coefficient,
""")
sub("                self._reads_damping,\n", "")
sub("""from wave_dojo.solver.interface import""", """from wave_dojo.solver.cuda_memory import clear, copy_to_gpu, copy_to_host, field_addresses
from wave_dojo.solver.interface import""")
sub("""from wave_dojo.solver.rendering import""", """from wave_dojo.solver.medium_palette import medium_palette, nonzero_in_reflective_cells
from wave_dojo.solver.rendering import""")
sub("""from wave_dojo.solver.scheme import (
""", """from wave_dojo.solver.scheme import (
    COURANT_SQUARED,
""")
open(p, "w", encoding="utf-8", newline="\n").write(s)
