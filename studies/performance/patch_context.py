import sys
p = sys.argv[1]; s = open(p, encoding="utf-8").read()
def sub(old, new, count=1):
    global s
    assert s.count(old) >= 1, old
    s = s.replace(old, new) if count == 0 else s.replace(old, new, count)
a = s.index("        self._make_context = compiled.make_launch_context"); b = s.index("# ============================================\n# SOURCES ON THE GPU")
s = s[:a] + '''        self._context = compiled.make_launch_context()  # no arguments, so it can be used again
        self._launch = self._program.launch_kernel

    def __call__(self) -> None:
        """Queue one launch."""
        self._launch(self._code, self._context)


''' + s[b:]
# the step number counts itself on the GPU: each kernel reads one counter and writes the other
sub("    step_number_value: ti.template(),\n):", "    step_number_value: ti.template(),\n    next_step_number_value: ti.template(),\n):")
sub("""        step_number = step_number_value[None]
""", """        step_number = step_number_value[None]
        if segment == 0:
            next_step_number_value[None] = step_number + 1
""")
sub("""    for segment in range(sources.entry_capacity):
        if segment >= sources.segment_count[None]:
            continue
        step_number = step_number_value[None]
        if segment == 0:
            next_step_number_value[None] = step_number + 1
""", """    for segment in range(sources.entry_capacity):
        step_number = step_number_value[None]
        if segment == 0:
            next_step_number_value[None] = step_number + 1
        if segment >= sources.segment_count[None]:
            continue
""")
sub("        self._step_value = ti.field(ti.i32)\n", "        self._step_values = (ti.field(ti.i32), ti.field(ti.i32))  # n for even n, for odd n\n")
sub("(self._rate_value, self._box_value, self._step_value)", "(self._rate_value, self._box_value, *self._step_values)")
sub("self._box_address, self._step_address = scalar_addresses(self._box_value, self._step_value)", "self._box_address, *self._step_addresses = scalar_addresses(self._box_value, *self._step_values)")
sub("""                if with_sources:
                    queue_int32(self._step_address, self._step_number)
                self._launcher(with_sources)()
""", """                if with_sources:
                    if self._counted_step != self._step_number:
                        queue_int32(self._step_addresses[self._step_number % 2], self._step_number)
                    self._counted_step = self._step_number + 1
                self._launcher(with_sources)()
""")
sub("        self._sent_box = None\n", "        self._sent_box = None\n        self._counted_step = None  # [-] the step number that the GPU has counted to\n")
sub("self._source_buffer, self._step_value", "self._source_buffer, *(self._step_values if field_is_first else self._step_values[::-1])")
# fast loop once nothing changes any more
sub("""        for _ in range(count):
            self._active_box = advanced_box(""", """        remaining = count
        while remaining > 0:
            if remaining > 1 and self._sent_box is not None and self._settled(remaining):
                pairs = remaining // 2
                with_sources = self._sources_active(self._step_number)
                first = self._launcher(with_sources)
                self._field, self._previous_field = self._previous_field, self._field
                second = self._launcher(with_sources)
                self._field, self._previous_field = self._previous_field, self._field
                if with_sources and self._counted_step != self._step_number:
                    queue_int32(self._step_addresses[self._step_number % 2], self._step_number)
                launch = first._launch
                first_code, first_context = first._code, first._context
                second_code, second_context = second._code, second._context
                for _ in range(pairs):
                    launch(first_code, first_context)
                    launch(second_code, second_context)
                self._step_number += 2 * pairs
                if with_sources:
                    self._counted_step = self._step_number
                remaining -= 2 * pairs
                continue
            remaining -= 1
            self._active_box = advanced_box(""")
sub("    def _launcher(self, with_sources: bool)", '''    def _settled(self, count: int) -> bool:
        """Whether the next count steps all use the whole grid and the same kernels."""
        box = self._active_box
        if box is None or box != self._sent_box or box.cell_count != self.shape[0] * self.shape[1]:
            return False
        first, last = self._step_number, self._step_number + count - 1
        return not any(
            first < start <= last or (stop is not None and first <= stop < last)
            for start, stop in self._source_windows
        )

    def _launcher(self, with_sources: bool)''')
open(p, "w", encoding="utf-8", newline="\n").write(s)
q = p.replace("taichi_solver.py", "cuda_memory.py"); c = open(q, encoding="utf-8").read()
a = c.index("@ti.kernel\ndef _scalar_addresses"); b = c.index("def queue_int32")
c = c[:a] + '''@ti.kernel
def _scalar_addresses(a: ti.template(), b: ti.template(), c: ti.template()) -> (
    ti.types.vector(3, ti.u64)
):
    return ti.Vector([ti.get_addr(field, []) for field in (a, b, c)], ti.u64)


def scalar_addresses(*fields) -> list[int]:
    """GPU address [byte] of three fields of shape ()."""
    return [int(value) for value in _scalar_addresses(*fields)]


''' + c[b:]
open(q, "w", encoding="utf-8", newline="\n").write(c)
