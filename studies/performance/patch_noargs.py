import sys
p = sys.argv[1]; s = open(p, encoding="utf-8").read()
def sub(old, new, count=1):
    global s
    assert s.count(old) >= 1, old
    s = s.replace(old, new) if count == 0 else s.replace(old, new, count)
sub("""    intensity_rate: ti.f32,
    active_box: ti.i64,
""", """    intensity_rate_value: ti.template(),
    active_box_value: ti.template(),
""", 0)
sub("    step_number: ti.i32,\n):", "    step_number_value: ti.template(),\n):")
sub("""    for ix, iy in field:
        if _in_box(active_box, ix, iy):
""", """    for ix, iy in field:
        intensity_rate = intensity_rate_value[None]
        if _in_box(active_box_value[None], ix, iy):
""", 0)
sub("""        ix = sources.segment_x[segment]
""", """        step_number = step_number_value[None]
        intensity_rate = intensity_rate_value[None]
        ix = sources.segment_x[segment]
""")
sub("""        self._snode_tree = builder.finalize()
        self._first_buffer""", """        self._rate_value = ti.field(ti.f32)
        self._box_value = ti.field(ti.i64)
        self._step_value = ti.field(ti.i32)
        for value in (self._rate_value, self._box_value, self._step_value):
            builder.dense(ti.i, 1).place(value) if False else builder.place(value)
        self._snode_tree = builder.finalize()
        self._first_buffer""")
sub("""        self._addresses = dict(zip(fields, field_addresses(*fields), strict=True))
""", """        self._addresses = dict(zip(fields, field_addresses(*fields), strict=True))
        self._box_address, self._step_address = scalar_addresses(self._box_value, self._step_value)
""")
sub("""        self._intensity_rate = medium.intensity_rate()  # [-]
""", """        self._rate_value[None] = medium.intensity_rate()  # [-]
        self._sent_box = None
""")
sub("""                packed_box = _pack_box(self._active_box)
                if self._sources_active(self._step_number):
                    self._launcher(with_sources=True)(
                        self._intensity_rate, packed_box, self._step_number
                    )
                else:
                    self._launcher(with_sources=False)(self._intensity_rate, packed_box)
""", """                if self._active_box != self._sent_box:
                    queue_int64(self._box_address, _pack_box(self._active_box))
                    self._sent_box = self._active_box
                with_sources = self._sources_active(self._step_number)
                if with_sources:
                    queue_int32(self._step_address, self._step_number)
                self._launcher(with_sources)()
""")
sub("""                self._intensity_rate,
                0,  # the packed box
""", """                self._rate_value,
                self._box_value,
""")
sub("_leapfrog_step_with_sources, *arguments, self._source_buffer, 0", "_leapfrog_step_with_sources, *arguments, self._source_buffer, self._step_value")
sub("import clear, copy_to_gpu, copy_to_host, field_addresses", "import (\n    clear,\n    copy_to_gpu,\n    copy_to_host,\n    field_addresses,\n    queue_int32,\n    queue_int64,\n    scalar_addresses,\n)")
open(p, "w", encoding="utf-8", newline="\n").write(s)
