# Wave Dojo

Build small optical setups out of lenses, mirrors, prisms and light sources, and watch how waves travel through them. The waves are simulated on the graphics card in two dimensions. The picture shows the right physics, but it is made for looking and understanding, not for designing real lenses.

![The editor: a plane wave comes from a Line Source on the left and is focused by a biconvex Lens](docs/images/editor.png)

The upper view shows the wave itself at one moment, the lower one its intensity, averaged over a short time.

## Installing and starting

You need Python 3.13, [uv](https://docs.astral.sh/uv/) and an NVIDIA graphics card.

```
uv sync              # once: installs everything into .venv
uv run wave-dojo     # starts with an empty Scene
```

The very first start measures how fast your machine is, which takes about 7 seconds. To open a saved Project straight away, add its file, for example one of those in `examples/`:

```
uv run wave-dojo examples/plano_convex_lens.json
```

## Your first setup

1. Drag a **Line Source** from the Builder on the right to near the left border of a view. The waves are computed by themselves and start to play.
2. Drag a **Biconvex Lens** to its right. Near the middle of the Scene a green line appears: items snap to it, so the Source and the Lens end up at the same height.
3. Wait a few seconds. The light meets in a focus behind the Lens.
4. Click the Lens and change its *Front radius* in the Properties panel on the left. The focus moves.

![Dragging a Lens from the Builder onto a view: its outline follows the mouse, and the green line shows that it is on the middle of the Scene](docs/images/dragging.png)

While the new waves are being computed, the old ones are shown in grey with stripes, because they no longer belong to the Scene. If that would take longer than about 10 seconds, it doesn't start by itself: press **Precompute** at the bottom right.

## Controls

| To | do this |
|---|---|
| Add something | drag it from the Builder onto a view, or double-click it |
| Select | click it in a view or in the Project tree |
| Move | drag the selected item, or use the arrow keys |
| Rotate | drag the bent arrow beside the selected item. It stops by itself at 0°, 90°, 180° and −90° |
| Change a size | drag one of the small white squares on the selected item: the width and height of a rectangle, the radius of a circle, the corners of a polygon, the aperture and thickness of a Lens, the length of a Line Source or Probe |
| Bend a Lens or mirror surface | drag the small white circle on it to the left or right. In between it becomes flat |
| Move straight, or rotate in steps of 15° | hold Shift while dragging |
| Drag without rounding and snapping | hold Alt while dragging |
| Cancel a drag, or deselect | Esc |
| Enter exact values | type them in the Properties panel, then press Enter. Other units work too, such as `550 nm`, `20 fs` or `25 %` |
| Rename, duplicate, delete | F2, Ctrl+D, Delete |
| See what something does | switch it off and on again: click the eye beside it in the Project tree, or select it and press H |
| Turn a Lens or mirror front to back | *Edit → Reverse* |
| Undo, redo | Ctrl+Z, Ctrl+Y |
| Zoom | mouse wheel |
| Pan | drag anywhere except on the selected item, or drag with the middle button |
| See the whole Scene | Home |
| Play, pause | Space |
| Jump to a moment | click on the time slider or drag it |
| Fullscreen | F11 |

On an item that looks small, some or all of the white handles are missing, so that they don't get in the way. Zoom in to see them.

**Two pink marks show where a Lens or curved mirror focuses.** The crosshair is the textbook focal point. The dot is where the light is expected to be brightest, if a plane wave fills the whole aperture. It lies a little closer, because of diffraction and because the outer rays are bent more. A shorter or tilted Line Source, or a Point Source, focuses somewhere else. A pale, broken crosshair marks a virtual focal point, from which the light only seems to come. The exact distances are in the Properties panel. A Lens on an Optical Axis shows its marks only while it is selected. Select the axis to see where all its Lenses together focus.

Every panel and either view can be closed. The View menu brings them back.

**Weak waves** become visible with the *Gain* slider above a view, or with *Auto*, which always fits the colours to what is shown.

**Every Source can have its own wavelength.** Without one it uses the Design Wavelength of the Scene. Glass bends all wavelengths equally for now, so a prism doesn't split colours yet.

**Line Sources and Gaussian Beams are one-sided at first:** they send their wave only in the direction of the arrow. Switch *One-sided* off in the Properties panel, and they send it both ways.

## Examples

`examples/` has a plano-convex Lens (also on a finer grid), a double slit, a prism and a concave mirror.

## For development

- Design: [docs/SPEC.md](docs/SPEC.md)
- Work packages and progress: [docs/PLAN.md](docs/PLAN.md), finished milestones in [docs/plan/](docs/plan/)
- Domain terms: [GLOSSARY.md](GLOSSARY.md)
- Decisions: [docs/adr/](docs/adr/)

```
uv run pytest                                # run the tests
uv run ruff check                            # lint
uv run python benchmarks/bench_solver.py     # solver throughput
uv run python benchmarks/bench_precompute.py # Precompute, seek and estimates
```

The GPU kernels in `src/wave_dojo/solver/wave_kernels.cu` are compiled to `wave_kernels.ptx`, which is committed. After a change, run `uv run python -m wave_dojo.solver.compile_kernels` and commit both files.

The example files are generated by `examples/make_examples.py`. Change that script and run it again rather than editing the JSON files.
