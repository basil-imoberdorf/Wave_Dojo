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

The very first start measures how fast your machine is, which takes about 1.5 seconds. To open a saved Project straight away, add its file:

```
uv run wave-dojo my_project.json
```

## Your first setup

1. Drag a **Line Source** from the Builder on the right to near the left border of a view. The waves are computed by themselves and start to play.
2. Drag a **Biconvex Lens** to its right. Near the middle of the Scene a green line appears: items snap to it, so the Source and the Lens end up at the same height.
3. Wait a few seconds. The light meets in a focus behind the Lens.
4. Click the Lens and change its *Front radius* in the Properties panel on the left. The focus moves.

![Dragging a Lens from the Builder onto a view: its outline follows the mouse, and the green line shows that it is on the middle of the Scene](docs/images/dragging.png)

While the new waves are being computed, the old ones are shown in grey with stripes, because they no longer belong to the Scene. If that would take longer than about 10 seconds, it doesn't start by itself: press **Precompute** at the bottom right.

## What else it can do

- **Optical design.** Put Lenses and mirrors on an *Optical Axis*: they stay lined up, and you move them along it. Select the axis to see where all its Lenses together focus. Touching Lenses can be cemented.
- **Snapping.** What you drag jumps to the middle of the Scene, to the line of an axis, to focal points and to the place of other items. So a telescope can be focused by dragging alone.
- **Before and after.** Switch any Lens, mirror or Source off and on again with the eye in the Project tree or with H.
- **Probes.** Drag a *Probe* across a focus or let it snap into it, and a small window, the *Scope*, plots the wave along it while it moves, also with a curve for each wavelength.
- **Surfaces that aren't circles:** a parabolic mirror and an aspheric Lens are in the Builder.
- **White light.** A Source can emit several wavelengths at once, by default red, green and blue. Each has its own refractive index in glass, so prisms and gratings split the light. Three wavelengths make three beams, not a rainbow.
- **Diffraction gratings** of mirrors, glass or absorbers. While one is selected, rays show where its orders go, in the colours of the light.
- **The grid itself:** two buttons above each view show the cells that the waves are computed on, and the raw value of each cell instead of a smooth picture.
- **Colormaps:** five for the field and five for the intensity. In all of those for the field, crests and troughs differ in colour, and zero is black or white.
- **Colours of light:** with several wavelengths, both views show each in its own colour, added up as light.

**All controls, what the picture can't show, and what the examples are about** are in the help: press F1, or [read it here](src/wave_dojo/gui/help.md).

## Examples

*File → Examples* has nine. In one of them, white light meets a prism and a Diffraction grating. Both split it into red, green and blue, but in opposite order: the prism bends blue the most, the grating red. The dispersion of the prism's glass is exaggerated (its Abbe number is 10, while real glasses have 20 to 95), because with a real one the colours would still overlap at the end of such a small Scene.

![White light on a prism and on a Diffraction grating: both split it into red, green and blue beams, in opposite order. The Scope plots a peak for each colour](docs/images/white_light.png)

Three others are real instruments, about a thousand times smaller:

- **Cooke triplet:** three Lenses that make a flat image, and a single Lens to exchange them with.
- **Telescope:** a cemented objective and an eyepiece of four Lenses. The light of a star that arrives at 2° leaves at about 8.6°, on the other side of the axis.
- **Newtonian telescope:** a parabolic main mirror, a flat mirror that turns the light out of the tube, and one Lens as the eyepiece.

![The Cooke triplet: a straight and a 20° beam meet in the image plane, where a Probe lies. The Scope plots both foci](docs/images/cooke_triplet.png)

![The telescope: the light of a star at 2° leaves the eyepiece downwards, at a larger angle](docs/images/telescope.png)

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

The example files are generated by `examples/make_examples.py`. Change that script and run it again rather than editing the JSON files. Their titles are in `src/wave_dojo/app/examples.py`, and what they show is said in `src/wave_dojo/gui/help.md`.
