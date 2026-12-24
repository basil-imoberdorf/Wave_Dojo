# Wave Dojo

An application for building 2D optical setups (lenses, mirrors, sources) and watching how scalar waves propagate through them. Its purpose is physically honest, qualitative visualization, not quantitative lens design.

## Language

### Setup

**Project**:
The saved unit of work: one Scene together with its Simulation settings and Display settings.
_Avoid_: Setup, file, workspace

**Scene**:
The simulation domain (its extent, grid resolution and boundary conditions) and everything placed in it.
_Avoid_: Domain (for the whole thing), world, canvas

**Optical Element**:
A placed shape with a Material, used as a lens, mirror, prism or light block.
_Avoid_: Object, geometric object, parameterized object, component

**Material**:
What an Optical Element is made of. It is one of three kinds: transparent (has a refractive index), reflective (the wave is held at zero inside it), or absorbing (damps the wave).
_Avoid_: Medium, substance

**Material Library**:
The set of named transparent Materials (for example N-BK7, fused silica, CaF₂), each defined by a dispersion formula, plus the entry *Custom n*, whose refractive index is typed, with an Abbe number if it should depend on the wavelength.
_Avoid_: Glass catalogue, presets

**Absorption length**:
The distance over which an absorbing Material reduces a wave's amplitude to 1/e at the Design Wavelength. It is how the interface shows the strength of absorption.
_Avoid_: Damping, sigma (in the UI), penetration depth

**Design Wavelength**:
The vacuum wavelength of a Scene that every Source emits that has no wavelength of its own. Focal points, focal lengths and the typed value of a Custom n hold for it. The light of another wavelength meets the refractive index that a Material has there.
_Avoid_: Reference wavelength, lambda (in the UI)

**Spectrum**:
The list of wavelengths, each with a colour, that belongs to a Scene. A Source can emit all of them at once instead of a single one, except those that are Switched off. By default they are red, green and blue, which together look white.
_Avoid_: White light (it need not be white), palette, colour channels, colour mode

**Abbe number**:
The number V that says how little a transparent Material spreads the colours: the smaller, the stronger its dispersion. Real glasses have about 20 to 95.
_Avoid_: Dispersion (as a number), V-number

**Period**:
One oscillation period at the Design Wavelength. The interface uses it as the unit for simulated time and playback speed. Only a Source's ramp time and envelope width count in Periods of the Source's own wavelength, if it has one.
_Avoid_: Cycle

**Lens**:
An Optical Element bounded by two curved or flat surfaces, defined by surface radii R₁ and R₂, centre thickness, clear aperture and a transparent Material.
_Avoid_: Flattened circle, lens object

**Conic constant**:
The number K that says which curve a surface of a Lens or Curved Mirror follows: 0 is a circle, −1 a parabola, between them and above 0 lie ellipses, and below −1 hyperbolas. The radius holds at the vertex.
_Avoid_: Asphericity, eccentricity

**Focal point**:
The textbook point where a Lens or Curved Mirror, a cemented group, or all Lenses on an Optical Axis together, focus light that arrives along the axis, for rays close to the axis. A crosshair marks it. If a flat mirror turns the light before it gets there, the Focal point is *reflected*: it is the mirror image, where the light really meets. It is *virtual* where the light only seems to come from it.
_Avoid_: Focus (without saying which), paraxial focus (in the UI)

**Expected focus**:
The point on the axis of a Lens or Curved Mirror where a plane wave that fills its aperture is calculated to be brightest. A dot marks it. It usually lies closer to the element than the Focal point, because of aberration and diffraction.
_Avoid_: Real focus, true focus, best focus

**Afocal**:
Said of the Lenses on an Optical Axis if parallel light leaves them parallel, as in a telescope or a beam expander. They have a magnification instead of a focal length.
_Avoid_: Collimated (that is the light), infinite focal length

**Cemented**:
Said of two neighbours on an Optical Axis that touch and share one surface. There is no vacuum between them, and it is no overlap. Lenses that are cemented one after the other are a *cemented group*, which counts as one Lens for its focal points. A docking sign "=" marks the common surface.
_Avoid_: Glued, merged

**Curved Mirror**:
An Optical Element with one surface defined like a Lens surface and a reflective Material.
_Avoid_: Concave/convex object

**Basic Shape**:
An Optical Element defined by simple geometry (rectangle, circle, ellipse, polygon, Diffraction grating), used for prisms, stops, blockers and gratings.
_Avoid_: Primitive, generic object

**Diffraction grating**:
A Basic Shape made of equal bars with slits between them, at a constant spacing d. It sends light into several Diffraction orders.
_Avoid_: Grid (that is the solver's), grille, multi-slit

**Diffraction order**:
One of the directions in which a Diffraction grating sends light, with the number m in sin θ = m λ/d. Order 0 goes straight on.
_Avoid_: Order (alone, as elements have a tree order), mode, diffraction peak

**Chromatic shift**:
The distance between the Focal points of the outermost two wavelengths in use, along the axis.
_Avoid_: Chromatic aberration (the whole effect), colour error

**Pose**:
The position (x, y) and rotation angle of an Optical Element, Source or Probe in the Scene.
_Avoid_: Transform, placement, location

**Optical Axis**:
A straight line in the Scene that owns an ordered sequence of Optical Elements, each positioned by its Gap to the previous one.
_Avoid_: Rail, guide line, alignment line

**Gap**:
The distance along an Optical Axis between an Optical Element and the one before it.
_Avoid_: Spacing, offset

**Source**:
Anything placed in the Scene that emits waves. Its shape is a Point Source, Line Source or Gaussian Beam, and its time signal is a Continuous Wave, a Pulse or a Wave Packet. It has a wavelength of its own, follows the Design Wavelength, or emits the Spectrum.
_Avoid_: Light source, emitter

**Point Source**:
A Source that emits from a single point.

**Line Source**:
A Source that emits from a line segment with uniform amplitude, producing a plane wave over a finite aperture.
_Avoid_: Plane wave source

**Gaussian Beam**:
A Line Source with a Gaussian amplitude profile across its length.

**One-sided**:
Said of a Line Source or Gaussian Beam that emits only along its own +x direction. A two-sided one emits the same wave to both sides.
_Avoid_: One-way, unidirectional, directional, forward-only

**Continuous Wave**:
A Source time signal that oscillates at one frequency without end after a smooth ramp-up.
_Avoid_: CW (in the UI), harmonic source

**Pulse**:
A Source time signal made of a sine wave under a Gaussian envelope.

**Wave Packet**:
A Source time signal made of a single smoothly windowed cycle.
_Avoid_: Wavelet

### Boundaries

**Edge**:
One of the four sides of the Scene. An Edge is reflective or absorbing, unless its axis is periodic, in which case both opposite Edges connect to each other.
_Avoid_: Wall, border

**Sponge Layer**:
The damping region placed automatically just outside an absorbing Edge so that outgoing waves leave without reflecting. It is not part of the visible Scene.
_Avoid_: PML (it is not one), absorber

**Probe**:
A line segment in the Scene that measures the wave along it. The Scope plots the result.
_Avoid_: Scope (that is the window), sensor, detector

### Running

**Precompute**:
The simulation from rest to the end that a Scene change triggers, which produces the Checkpoints needed for playback. It consists of one Wavelength run for every wavelength that a Source emits.
_Avoid_: Bake, render, solve

**Wavelength run**:
The part of a Precompute that computes the waves of one wavelength: those of all Sources that emit it, with every refractive index at this wavelength. All of them have the same grid and advance together, and the views show the sum of their waves.
_Avoid_: Pass, channel, layer

**Checkpoint**:
A saved copy of the complete state of all Wavelength runs at one time step, from which playback can recompute any later moment.
_Avoid_: Snapshot, keyframe, frame

**Active region**:
The box of grid cells the waves can have reached so far. Outside it the field and the Intensity are exactly 0, so the solver skips those cells.
_Avoid_: Bounding box, light cone, wavefront

**Frame**:
One displayed image of the Field view or Intensity view. Frames are computed for display and never stored.
_Avoid_: Time step (a Frame usually spans several)

**Raw values**:
A way to draw Frames in which every pixel has the value of the one grid cell it lies in. By default the values are interpolated between the cells, and averaged when zoomed out.
_Avoid_: Nearest neighbour, pixelated, unprocessed

**Preview**:
A Frame shown while the Precompute it belongs to is still running. It shows the moment on screen, or the waves on their way to it if that takes long.
_Avoid_: Draft, partial Frame, intermediate result

**Outdated**:
Said of Frames and Checkpoints that were computed from a different Scene or duration than the current one. Outdated Frames are greyed out.
_Avoid_: Stale, dirty, invalid

### Editing

**Switched off**:
Said of an Optical Element, Optical Axis, Source or Probe that stays in the Project but is ignored by the waves, to see what it does.
_Avoid_: Disabled, hidden (that is for overlays and panels), muted

**Reverse**:
To turn an Optical Element front to back without changing its Pose.
_Avoid_: Flip, mirror (that is an element)

**Edit**:
One change to the Scene or the Simulation settings that can be undone as a whole. A drag is one Edit.
_Avoid_: Command, action, transaction

**Builder**:
The panel whose items are dragged onto a view, or double-clicked, to add them to the Scene.
_Avoid_: Palette, toolbox, library

**Preset**:
A Builder item that starts a Lens or Curved Mirror from a particular shape, such as biconvex. It only sets the starting values, and the placed element doesn't remember it.
_Avoid_: Template, lens type

**Draft**:
The values typed in the Properties panel that are not applied yet, because their combination is invalid.
_Avoid_: Pending changes, buffer

**Tidy step**:
The round length (1, 2 or 5 times a power of ten, nearest to a fifth of the Design Wavelength) to which dragged positions are rounded.
_Avoid_: Grid (that is the solver's), snap distance

**Centre line**:
The horizontal line through the middle of the Scene, which attracts dragged and dropped nodes. While a node is on it, it shows as a guide line.
_Avoid_: Optical Axis (that is something else), midline, snap line

**Handle**:
A small mark on or beside the selected node that changes one thing about it when dragged. Every Handle is either the rotation handle or a shape handle.
_Avoid_: Knob, anchor, control point

**Rotation handle**:
The Handle that rotates the node: an arrow bent into a circle, beside the node.

**Shape handle**:
A Handle that changes one size of the node and leaves its Pose alone: a square for a length or a Polygon's vertex, a round one for a surface radius.
_Avoid_: Resize handle, grip

**Recovery copy**:
A copy of the open Project, written after every Edit and offered at the next start after a crash.
_Avoid_: Autosave, backup

### Viewing

**Scope**:
The small window that plots the waves along all Probes at the moment on screen.
_Avoid_: Probe strip, oscilloscope, plot window

**Field view**:
The plot showing the instantaneous scalar wave value u over the Scene.
_Avoid_: Field plot, wave plot

**Intensity view**:
The plot showing intensity, defined as the exponential moving average of u² with a time constant of two Periods. Every wavelength is averaged on its own, and their intensities are added up, so different wavelengths don't beat in it.
_Avoid_: Intensity plot, energy plot, amplitude plot

**Scene overlays**:
The outlines of the Scene and everything in it, drawn over the waves in both views. They always show the present Scene, also over Outdated Frames.
_Avoid_: Annotations, decorations, markers

**Colours of light**:
The way to draw Frames in which every wavelength has its own colour and all are added up as light. The Intensity view shows the intensities, the Field view the crests. It is chosen like a colormap. The other colormaps show the sum of all waves instead.
_Avoid_: True colours, RGB mode, false colours

**Gain**:
The display multiplier applied to the wave's amplitude before it is coloured, used to make weak waves visible. The Intensity view multiplies by its square. Both views share one Gain unless they are unlinked.
_Avoid_: Colour intensity, brightness, contrast

**Scale mode**:
How a view chooses the value range its colours span: fixed (from the largest Source amplitude) or auto (from the largest value the view shows in each Frame).
_Avoid_: Normalization, autoscale (as a noun)
