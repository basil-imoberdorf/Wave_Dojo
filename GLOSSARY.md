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
The set of named transparent Materials (for example N-BK7, fused silica, CaF₂), each defined by a dispersion formula, plus a custom fixed-index entry.
_Avoid_: Glass catalogue, presets

**Design Wavelength**:
The single vacuum wavelength shared by every Source in a Scene, at which every Material's refractive index is evaluated.
_Avoid_: Reference wavelength, lambda (in the UI)

**Period**:
One oscillation period at the Design Wavelength. The interface uses it as the unit for simulated time and playback speed.
_Avoid_: Cycle

**Lens**:
An Optical Element bounded by two curved or flat surfaces, defined by surface radii R₁ and R₂, centre thickness, clear aperture and a transparent Material.
_Avoid_: Flattened circle, lens object

**Curved Mirror**:
An Optical Element with one surface defined like a Lens surface and a reflective Material.
_Avoid_: Concave/convex object

**Basic Shape**:
An Optical Element defined by simple geometry (rectangle, circle, ellipse, polygon), used for prisms, stops and blockers.
_Avoid_: Primitive, generic object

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
Anything placed in the Scene that emits waves. Its shape is a Point Source, Line Source or Gaussian Beam, and its time signal is a Continuous Wave, a Pulse or a Wave Packet.
_Avoid_: Light source, emitter

**Point Source**:
A Source that emits from a single point.

**Line Source**:
A Source that emits from a line segment with uniform amplitude, producing a plane wave over a finite aperture.
_Avoid_: Plane wave source

**Gaussian Beam**:
A Line Source with a Gaussian amplitude profile across its length.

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
A line segment between two points that measures the wave along it and plots the result.
_Avoid_: Scope, sensor, detector

### Running

**Precompute**:
The single simulation run triggered by a Scene change, which produces the Checkpoints needed for playback.
_Avoid_: Bake, render, solve

**Checkpoint**:
A saved copy of the complete solver state at one time step, from which playback can recompute any later moment.
_Avoid_: Snapshot, keyframe, frame

**Active region**:
The box of grid cells the waves can have reached so far. Outside it the field and the Intensity are exactly 0, so the solver skips those cells.
_Avoid_: Bounding box, light cone, wavefront

**Frame**:
One displayed image of the Field view or Intensity view. Frames are computed for display and never stored.
_Avoid_: Time step (a Frame usually spans several)

### Viewing

**Field view**:
The plot showing the instantaneous scalar wave value u over the Scene.
_Avoid_: Field plot, wave plot

**Intensity view**:
The plot showing intensity, defined as the exponential moving average of u² with a time constant of two Periods.
_Avoid_: Intensity plot, energy plot, amplitude plot

**Gain**:
The display multiplier applied on top of the fixed colour scale of the Field view and Intensity view, used to make weak waves visible.
_Avoid_: Colour intensity, brightness, contrast
