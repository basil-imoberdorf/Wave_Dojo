# Checkpoints and recompute instead of storing every frame

The ideas doc proposed computing all frames after each Scene change, storing them in RAM, and replaying them like a video. That does not fit the hardware. At about 20 cells per vacuum wavelength and one frame every 5 steps (needed for smooth wave motion), a single 2048² run needs about 10 GB for the Field view alone at half precision, and 4096² needs about 8× more, against 16 GB of system RAM. Instead, the Precompute runs the simulation once and saves a Checkpoint (the complete solver state) every few hundred steps. Playback and scrubbing load the nearest Checkpoint and recompute forward on the GPU. Measured speed on an RTX 2070 SUPER is about 6,900 steps/s at 2048² and about 1,500 steps/s at 4096², so smooth 60 fps playback needs only a few percent of the GPU. The user experience is unchanged (edit, Precompute, then play or scrub) and display settings stay fully adjustable.

## Consequences

- The solver must give exactly the same result every time it runs from a given Checkpoint. Kernels must avoid unordered floating-point reductions (for example atomics) in the time step.
- The Checkpoint must contain everything the time step reads, including the running intensity average.
- Rendering happens on the GPU: the visible region is cropped, resampled to the view's pixel size and colormapped there, and only a screen-sized image is copied to Qt. Copying a full field to the host took about 110 ms in testing, too slow for 60 fps.
