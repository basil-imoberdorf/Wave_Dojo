# One run per wavelength, all on a common grid

In glass, every wavelength has its own n. The solver has one 1/n² per cell, so one run can only be right for one wavelength. We therefore compute a run of its own for every wavelength that a Scene's Sources emit, with these Sources and the n of their light. Sources of the same wavelength share a run, so they interfere. **All runs have the same grid and the same time step**, which follow from the shortest wavelength. The equation is linear, so the sum of the runs is the whole wave. The solver itself doesn't change. Planned with the user on 2026-12-23 (M4), and built in WP4.4.

The runs are computed by as many solvers, which a `SolverGroup` steps, saves and reads together. It offers what a single solver offers to playback, Previews and Probes, so that code doesn't know how many there are.

**The waves are added on the GPU, before they are coloured.** The kernels that read a line or an image get the arrays of the other solvers as well. Only one image is copied to the host, and the auto scale knows the largest value of the sum. The colormap *Colours of light* gives each wave its colour first and adds up the light, also on the GPU (WP4.6).

**The Intensity is the sum of the Intensities**, each averaged over its own wave. Different wavelengths then don't beat in it, as for the eye or a camera, whose exposure is far longer than a beat. In a common run, 630 and 467 nm beat with a period of 6 fs, and an average over 2 Periods still swings by ±30% where the sum of two averages swings by ±4% (WP4.4a). The average takes the same time in every run, 2 Periods of the Design Wavelength. With 2 oscillations of its own, each colour would ripple equally, but blue light would answer faster than red, and a white Pulse would get a blue head and a red tail that look like dispersion (WP4.4b, SPEC §3.6).

## Considered Options

- **One run in glass with a memory** (the material follows the field with a delay, as Sellmeier's formula says; the *auxiliary differential equation* method). One run would hold any spectrum, and a Pulse would spread in glass as a real one does. But every term of the formula needs two more arrays per cell and an equation of its own in the innermost loop, which is the part that was made fast with much effort (ADR 0007). The resonance of N-BK7 at 77 nm has only about 3 time steps per period on our grids, so the published coefficients couldn't be used as they are. And the light of different wavelengths would be mixed up in one field: showing each colour, or an Intensity without beats, would need a Fourier transform in every cell while it runs.
- **A grid for each wavelength**, each as coarse as its light allows. For 630, 532 and 467 nm that would save about 30% of the time (calculated: cells and steps go with 1/λ³, which makes 2.1 instead of 3 times the run of the shortest wavelength). But the images would have to be resampled before they can be added, the steps wouldn't fall on the same moments, a Checkpoint would hold states of different times, and the same Lens would have differently rounded edges for each colour.
- **All wavelengths in one run with n at the Design Wavelength**, as until now. It is right without glass, and wrong for everything that makes colours interesting there.

## Consequences

- K wavelengths take K times the time and the memory of one, on the grid of the shortest. That is meant for a few single wavelengths, not for a continuous spectrum: a prism shows separate beams and no rainbow without gaps.
- A Pulse has n at one wavelength, so it doesn't spread in glass, and its envelope travels at the phase velocity.
- Wavelengths that agree within 10⁻⁹ (relative) count as the same. Otherwise a rounding error in the last digit would keep two Sources from interfering, and nobody could see why.
- The Field view still shows beats, because it shows the sum of the waves at one moment. That is what they look like.
- With one wavelength, everything has the same bits as before.
