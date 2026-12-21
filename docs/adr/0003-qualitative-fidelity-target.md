# Target qualitative, physically honest accuracy, not quantitative lens design

Wave Dojo exists to build intuition, so the picture must be physically right but the numbers need not be accurate enough for design work. We therefore use the second-order leapfrog scheme, a graded sponge layer instead of a PML, and sub-cell smoothing only for transparent Materials. A 4096² grid holds only about 100–400 wavelengths, so every setup is a scaled-down optical system where diffraction is much stronger than in the real instrument. The second-order scheme makes waves travel slightly too slowly, and more so along the grid axes than along the diagonals (about 1.6% at 10 cells per wavelength), which can look like real aberration over long paths. The application must warn when the cells per wavelength in the densest Material fall too low, and present any number read off the simulation as indicative only.

## Consequences

- Higher-order stencils and PML are deliberate omissions, not oversights. Each can be added behind the solver or boundary interface (ADR 0001) if the purpose ever changes.
