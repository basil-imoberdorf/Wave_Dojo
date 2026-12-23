"""The refractive indices that the solver gets for a Scene (SPEC §3.2, *n on the grid*; WP4.3).

The model knows the true n of every Material, the solver's scheme knows by how much the grid
changes the waves, and the rasterizer only writes the n that it is handed into the cells. This
connects them. Both the true n and the correction depend on the wavelength, so each of the
``wavelength_runs`` has its own.

Everything else in the program works with the true n: focal points, the Expected focus, the cells
per wavelength and what the panels show. Sources inside glass follow by themselves, because the
solver takes n at their place from the cells.
"""

from wave_dojo.model import MaterialKind, Scene
from wave_dojo.solver import index_on_grid


def indices_on_grid(scene: Scene, wavelength: float | None = None) -> tuple[float, ...]:
    """n′ [-], corrected for the grid (``scheme.index_on_grid``), of every element of
    ``scene.placed_optical_elements()``, for ``rasterize``. 1 for those that aren't transparent.

    Args:
        scene: the Scene.
        wavelength: of the light, in vacuum [m]. None: the Design Wavelength. A glass without data
            there has n at the nearest end of its range (``has_data_at`` tells).
    """
    if wavelength is None:
        wavelength = scene.design_wavelength  # [m]
    true_indices = [
        element.material.refractive_index_at(scene.design_wavelength, wavelength)
        if element.material.kind is MaterialKind.TRANSPARENT
        else 1.0
        for element in scene.placed_optical_elements()
    ]  # [-]
    corrected = {
        index: index_on_grid(index, wavelength, scene.cell_size) for index in set(true_indices)
    }  # [-] by the true n: many elements may be of the same glass
    return tuple(corrected[index] for index in true_indices)
