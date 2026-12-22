"""The Medium as a code per cell and a table (WP3.2), against the same in plain NumPy."""

import numpy as np
import pytest
from solver_checks import CELL_SIZE, random_medium
from test_examples import EXAMPLES_FOLDER

from wave_dojo.model.project_json import load_project
from wave_dojo.raster import rasterize
from wave_dojo.solver import Medium
from wave_dojo.solver.cuda_kernels import MATERIAL_NUMBER_BITS, MAXIMUM_MATERIAL_VALUES
from wave_dojo.solver.material_codes import TooManyMaterialValuesError, encode_materials


def reference_codes(medium: Medium) -> tuple[np.ndarray, int]:
    """(codes, number of table entries), without Numba: ``encode_materials`` is the fast version."""
    coefficient, damping = medium.coefficient, medium.damping
    pairs = coefficient.view(np.uint32).astype(np.uint64) << np.uint64(32)
    pairs |= damping.view(np.uint32)
    values, codes = np.unique(pairs, return_inverse=True)
    codes = codes.reshape(medium.shape)
    reflective = coefficient == 0.0
    # np.roll(a, −1)[i] = a[i + 1], wrapped: east, west, north, south
    for bit, (axis, shift) in enumerate(((0, -1), (0, 1), (1, -1), (1, 1))):
        codes = codes | (np.roll(reflective, shift, axis) << (MATERIAL_NUMBER_BITS + bit))
    return codes, values.size


def check_codes(medium: Medium) -> None:
    encoded = encode_materials(medium)
    codes, count = reference_codes(medium)
    assert encoded.codes.dtype == np.uint16
    np.testing.assert_array_equal(encoded.codes, codes)
    assert encoded.table.dtype == np.float32 and encoded.table.shape == (count, 2)
    # the table gives back exactly the values that every solver uses
    per_cell = encoded.table[encoded.codes & (MAXIMUM_MATERIAL_VALUES - 1)]
    np.testing.assert_array_equal(per_cell[..., 0], medium.step_coefficient())
    np.testing.assert_array_equal(per_cell[..., 1], medium.material_half_damping())


def medium_with_values(count: int, shape=(100, 90)) -> Medium:
    """So many different 1/n², among them 0 for reflective cells, spread over the whole grid."""
    values = np.resize(np.linspace(0.0, 1.0, count), shape[0] * shape[1])  # [-] repeated
    return Medium(
        coefficient=np.random.default_rng(0).permutation(values).reshape(shape),
        damping=np.zeros(shape),
        cell_size=CELL_SIZE,
        intensity_time_constant=4e-15,
    )


@pytest.mark.parametrize("shape", [(48, 40), (120, 100), (7, 64)])
def test_codes_match_the_numpy_reference(shape):
    check_codes(random_medium(shape))


@pytest.mark.parametrize("shape", [(64, 7), (5, 3), (1, 6), (6, 1), (1, 1)])
def test_codes_of_a_tiny_grid_match_the_numpy_reference(shape):
    """Fewer columns than the parts that the work is divided into, and cells that are their own
    neighbours."""
    check_codes(medium_with_values(3, shape))


@pytest.mark.parametrize("name", ["prism", "concave_mirror"])
def test_codes_of_an_example_match_the_numpy_reference(name):
    scene = load_project(EXAMPLES_FOLDER / f"{name}.json").scene
    check_codes(Medium.from_rasterized(rasterize(scene), scene.design_wavelength))


def test_4096_different_values_fit():
    check_codes(medium_with_values(MAXIMUM_MATERIAL_VALUES))


@pytest.mark.parametrize("shape", [(100, 90), (8, 5000)], ids=["over all parts", "within one part"])
def test_one_more_is_a_clear_error(shape):
    with pytest.raises(
        TooManyMaterialValuesError, match="more than 4,096 different material values"
    ):
        encode_materials(medium_with_values(MAXIMUM_MATERIAL_VALUES + 1, shape))
