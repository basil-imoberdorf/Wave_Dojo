"""The example Projects that File → Examples lists (SPEC §6).

The files are in the folder ``examples/`` of the repository, written by
``examples/make_examples.py``. ``uv sync`` installs Wave Dojo from the repository itself, so they
are there in every clone. What each one shows is said in ``gui/help.md``, under its title.
"""

from dataclasses import dataclass
from pathlib import Path

EXAMPLES_FOLDER = Path(__file__).resolve().parents[3] / "examples"


@dataclass(frozen=True)
class Example:
    """One entry of the menu."""

    title: str
    file_name: str

    @property
    def path(self) -> Path:
        return EXAMPLES_FOLDER / self.file_name


EXAMPLES = (
    Example("Plano-convex Lens", "plano_convex_lens.json"),
    Example("Plano-convex Lens, finer grid", "plano_convex_lens_2048.json"),
    Example("Double slit", "double_slit.json"),
    Example("Prism", "prism.json"),
    Example("Concave mirror", "concave_mirror.json"),
    Example("Cooke triplet", "cooke_triplet.json"),
    Example("Telescope", "telescope.json"),
    Example("Newtonian telescope", "newtonian_telescope.json"),
    Example("White light: grating and prism (exaggerated)", "white_light.json"),
)
