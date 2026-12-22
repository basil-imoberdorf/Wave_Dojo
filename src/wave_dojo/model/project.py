"""The Project: one Scene with its Simulation settings and Display settings (SPEC §5).

A Project holds only the description of a setup, never simulation results.
"""

from dataclasses import dataclass, field
from enum import StrEnum

from wave_dojo.model.common import (
    ProjectError,
    boolean,
    check_fields,
    enum_member,
    instance_of,
    optional,
    positive,
    positive_integer_or_none,
    within,
)
from wave_dojo.model.scene import Scene

MINIMUM_PLAYBACK_SPEED = 0.25  # [Periods/s]
MAXIMUM_PLAYBACK_SPEED = 20.0  # [Periods/s]


@dataclass(frozen=True, kw_only=True)
class SimulationSettings:
    """How long to simulate and how much host RAM the Checkpoints may use (SPEC §4.1).

    A checkpoint_budget of None means the default, 25% of the system RAM, worked out on the
    machine that runs the Precompute. A number in a file would not suit every machine.
    """

    duration: float  # [s] simulated time
    checkpoint_budget: int | None = None  # [bytes]
    auto_precompute: bool = True

    def __post_init__(self) -> None:
        check_fields(
            self,
            {
                "duration": positive,
                "checkpoint_budget": positive_integer_or_none,
                "auto_precompute": boolean,
            },
        )


class FieldColormap(StrEnum):
    WILDFIRE = "wildfire"
    RED_BLACK_BLUE = "red_black_blue"
    RED_WHITE_BLUE = "red_white_blue"


class IntensityColormap(StrEnum):
    MAGMA = "magma"
    JET = "jet"
    VIRIDIS = "viridis"
    INFERNO = "inferno"
    PLASMA = "plasma"


class ScaleMode(StrEnum):
    FIXED = "fixed"
    AUTO = "auto"


@dataclass(frozen=True, kw_only=True)
class DisplaySettings:
    """How the Field view and Intensity view show the simulation (SPEC §6).

    While ``intensity_gain`` and ``intensity_scale_mode`` are None, the views are linked: both use
    ``gain`` and ``scale_mode``. Once both are set, ``gain`` and ``scale_mode`` belong to the Field
    view alone.
    """

    field_colormap: FieldColormap = FieldColormap.WILDFIRE
    intensity_colormap: IntensityColormap = IntensityColormap.MAGMA
    gain: float = 1.0  # [-]
    scale_mode: ScaleMode = ScaleMode.FIXED
    intensity_gain: float | None = None  # [-] None = linked
    intensity_scale_mode: ScaleMode | None = None  # None = linked
    playback_speed: float = 5.0  # [Periods/s] simulated Periods per second of wall-clock time
    field_view_visible: bool = True
    intensity_view_visible: bool = True

    def __post_init__(self) -> None:
        check_fields(
            self,
            {
                "field_colormap": enum_member(FieldColormap),
                "intensity_colormap": enum_member(IntensityColormap),
                "gain": positive,
                "scale_mode": enum_member(ScaleMode),
                "intensity_gain": optional(positive),
                "intensity_scale_mode": optional(enum_member(ScaleMode)),
                "playback_speed": within(MINIMUM_PLAYBACK_SPEED, MAXIMUM_PLAYBACK_SPEED),
                "field_view_visible": boolean,
                "intensity_view_visible": boolean,
            },
        )
        if (self.intensity_gain is None) != (self.intensity_scale_mode is None):
            set_name, missing_name = "intensity_gain", "intensity_scale_mode"
            if self.intensity_gain is None:
                set_name, missing_name = missing_name, set_name
            raise ProjectError(
                f"DisplaySettings.{set_name} is set but {missing_name} is not. Set both (each "
                "view has its own Gain and scale mode) or neither (the views are linked)."
            )


@dataclass(frozen=True, kw_only=True)
class Project:
    """The saved unit of work."""

    scene: Scene
    simulation: SimulationSettings
    display: DisplaySettings = field(default_factory=DisplaySettings)

    def __post_init__(self) -> None:
        check_fields(
            self,
            {
                "scene": instance_of(Scene, "a Scene"),
                "simulation": instance_of(SimulationSettings, "a SimulationSettings"),
                "display": instance_of(DisplaySettings, "a DisplaySettings"),
            },
        )
