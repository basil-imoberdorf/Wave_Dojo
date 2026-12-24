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
    within,
)
from wave_dojo.model.scene import Scene

MINIMUM_PLAYBACK_SPEED = 0.25  # [Periods/s]
MAXIMUM_PLAYBACK_SPEED = 20.0  # [Periods/s]


@dataclass(frozen=True, kw_only=True)
class SimulationSettings:
    """How long to simulate, and whether the Precompute starts by itself (SPEC §4.1)."""

    duration: float  # [s] simulated time
    auto_precompute: bool = True

    def __post_init__(self) -> None:
        check_fields(
            self,
            {
                "duration": positive,
                "auto_precompute": boolean,
            },
        )


class FieldColormap(StrEnum):
    RED_BLACK_BLUE = "red_black_blue"
    RED_WHITE_BLUE = "red_white_blue"
    ICEFIRE = "icefire"
    MANAGUA = "managua"
    VANIMO = "vanimo"
    COLOURS_OF_LIGHT = "colours_of_light"  # every wavelength in its own colour


class IntensityColormap(StrEnum):
    MAGMA = "magma"
    JET = "jet"
    VIRIDIS = "viridis"
    INFERNO = "inferno"
    PLASMA = "plasma"
    COLOURS_OF_LIGHT = "colours_of_light"  # every wavelength in its own colour


class ScaleMode(StrEnum):
    FIXED = "fixed"
    AUTO = "auto"


@dataclass(frozen=True, kw_only=True)
class DisplaySettings:
    """How the Field view and Intensity view show the simulation (SPEC §6).

    While ``intensity_gain`` and ``intensity_scale_mode`` are None, the views are linked: both use
    ``gain`` and ``scale_mode``. Once both are set, ``gain`` and ``scale_mode`` belong to the Field
    view alone.

    Each view has two colormaps: one for a single wavelength in use, and one, ``…_several``, for
    more than one.
    """

    field_colormap: FieldColormap = FieldColormap.RED_BLACK_BLUE
    intensity_colormap: IntensityColormap = IntensityColormap.MAGMA
    field_colormap_several: FieldColormap = FieldColormap.COLOURS_OF_LIGHT
    intensity_colormap_several: IntensityColormap = IntensityColormap.COLOURS_OF_LIGHT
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
                "field_colormap_several": enum_member(FieldColormap),
                "intensity_colormap_several": enum_member(IntensityColormap),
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
