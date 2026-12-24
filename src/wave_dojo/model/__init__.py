"""The Wave Dojo model: Project, Scene, Optical Elements, Sources, Probes and settings (SPEC §5).

Pure Python, with no Qt or NumPy. All model objects are immutable (frozen dataclasses)
and validate themselves on construction, raising ProjectError for impossible states. Change one
with ``dataclasses.replace``. JSON save and load are in ``wave_dojo.model.project_json``.
"""

from wave_dojo.model.common import SPEED_OF_LIGHT, Pose, ProjectError
from wave_dojo.model.elements import (
    AxisEntry,
    BasicShape,
    Circle,
    CurvedMirror,
    DiffractionGrating,
    Ellipse,
    Lens,
    OpticalAxis,
    Polygon,
    Rectangle,
    are_touching,
    surface_sag,
)
from wave_dojo.model.material_library import (
    MATERIAL_LIBRARY,
    MATERIAL_LIBRARY_NAMES,
    SellmeierEntry,
)
from wave_dojo.model.materials import (
    AbsorbingMaterial,
    CustomIndexMaterial,
    LibraryMaterial,
    Material,
    MaterialKind,
    ReflectiveMaterial,
)
from wave_dojo.model.project import (
    DisplaySettings,
    FieldColormap,
    IntensityColormap,
    Project,
    ScaleMode,
    SimulationSettings,
)
from wave_dojo.model.scene import EdgeKind, Edges, Probe, Scene
from wave_dojo.model.sources import (
    DEFAULT_SPECTRUM,
    SPECTRUM,
    ContinuousWave,
    GaussianBeam,
    LineSource,
    PointSource,
    Pulse,
    Source,
    SpectrumEntry,
    WavePacket,
    are_same_wavelength,
    period,
)

__all__ = [
    "DEFAULT_SPECTRUM",
    "MATERIAL_LIBRARY",
    "MATERIAL_LIBRARY_NAMES",
    "SPECTRUM",
    "SPEED_OF_LIGHT",
    "AbsorbingMaterial",
    "AxisEntry",
    "BasicShape",
    "Circle",
    "ContinuousWave",
    "CurvedMirror",
    "CustomIndexMaterial",
    "DiffractionGrating",
    "DisplaySettings",
    "EdgeKind",
    "Edges",
    "Ellipse",
    "FieldColormap",
    "GaussianBeam",
    "IntensityColormap",
    "Lens",
    "LibraryMaterial",
    "LineSource",
    "Material",
    "MaterialKind",
    "OpticalAxis",
    "PointSource",
    "Polygon",
    "Pose",
    "Probe",
    "Project",
    "ProjectError",
    "Pulse",
    "Rectangle",
    "ReflectiveMaterial",
    "ScaleMode",
    "Scene",
    "SellmeierEntry",
    "SimulationSettings",
    "Source",
    "SpectrumEntry",
    "WavePacket",
    "are_same_wavelength",
    "are_touching",
    "period",
    "surface_sag",
]
