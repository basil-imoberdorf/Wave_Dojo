"""App services: Precompute, Checkpoints, seeking and the estimates shown before a Precompute
(SPEC §4, §4.1, §4.2), the playback clock and Frames (SPEC §4.1, §6), and editing: the open
document, the edit operations and the defaults of new items (SPEC §5, §6).

Importing this package touches no GPU. Only the Simulation's solver and the worker thread do, when
they start.

- ``estimate_precompute(project, calibration)``: GPU memory, Checkpoint memory, Precompute time,
  longest seek, cells per wavelength and warnings (``estimates``).
- ``Simulation``: Precompute and seek, synchronous, on one thread (``simulation``).
  ``simulation_inputs(project)`` is what a Precompute depends on.
- ``wavelength_runs``: which Sources and which n belong to each wavelength in use. A Precompute
  makes a run of each (``wavelength_runs``). ``indices_on_grid``: every n corrected for the grid,
  as the solver gets it (``glass_on_grid``).
- ``SimulationWorker``: a dedicated thread that owns the Simulation. Other threads talk
  to it through futures (``worker``).
- ``MachineCalibration``: this machine's measured speeds, cached once per machine
  (``calibration``).
- ``PrecomputeController``: when to start, cancel, wait for or refuse a Precompute, and which run
  is the present Scene's (``precompute_controller``). ``gpu_memory_limit`` for its first limit
  (``gpu_memory``).
- ``PlaybackClock``, ``FramePipeline``, ``FrameRequest`` and ``render_frame``: which step to show,
  and the Frames the worker computes for the views (``playback``).
- ``probe_lines``, ``curve_numbers`` and ``curve_points``: what a Frame samples along the Probes,
  and what the Scope makes of it (``probes``).
- ``GridCells`` and ``shaded_image``: the grid cells that the solver has loaded, and how they are
  drawn (``grid_cells``).
- ``colormap_table``: the RGBA lookup tables of the colormaps (``colormaps``).
- ``automatic_colour`` and ``light_colour``: in which colour light of a wavelength is shown, and
  ``colours_of_waves``: those of all waves of a Precompute, for drawing them. ``line_colour`` makes
  one bright enough for a thin line (``light_colours``).
- ``value_range_of``, ``with_gain`` and others: the Gain, scale mode and colormap of each view, and
  the value range that follows from them (``display_scale``).
- ``Document``: the open Project with its undo history, selection and saved state (``document``).
- ``ProjectFiles``: the file the open Project belongs to, the recent files and the recovery copy
  (``project_files``, ``user_settings``, ``recovery``).
- ``EXAMPLES``: the example Projects of the File menu (``examples``).
- ``NodePath``, ``Edit`` and the edit operations: functions from a Project to a changed one
  (``edits``). Among them ``switch_node`` (off and on) and ``reverse_node``, and
  ``attach_node``, ``detach_node`` and ``remove_axis`` for Optical Axes.
- ``new_project`` and ``builder_node``: an empty Project, and what a Builder item adds
  (``defaults``).
- ``PropertyEditor``: what the Properties panel shows of the selected node, and what typing in it
  does, with the Draft (``property_editor``). The table of all fields with their units is in
  ``properties``, reading and writing numbers in ``number_text``.
- ``derived_values``: the values and warnings below the fields (``derived_values``).
- ``scene_outlines``, ``node_outlines`` and ``node_at_point``: what is drawn over the waves for each
  node, and which node is at a point (``overlays``).
- ``scene_contacts`` and ``axis_contacts``: where neighbours on an Optical Axis touch, and
  ``lens_groups``: which Lenses are cemented to one (``contacts``).
- ``lens_system``: all Lenses in a run on an Optical Axis taken together (``ray_matrices``).
- ``focal_points``, ``focal_marks`` and ``scene_focal_marks``: the Focal points and the Expected
  focus of a Lens or Curved Mirror, and where they are drawn (``focal_points``). The Expected focus
  is calculated in ``expected_focus``.
- ``light_foci``, ``wavelength_marks`` and ``selected_wavelength_marks``: the Focal points of every
  wavelength in use, their Chromatic shift, and where they are drawn (``chromatic_shift``).
- ``flat_sides`` and ``light_path``: the flat mirrors that turn the light on its way to a focal
  point (``flat_mirrors``).
- ``grip_at``, ``handles`` and ``NodeDrag``: moving, rotating and
  reshaping a node with the mouse (the sizes in ``shape_handles.py``),
  ``NewNodeDrag`` and ``middle_of_view``: adding one from the Builder, and
  ``resting_point``: where a dragged position is rounded to (``node_dragging``). What other nodes
  attract, and in which order, is in ``snapping``.
- ``edges_at`` and ``EdgeDrag``: resizing the Scene by dragging its Edges (``edge_dragging``). The
  rule is ``resize_scene`` in ``edits``.
- ``tree_entries`` and ``tree_names``: what the Project tree lists (``project_tree``).
- Absorption length, tidy step and cells per vacuum wavelength (``conversions``).
"""

from wave_dojo.app.calibration import (
    MachineCalibration,
    default_calibration_path,
    load_calibration,
    measure_machine,
    save_calibration,
)
from wave_dojo.app.checkpoints import (
    CHECKPOINT_BYTES_PER_CELL,
    CheckpointPlan,
    CheckpointStore,
    checkpoint_memory,
    plan_checkpoints,
)
from wave_dojo.app.chromatic_shift import (
    LightFoci,
    light_foci,
    selected_wavelength_marks,
    wavelength_marks,
)
from wave_dojo.app.colormaps import (
    COLORMAP_DESCRIPTIONS,
    COLORMAP_NAMES,
    TABLE_SIZE,
    Colormap,
    colormap_table,
    is_coloured_light,
)
from wave_dojo.app.contacts import (
    Contact,
    ContactKind,
    LensGroup,
    axis_contacts,
    cemented_group,
    lens_groups,
    placed_signs,
    scene_contacts,
)
from wave_dojo.app.conversions import (
    absorption_length_from_damping,
    cells_per_vacuum_wavelength,
    damping_from_absorption_length,
    resolution_notice,
    round_to_step,
    tidy_step,
    with_design_wavelength,
    with_wavelength,
)
from wave_dojo.app.defaults import (
    BUILDER_GROUPS,
    BuilderItem,
    builder_node,
    default_absorber,
    default_glass,
    new_project,
)
from wave_dojo.app.derived_values import DerivedValues, derived_values, overlap_texts
from wave_dojo.app.diffraction_orders import OrderRay, order_rays, selected_order_rays
from wave_dojo.app.display_scale import (
    colormap_of,
    fixed_value_range,
    gain_of,
    held_range,
    maximum_source_amplitude,
    scale_mode_of,
    scale_unit,
    value_range_of,
    views_are_linked,
    with_colormap,
    with_gain,
    with_linked_views,
    with_scale_mode,
)
from wave_dojo.app.document import (
    Change,
    Document,
)
from wave_dojo.app.edge_dragging import EdgeDrag, NewSize, edges_at
from wave_dojo.app.edits import (
    DISPLAY_PATH,
    SCENE_PATH,
    SIMULATION_PATH,
    Edit,
    MovedEdges,
    NodeGroup,
    NodePath,
    add_node,
    attach_node,
    axis_entry_at,
    can_be_reversed,
    delete_node,
    detach_node,
    display_name,
    duplicate_node,
    move_node,
    move_node_down,
    move_node_up,
    node_at,
    place_node,
    remove_axis,
    rename_node,
    replace_node,
    resize_scene,
    reverse_node,
    reversed_element,
    shift_node,
    shifted_pose,
    switch_node,
    type_name,
)
from wave_dojo.app.estimates import (
    MINIMUM_CELLS_PER_WAVELENGTH,
    SEEK_TIME_LIMIT,
    PrecomputeEstimate,
    cells_per_wavelength,
    estimate_precompute,
    gpu_memory_estimate,
    maximum_refractive_index,
    minimum_checkpoint_interval,
    solver_gpu_memory,
    total_steps,
)
from wave_dojo.app.examples import EXAMPLES, Example
from wave_dojo.app.flat_mirrors import FlatSide, LightPath, flat_sides, light_path, scene_flat_sides
from wave_dojo.app.focal_points import (
    FocalMark,
    FocalPoint,
    MarkKind,
    focal_marks,
    focal_points,
    scene_focal_marks,
    selected_focal_marks,
    system_focal_points,
)
from wave_dojo.app.glass_on_grid import indices_on_grid
from wave_dojo.app.gpu_memory import NotEnoughGpuMemoryError, free_gpu_memory, gpu_memory_limit
from wave_dojo.app.grid_cells import (
    MINIMUM_CELL_WIDTH,
    GridCells,
    cell_width_on_screen,
    cells_are_large_enough,
    shaded_image,
)
from wave_dojo.app.light_colours import (
    automatic_colour,
    colours_of_waves,
    light_colour,
    line_colour,
    linear_light,
    mixed_colour,
)
from wave_dojo.app.node_dragging import (
    ROTATION_HANDLE_RADIUS,
    Grip,
    NewNodeDrag,
    NodeDrag,
    Placement,
    grip_at,
    handles,
    middle_of_view,
    resting_point,
    rotation_handle,
)
from wave_dojo.app.overlays import (
    Line,
    Outline,
    OverlayStyle,
    axis_line,
    edge_outlines,
    node_at_point,
    node_outlines,
    pieces_within,
    scene_outlines,
)
from wave_dojo.app.playback import (
    START_AND_PLAY,
    TARGET_FRAME_RATE,
    Frame,
    FramePipeline,
    FrameRequest,
    Moment,
    PlaybackClock,
    ViewRequest,
    render_frame,
    steps_per_period,
)
from wave_dojo.app.precompute_controller import (
    AUTOMATIC_TIME_LIMIT,
    EDIT_DELAY,
    PrecomputeController,
    PrecomputeForecast,
    PrecomputePhase,
    PrecomputeRun,
    WaveOrigin,
)
from wave_dojo.app.previews import PREVIEW_DELAY, PREVIEW_INTERVAL, Previews, PreviewViews
from wave_dojo.app.probes import (
    CurveNumbers,
    CurveScale,
    ProbeLine,
    ProbeSamples,
    curve_numbers,
    curve_points,
    enabled_probes,
    followed,
    probe_line,
    probe_lines,
    value_at,
)
from wave_dojo.app.project_files import ProjectFiles
from wave_dojo.app.project_tree import (
    TreeEntry,
    placed_element_paths,
    tree_entries,
    tree_names,
)
from wave_dojo.app.property_editor import PropertyEditor
from wave_dojo.app.ray_matrices import LensSystem, lens_system
from wave_dojo.app.recovery import Leftover, RecoveryCopy
from wave_dojo.app.shape_handles import ShapeHandle
from wave_dojo.app.simulation import (
    PrecomputeResult,
    Simulation,
    SimulationInputs,
    simulation_inputs,
)
from wave_dojo.app.user_settings import UserSettings, default_user_folder
from wave_dojo.app.wavelength_runs import (
    WavelengthRun,
    has_several_wavelengths,
    wavelength_runs,
)
from wave_dojo.app.worker import PrecomputeJob, SimulationWorker

__all__ = [
    "LightFoci",
    "light_foci",
    "line_colour",
    "mixed_colour",
    "selected_wavelength_marks",
    "wavelength_marks",
    "AUTOMATIC_TIME_LIMIT",
    "BUILDER_GROUPS",
    "CHECKPOINT_BYTES_PER_CELL",
    "COLORMAP_DESCRIPTIONS",
    "COLORMAP_NAMES",
    "DISPLAY_PATH",
    "EDIT_DELAY",
    "EXAMPLES",
    "MINIMUM_CELLS_PER_WAVELENGTH",
    "MINIMUM_CELL_WIDTH",
    "PREVIEW_DELAY",
    "PREVIEW_INTERVAL",
    "ROTATION_HANDLE_RADIUS",
    "SCENE_PATH",
    "SEEK_TIME_LIMIT",
    "SIMULATION_PATH",
    "START_AND_PLAY",
    "TABLE_SIZE",
    "TARGET_FRAME_RATE",
    "BuilderItem",
    "Change",
    "CheckpointPlan",
    "CheckpointStore",
    "Colormap",
    "Contact",
    "ContactKind",
    "DerivedValues",
    "Document",
    "Edit",
    "Example",
    "FlatSide",
    "FocalMark",
    "FocalPoint",
    "Frame",
    "FramePipeline",
    "FrameRequest",
    "GridCells",
    "Grip",
    "Leftover",
    "LensGroup",
    "LensSystem",
    "LightPath",
    "Line",
    "MachineCalibration",
    "MarkKind",
    "Moment",
    "NewNodeDrag",
    "NodeDrag",
    "NodeGroup",
    "NodePath",
    "NotEnoughGpuMemoryError",
    "OrderRay",
    "Outline",
    "OverlayStyle",
    "Placement",
    "PlaybackClock",
    "PrecomputeController",
    "PrecomputeEstimate",
    "PrecomputeJob",
    "PrecomputePhase",
    "PrecomputeResult",
    "PrecomputeRun",
    "PreviewViews",
    "Previews",
    "ProjectFiles",
    "PropertyEditor",
    "RecoveryCopy",
    "ShapeHandle",
    "Simulation",
    "SimulationInputs",
    "SimulationWorker",
    "TreeEntry",
    "UserSettings",
    "ViewRequest",
    "WaveOrigin",
    "WavelengthRun",
    "absorption_length_from_damping",
    "add_node",
    "attach_node",
    "automatic_colour",
    "axis_contacts",
    "axis_entry_at",
    "axis_line",
    "builder_node",
    "can_be_reversed",
    "cell_width_on_screen",
    "cells_are_large_enough",
    "cells_per_vacuum_wavelength",
    "cells_per_wavelength",
    "cemented_group",
    "checkpoint_memory",
    "colormap_of",
    "colormap_table",
    "damping_from_absorption_length",
    "default_absorber",
    "default_calibration_path",
    "default_glass",
    "default_user_folder",
    "delete_node",
    "derived_values",
    "detach_node",
    "display_name",
    "duplicate_node",
    "edge_outlines",
    "estimate_precompute",
    "fixed_value_range",
    "flat_sides",
    "focal_marks",
    "focal_points",
    "free_gpu_memory",
    "gain_of",
    "gpu_memory_estimate",
    "gpu_memory_limit",
    "grip_at",
    "handles",
    "held_range",
    "indices_on_grid",
    "lens_groups",
    "light_colour",
    "light_path",
    "lens_system",
    "linear_light",
    "load_calibration",
    "maximum_refractive_index",
    "maximum_source_amplitude",
    "measure_machine",
    "middle_of_view",
    "minimum_checkpoint_interval",
    "move_node",
    "move_node_down",
    "move_node_up",
    "new_project",
    "node_at",
    "node_at_point",
    "node_outlines",
    "order_rays",
    "overlap_texts",
    "pieces_within",
    "place_node",
    "placed_signs",
    "placed_element_paths",
    "plan_checkpoints",
    "remove_axis",
    "rename_node",
    "render_frame",
    "replace_node",
    "resting_point",
    "reverse_node",
    "reversed_element",
    "rotation_handle",
    "resolution_notice",
    "round_to_step",
    "save_calibration",
    "scale_mode_of",
    "scale_unit",
    "scene_contacts",
    "scene_flat_sides",
    "scene_focal_marks",
    "scene_outlines",
    "selected_focal_marks",
    "selected_order_rays",
    "shaded_image",
    "shift_node",
    "simulation_inputs",
    "solver_gpu_memory",
    "steps_per_period",
    "switch_node",
    "system_focal_points",
    "tidy_step",
    "total_steps",
    "tree_entries",
    "tree_names",
    "type_name",
    "value_range_of",
    "views_are_linked",
    "wavelength_runs",
    "has_several_wavelengths",
    "is_coloured_light",
    "colours_of_waves",
    "with_colormap",
    "with_design_wavelength",
    "with_wavelength",
    "with_gain",
    "with_linked_views",
    "with_scale_mode",
    "CurveNumbers",
    "CurveScale",
    "ProbeLine",
    "ProbeSamples",
    "curve_numbers",
    "curve_points",
    "enabled_probes",
    "followed",
    "probe_line",
    "probe_lines",
    "value_at",
    "EdgeDrag",
    "MovedEdges",
    "NewSize",
    "PrecomputeForecast",
    "edges_at",
    "resize_scene",
    "shifted_pose",
]
