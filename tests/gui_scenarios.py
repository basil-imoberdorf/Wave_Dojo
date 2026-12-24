"""The editor window driven by a script, in a fresh process (run by test_gui_viewer.py).

The window with its worker runs in a process of its own, as the application does, so nothing that
the test session has loaded already hides how long its start takes. The result is printed as JSON
on the last line of stdout. The settings and recovery copies go to a temporary folder.

Usage:
    python tests/gui_scenarios.py [--project PATH] [--play-seconds SECONDS] [--screenshot PNG]
                                  [--size WIDTH HEIGHT] [--fullscreen] [--scale-mode MODE]
                                  [--drag INTERVAL [--reshape SIZE]] [--probes COUNT]
                                  [--raw-values] [--offscreen]
    python tests/gui_scenarios.py --application [--offscreen]
    python tests/gui_scenarios.py --edits [--offscreen]
    python tests/gui_scenarios.py --follow [--project PATH] [--pause SECONDS] [--repeats COUNT]
                                  [--playheads FRACTION ...] [--resize] [--offscreen]
    python tests/gui_scenarios.py --quick-edits [--project PATH] [--offscreen]
    python tests/gui_scenarios.py --previews [--project PATH] [--offscreen]
    python tests/gui_scenarios.py --new-machine [--offscreen]
    python tests/gui_scenarios.py --scope [--pictures FOLDER]
    python tests/gui_scenarios.py --axis [--tilt DEGREES] [--pictures FOLDER]
    python tests/gui_scenarios.py --snapping [--tilt DEGREES] [--pictures FOLDER]
    python tests/gui_scenarios.py --docking [--pictures FOLDER] [--play-seconds SECONDS]
    python tests/gui_scenarios.py --edges [--pictures FOLDER]
    python tests/gui_scenarios.py --display [--pictures FOLDER]
    python tests/gui_scenarios.py --readme --pictures docs/images

Arguments:
    --project       Project file to open (str), default examples/plano_convex_lens.json
    --play-seconds  wall-clock time [s] of playback to measure (float), default 3
    --screenshot    save a picture of the window after playback (str, PNG path)
    --size          window size [px] (two int), default 1800 1000
    --fullscreen    measure in fullscreen instead of a window of that size
    --scale-mode    fixed or auto (str), for both views, default: what the Project file says
    --drag          drag the first Optical Element while playback is measured, with a mouse move
                    every so many milliseconds [ms] (int): 8 is a usual mouse, 1 a gaming mouse
    --reshape       with --drag: drag the handle for this size instead (str), such as radius_1 or
                    clear_aperture, up to its limits and back. "corner" is the bottom left corner
                    of the Scene
    --probes        add so many Probes (int), with the Scope open: upright ones, one along the beam
                    and one across the whole Scene. --drag then drags the first Probe
    --raw-values    measure with the raw values switched on
    --offscreen     use Qt's offscreen platform: no window appears
    --application   run the application itself instead of measuring (see below)
    --edits         edit during and after Precomputes instead (see below)
    --follow        measure how soon the waves follow an edit instead (see below)
    --pause         with --follow: how long nothing happens before each edit [s] (float), default
                    0.3. After 2 s the GPU's clocks are low, and it takes longer (SPEC §4.2)
    --repeats       with --follow: edits per playhead (int), default 10
    --playheads     with --follow: where the moment on screen lies, as fractions of the run (float),
                    default 0.05 0.9
    --resize        with --follow: every edit changes the grid instead of moving the Lens
    --quick-edits   many edits in quick succession instead (see below)
    --previews      compare Previews with the Frames that follow instead (see below)
    --new-machine   start without a machine calibration instead (see below)
    --scope         try the Scope's window instead (see below)
    --axis          build and change an Optical Axis with the mouse instead (see below)
    --snapping      build a beam expander by dragging alone instead (see below)
    --docking       dock Lenses and look at whose focal marks show instead (see below)
    --edges         resize the Scene with the mouse instead (see below)
    --display       try colormaps, raw values and grid cells instead (see below)
    --readme        make the pictures of the README instead (see below)
    --tilt          with --axis or --snapping: the angle of the axis [°] (float), default 0
    --pictures      with --scope, --axis, --snapping, --docking, --edges or --display: save pictures
                    of the windows there (str, path of a folder). --readme needs it

Measures the acceptance criteria of WP1.10, which WP2.2 keeps:
    - the longest stall of the GUI event loop during the Precompute (a 5 ms timer's late ticks),
    - Frames shown per second during playback at the Project's speed,
    - whether the colour bars always show the value range of the Frame on screen (WP2.3),
    - for random scrubs of the time slider: the time until the Frame of the new step is shown,
      and whether it is identical, bit for bit, to that step rendered directly by the worker.

``--application`` calls the command line's ``main`` without a file. In the running application it
opens every example (the next one always during a Precompute), lets it play, clicks on the time
slider at 25%, 50% and 75% while playing and paused, and quits.

``--edits`` goes through the acceptance criteria of WP2.4 with the real worker, on a new Project
(99 × 33 µm, 10 cells per wavelength) with a Lens and a Line Source. At every paint of a view it
compares the Project that the image really came from, as the worker noted it while rendering, with
the document's. An image of another Scene may be in colour for a short time only (SPEC §4.1). The
machine calibration is a copy, so the user's own is only read.

``--follow`` measures the acceptance criteria of WP3.5: the time from an edit until both views have
painted the new waves at the moment on screen, until the first waves on their way, and until the
Precompute has ended, with the longest stall of the event loop, and whether anything was grey.
Playback is paused at each playhead, so that the moment is the same for every edit. All times count
from just before the edit is applied, and are in s.

``--quick-edits`` makes ten edits 100 ms apart, and then 61 edits so far apart that each just starts
a Precompute before the next one cancels it. It reports how long the worker's queue gets, how much
GPU memory is taken before and after (from NVML), and how soon the last edit's waves show.

``--previews`` measures nothing. It edits, and compares the Preview of the moment on screen with the
Frame of the finished Precompute, bit for bit, on the same grid, on another one, and after a zoom
during the Precompute. It uses made-up speeds, so that it never measures the machine.

``--scope`` needs a real screen, as what it tries is up to the window system: whether the Scope ever
takes the keyboard, and whether it stays in front. It opens windows on the screen but never moves
the real mouse.

``--axis`` goes through WP3.11 in the window with real waves: an axis and a Lens from the Builder,
then attaching, moving with and without Shift, a limit, a thickness, detaching, and Undo of
everything. With ``--pictures`` it saves the window before each release. It never moves the real
mouse either, but the Builder needs a window that nothing covers.

``--edges`` drags the Edges of the Scene for WP3.17: shorter, longer, with the picture zoomed in and
waves from before in it, with *Scale positions*, to the limit, and above the GPU memory.

``--display`` goes through WP3.16 with real waves: raw values, whose colours it compares with the
solver's state, together with the grid cells, inside and at the Edge of the Scene, every colormap of
the Field view under the overlays, the narrowest window, and a Probe that snaps into the focus.

``--readme`` takes the five pictures of the README as a user would see them. Run it again when the
window looks different.

``--snapping`` does the same for WP3.13: a beam expander of two Lenses from the Builder, whose radii
and distance are only dragged, a Point Source at the dot of a Lens, a node with the x of another
one, and the eyepiece of the telescope.

``--docking`` goes through WP3.18 on the telescope that the user built, with real waves: the signs
and the focal marks on three colormaps, whole and zoomed in, and drags that dock, don't match,
collide, and align focal points. At the end it plays while the eyepiece is dragged with Shift, and
reports the Frames per second. That needs an idle GPU. ``--play-seconds 0`` leaves it out.

``--new-machine`` opens the same Project with a calibration path that doesn't exist yet.
"""

import argparse
import json
import os
import sys
import tempfile
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parents[1]
STALL_PROBE_INTERVAL_MS = 5  # [ms]
SCRUB_COUNT = 8  # [-]
SCRUB_TIMEOUT = 5.0  # [s]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", type=Path, default=ROOT / "examples/plano_convex_lens.json")
    parser.add_argument("--play-seconds", type=float, default=3.0)
    parser.add_argument("--screenshot", type=Path, default=None)
    parser.add_argument("--size", type=int, nargs=2, default=(1800, 1000))
    parser.add_argument("--fullscreen", action="store_true")
    parser.add_argument("--scale-mode", choices=("fixed", "auto"), default=None)
    parser.add_argument("--drag", type=int, default=None)
    parser.add_argument("--reshape", default=None)
    parser.add_argument("--probes", type=int, default=0)
    parser.add_argument("--raw-values", action="store_true")
    parser.add_argument("--offscreen", action="store_true")
    parser.add_argument("--application", action="store_true")
    parser.add_argument("--edits", action="store_true")
    parser.add_argument("--new-machine", action="store_true")
    parser.add_argument("--follow", action="store_true")
    parser.add_argument("--pause", type=float, default=0.3)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--playheads", type=float, nargs="+", default=[0.05, 0.9])
    parser.add_argument("--resize", action="store_true")
    parser.add_argument("--quick-edits", action="store_true")
    parser.add_argument("--previews", action="store_true")
    parser.add_argument("--scope", action="store_true")
    parser.add_argument("--axis", action="store_true")
    parser.add_argument("--snapping", action="store_true")
    parser.add_argument("--docking", action="store_true")
    parser.add_argument("--edges", action="store_true")
    parser.add_argument("--display", action="store_true")
    parser.add_argument("--readme", action="store_true")
    parser.add_argument("--tilt", type=float, default=0.0)
    parser.add_argument("--pictures", type=Path, default=None)
    arguments = parser.parse_args()
    if arguments.offscreen:
        os.environ["QT_QPA_PLATFORM"] = "offscreen"
    with tempfile.TemporaryDirectory() as folder:
        if arguments.application:
            report = run_application(Path(folder))
        elif arguments.edits:
            report = run_edits(Path(folder))
        elif arguments.follow:
            report = follow_edits(Path(folder), arguments)
        elif arguments.quick_edits:
            report = edit_quickly(Path(folder), arguments.project)
        elif arguments.previews:
            report = compare_previews(Path(folder), arguments.project)
        elif arguments.scope:
            report = try_scope(Path(folder), arguments.pictures)
        elif arguments.axis:
            report = try_axis(Path(folder), arguments.tilt, arguments.pictures)
        elif arguments.snapping:
            report = try_snapping(Path(folder), arguments.tilt, arguments.pictures)
        elif arguments.docking:
            report = try_docking(Path(folder), arguments.pictures, arguments.play_seconds)
        elif arguments.edges:
            report = try_edges(Path(folder), arguments.pictures)
        elif arguments.display:
            report = try_display(Path(folder), arguments.pictures)
        elif arguments.readme:
            report = take_readme_pictures(Path(folder), arguments.pictures)
        elif arguments.new_machine:
            report = start_on_a_new_machine(Path(folder))
        else:
            report = measure(arguments, Path(folder))
    print(json.dumps(report))


def with_probes(project, count: int):
    """The Project with so many Probes: every third one along the beam, every fourth one across the
    whole Scene and beyond, and the others upright."""
    from wave_dojo.app import add_node
    from wave_dojo.model import Pose, Probe

    width, height = project.scene.width, project.scene.height  # [m]
    for index in range(count):
        x = (0.35 + 0.15 * index) % 1.0 * width  # [m]
        pose, length = Pose(x, height / 2), 0.6 * height  # [m]
        if index % 4 == 2:
            pose, length = Pose(width / 2, height / 2, -np.pi / 2), 0.98 * width
        elif index % 4 == 3:
            pose, length = Pose(width / 2, height / 2, 0.8), 2.0 * width
        probe = Probe(name=f"Probe {index + 1}", pose=pose, length=length)
        project = add_node(project, probe).project
    return project


def start_drag(window, interval: int, size: str | None, path=None):
    """Drag a node, by default the first Optical Element, in a circle about its place, across the
    Scene's centre line, or its handle for a size, such as "radius_1", with a mouse move every
    interval [ms]. Returns a function that cancels the drag and says how many moves there were."""
    from gui_mouse import LENS_PATH, move, position, press, release, settle
    from PySide6.QtCore import QPointF, Qt, QTimer

    from wave_dojo.app import handles, node_at

    view = window.views.visible_views[0]  # some examples show the Intensity only
    path = path or LENS_PATH
    window.document.select(path)
    settle()
    pose = node_at(window.document.project, path).pose
    start, radius = position(view, pose.x, pose.y), 120  # [px]
    if size == "corner":
        start, radius = position(view, 0.0, 0.0), 60  # [px]
    elif size is not None:
        viewport = view.plot_widget._viewport()[0]
        _, shapes = handles(
            window.document.project, path, viewport.rectangle(0.0), viewport.pixel_size
        )
        handle = next(handle for handle in shapes if handle.quantity == size)
        start, radius = position(view, handle.x, handle.y), 60  # [px]
    press(view, start)
    count = 0  # [-]
    timer = QTimer(window)
    timer.setTimerType(Qt.TimerType.PreciseTimer)
    timer.setInterval(interval)

    def step() -> None:
        nonlocal count
        count += 1
        angle = 2 * np.pi * time.perf_counter()  # [rad] once around per second
        move(view, start + QPointF(radius * np.cos(angle), radius * np.sin(angle)))

    timer.timeout.connect(step)
    timer.start()

    def stop() -> int:
        timer.stop()
        assert window.views.dragging.active
        window.views.dragging.cancel()
        release(view, start)
        return count

    return stop


def measure(arguments: argparse.Namespace, user_folder: Path) -> dict:
    """Open one Project and measure it. Returns the report."""
    import pyqtgraph as pg
    from PySide6.QtCore import QEventLoop, Qt, QTimer
    from PySide6.QtWidgets import QApplication

    from wave_dojo.app import (
        SCENE_PATH,
        NodeGroup,
        NodePath,
        SimulationWorker,
        render_frame,
        steps_per_period,
    )
    from wave_dojo.gui.editor_window import EditorWindow
    from wave_dojo.gui.theme import apply_dark_theme
    from wave_dojo.gui.view_header import format_number
    from wave_dojo.model import ScaleMode
    from wave_dojo.model.project_json import load_project

    application = QApplication(sys.argv[:1])
    apply_dark_theme(application)
    pg.setConfigOptions(antialias=False)

    def wait_until(predicate, timeout: float) -> bool:
        deadline = time.perf_counter() + timeout
        while not predicate():
            if time.perf_counter() > deadline:
                return False
            application.processEvents(QEventLoop.ProcessEventsFlag.WaitForMoreEvents, 50)
        return True

    # the event-loop probe: the gap between two ticks of a 5 ms timer is the stall
    ticks: list[float] = []
    probe = QTimer()
    probe.setTimerType(Qt.TimerType.PreciseTimer)
    probe.setInterval(STALL_PROBE_INTERVAL_MS)
    probe.timeout.connect(lambda: ticks.append(time.perf_counter()))

    def longest_gap(since: float, until: float) -> float:
        inside = [tick for tick in ticks if since <= tick <= until]
        return float(np.max(np.diff(inside))) if len(inside) > 1 else float("nan")

    report: dict = {"status": "failed"}
    worker = SimulationWorker()
    try:
        worker.ready.result(timeout=60)  # as the application does before the window shows
        project = load_project(arguments.project)
        if arguments.scale_mode is not None:
            display = replace(project.display, scale_mode=ScaleMode(arguments.scale_mode))
            project = replace(project, display=display)
        project = with_probes(project, arguments.probes)
        window = EditorWindow(worker, user_folder, project, arguments.project)
        player = window.player
        window.resize(*arguments.size)
        window.document.select(SCENE_PATH)  # fills the Properties panel (WP2.5)
        window.raw_values_action.setChecked(arguments.raw_values)
        window.show()
        if arguments.fullscreen:
            window.toggle_fullscreen()
        probe.start()
        wait_until(lambda: False, 0.3)  # let the window settle

        # ---- Precompute ----
        precompute_start = time.perf_counter()
        window.start()
        if not wait_until(lambda: window.result is not None, 600):
            raise RuntimeError("the Precompute did not finish")
        precompute_end = time.perf_counter()
        report["precompute_time"] = precompute_end - precompute_start
        report["precompute_longest_stall"] = longest_gap(precompute_start, precompute_end)
        inside = np.array([tick for tick in ticks if precompute_start <= tick <= precompute_end])
        gaps = np.diff(inside)
        long_gaps = np.flatnonzero(gaps > 0.04)
        report["precompute_stalls_over_40_ms"] = [
            [round(float(inside[index] - precompute_start), 3), round(float(gaps[index]), 3)]
            for index in long_gaps
        ]  # [s] (start of the stall after window.start(), its length)
        report["last_step"] = window.result.last_step

        # ---- Playback ----
        wait_until(lambda: player.frames_shown > 0, 5)
        wait_until(lambda: False, 0.5)  # past the first Frames
        if arguments.drag is not None:
            path = NodePath(NodeGroup.PROBES, 0) if arguments.probes else None
            stop_drag = start_drag(window, arguments.drag, arguments.reshape, path)
            wait_until(lambda: window.views.dragging.active, 5)
        frames_before = player.frames_shown
        paints_before = window.views.field_view.frame_item.paint_count
        shown_times: list[float] = []
        step_before = player.clock.step_number
        play_start = time.perf_counter()
        counted = player.frames_shown
        ranges_shown: set[tuple] = set()
        colour_bars_match = True

        def bars_match(frame) -> bool:
            """Whether each colour bar shows the range of this Frame's image."""
            return all(
                view.header.colour_bar.texts
                == tuple(format_number(value / request.scale_unit) for value in image.value_range)
                for view, image, request in zip(
                    window.views.views, frame.images, frame.request.views, strict=True
                )
            )

        def record() -> bool:
            nonlocal counted, colour_bars_match
            if player.frames_shown != counted:
                counted = player.frames_shown
                colour_bars_match &= bars_match(player.last_frame)
                ranges_shown.add(tuple(image.value_range for image in player.last_frame.images))
                shown_times.append(time.perf_counter())
            return time.perf_counter() - play_start >= arguments.play_seconds

        wait_until(record, arguments.play_seconds + 5)
        play_elapsed = time.perf_counter() - play_start  # [s]
        steps_played = player.clock.step_number - step_before
        if arguments.screenshot is not None:
            window.grab().save(str(arguments.screenshot))
            if arguments.probes:
                name = f"{arguments.screenshot.stem}_scope.png"
                window.scope.grab().save(str(arguments.screenshot.with_name(name)))
        if arguments.drag is not None:
            report["drag_move_rate"] = stop_drag() / play_elapsed  # [1/s]
            report["drag_left_the_project"] = window.document.project.scene is project.scene
        report["colour_bars_match_their_frames"] = colour_bars_match
        report["different_value_ranges"] = len(ranges_shown)
        report["playing"] = player.clock.playing
        report["frame_rate"] = (player.frames_shown - frames_before) / play_elapsed
        report["paint_rate"] = (
            window.views.field_view.frame_item.paint_count - paints_before
        ) / play_elapsed
        intervals = np.diff(shown_times) if len(shown_times) > 1 else np.array([np.nan])
        report["frame_interval_median"] = float(np.median(intervals))
        report["frame_interval_95th_percentile"] = float(np.percentile(intervals, 95))
        report["frame_interval_max"] = float(np.max(intervals))
        report["playback_speed"] = steps_played / play_elapsed / steps_per_period(project)
        report["set_speed"] = player.clock.speed
        report["frame_compute_time"] = player.last_frame.compute_time
        report["frame_size"] = [view.output_size for view in player.last_frame.request.views]

        # ---- Scrubbing ----
        player.pause()
        rng = np.random.default_rng(3)
        last_step = window.result.last_step
        targets = [int(step) for step in rng.integers(0, last_step + 1, SCRUB_COUNT)]
        targets[0] = last_step  # the far end, past every Checkpoint
        targets[1] = max(targets[2] - 1, 0)  # a step backward: must load a Checkpoint
        latencies, identical = [], []
        for target in targets:
            scrub_start = time.perf_counter()
            window.transport.time_slider.setValue(target)
            shown = wait_until(
                lambda target=target: (
                    player.last_frame is not None
                    and player.last_frame.request.step_number == target
                ),
                SCRUB_TIMEOUT,
            )
            latencies.append(time.perf_counter() - scrub_start if shown else float("inf"))
            if not shown:
                identical.append(False)
                continue
            frame = player.last_frame
            # the same request computed again by another path: from rest, then seek
            worker.seek(0).result(timeout=10)
            reference = worker.submit(render_frame, frame.request).result(timeout=10)
            identical.append(
                all(
                    np.array_equal(shown_image.pixels, reference_image.pixels)
                    and shown_image.value_range == reference_image.value_range
                    for shown_image, reference_image in zip(
                        frame.images, reference.images, strict=True
                    )
                )
            )
        report["scrub_targets"] = targets
        report["scrub_latencies"] = latencies
        report["scrub_identical"] = identical
        report["status"] = "ok"
        window.close()
    finally:
        probe.stop()
        worker.close()
    return report


CLICK_FRACTIONS = (0.25, 0.5, 0.75)  # [-] along the time slider
WAIT_TIMEOUT = 60.0  # [s]


def run_application(user_folder: Path) -> dict:
    """Run ``main`` and drive its window. Returns the report."""
    from PySide6.QtCore import QEvent, QEventLoop, QPointF, Qt, QTimer
    from PySide6.QtGui import QMouseEvent
    from PySide6.QtWidgets import QApplication

    from wave_dojo.app import UserSettings, steps_per_period
    from wave_dojo.gui.editor_window import EditorWindow
    from wave_dojo.gui.main import main as run_main

    application = QApplication(sys.argv[:1])
    report: dict = {"status": "failed", "examples": {}}

    def wait_until(predicate) -> None:
        deadline = time.perf_counter() + WAIT_TIMEOUT
        while not predicate():
            if time.perf_counter() > deadline:
                raise TimeoutError("the application did not get there")
            application.processEvents(QEventLoop.ProcessEventsFlag.WaitForMoreEvents, 20)

    def click(slider, fraction: float) -> None:
        start, end = slider.travel()
        position = QPointF(start + fraction * (end - start), slider.height() / 2)
        left, none = Qt.MouseButton.LeftButton, Qt.MouseButton.NoButton
        for kind, buttons in (
            (QEvent.Type.MouseButtonPress, left),
            (QEvent.Type.MouseButtonRelease, none),
        ):
            event = QMouseEvent(
                kind,
                position,
                slider.mapToGlobal(position),
                left,
                buttons,
                Qt.KeyboardModifier.NoModifier,
            )
            application.sendEvent(slider, event)

    def click_and_watch(window, fraction: float, playing: bool) -> dict:
        """Click on the slider, and wait for the first Frame of the new moment."""
        player = window.player
        player.play() if playing else player.pause()
        click(window.transport.time_slider, fraction)
        clicked_at = time.perf_counter()
        clock_step = player.clock.step_number
        rate = player.clock.steps_per_second if playing else 0.0  # [steps/s]

        def steps_since() -> float:
            return rate * (time.perf_counter() - clicked_at)

        def shows_the_moment() -> bool:
            frame = player.last_frame
            return frame is not None and (
                clock_step <= frame.request.step_number <= clock_step + steps_since() + 1
            )

        wait_until(shows_the_moment)
        return {
            "playing": playing,
            "expected_step": fraction * window.result.last_step,
            "clock_step": clock_step,
            "frame_step": player.last_frame.request.step_number,
            "steps_since": steps_since(),
            "latency": time.perf_counter() - clicked_at,  # [s]
            "state_kept": player.playing is playing,
        }

    def drive(window) -> None:
        sources = window.document.project.scene.sources
        report["starts_with"] = [window.files.name, len(sources)]
        paths = sorted((ROOT / "examples").glob("*.json"))
        for index, path in enumerate(paths):
            window.file_menu.open_recent(paths[index - 1])  # its Precompute is cancelled
            wait_until(lambda: window.progress_bar.value() > 0 or window.result is not None)
            window.file_menu.open_recent(path)
            wait_until(lambda: window.result is not None and window.player.last_frame is not None)
            project = window.document.project
            assert window.result.estimate.layout.visible_cells_x == round(
                project.scene.width / project.scene.cell_size
            )
            first_step = window.player.clock.step_number
            one_period_on = first_step + steps_per_period(project)
            wait_until(lambda step=one_period_on: window.player.clock.step_number > step)
            report["examples"][path.name] = {
                "steps_played": window.player.clock.step_number - first_step,
                "clicks": [
                    click_and_watch(window, fraction, playing)
                    for playing in (True, False)
                    for fraction in CLICK_FRACTIONS
                ],
            }
        report["status"] = "ok"

    def drive_and_quit() -> None:
        (window,) = (
            widget for widget in application.topLevelWidgets() if isinstance(widget, EditorWindow)
        )
        try:
            drive(window)
        finally:
            window.close()

    QTimer.singleShot(0, lambda: QTimer.singleShot(500, drive_and_quit))
    report["exit_code"] = run_main(["--user-folder", str(user_folder)])
    report["recovery_files"] = [path.name for path in user_folder.glob("recovery/*")]
    report["recent_files"] = [path.name for path in UserSettings(user_folder).recent_files]
    return report


# ============================================
# EDITS (WP2.4)
# ============================================


class EditingDesk:
    """A window on the real worker, a script's hands on it, and a witness at every paint.

    Args:
        user_folder: for the settings and the recovery copy.
        calibration_path: the machine calibration to use. If there is none, it is measured.
        project: the Project to open, default ``lens_project``.
    """

    def __init__(self, user_folder: Path, calibration_path: Path, project=None) -> None:
        import pyqtgraph as pg
        from PySide6.QtCore import Qt, QTimer
        from PySide6.QtWidgets import QApplication

        from wave_dojo.app import SimulationWorker
        from wave_dojo.gui.editor_window import EditorWindow
        from wave_dojo.gui.theme import apply_dark_theme

        self.application = QApplication(sys.argv[:1])
        apply_dark_theme(self.application)
        pg.setConfigOptions(antialias=False)
        self.worker = SimulationWorker(calibration_path=calibration_path)
        self.worker.ready.result(timeout=60)
        self.window = EditorWindow(self.worker, user_folder, project or self.lens_project())
        self.window.resize(1800, 1000)
        self.window.show()
        self.started: list[tuple[float, object]] = []  # (time [s], Project) of each Precompute
        self.origins: dict[int, object] = {}  # id of an image's pixels → its Project
        self.kept: list = []  # keeps those pixels alive, so that no id is used twice
        self.paints = {"in colour": 0, "greyed out": 0, "left in colour": 0}
        self.longest_left_in_colour = 0.0  # [s] since the edit that made an image Outdated
        self.false_pictures: list[str] = []  # Outdated images in colour for longer than allowed
        self.shown: list[tuple] = []  # (time [s], step [-], Project) of every Frame and Preview
        self.painted: list[tuple] = []  # (time [s], view, greyed out) of every paint
        self._watch()
        self.ticks: list[float] = []  # [s] of a 5 ms timer, whose gaps are the stalls
        self._probe = QTimer()
        self._probe.setTimerType(Qt.TimerType.PreciseTimer)
        self._probe.setInterval(STALL_PROBE_INTERVAL_MS)
        self._probe.timeout.connect(lambda: self.ticks.append(time.perf_counter()))
        self._probe.start()

    @staticmethod
    def lens_project():
        """What a user has after New and two drops: 99 × 33 µm, 1800 × 600 cells."""
        from wave_dojo.app import BuilderItem, add_node, builder_node, new_project

        project = new_project(1800)
        height = project.scene.height  # [m]
        for item, x in ((BuilderItem.PLANO_CONVEX_LENS, height), (BuilderItem.LINE_SOURCE, 5e-6)):
            project = add_node(project, builder_node(item, project.scene, x, height / 2)).project
        return project

    def _watch(self) -> None:
        """Note which Precompute every Frame is really rendered from, and compare at every
        paint."""
        from wave_dojo.app import simulation_inputs
        from wave_dojo.gui.views import OUTDATED_DELAY

        allowed = OUTDATED_DELAY + 0.05  # [s] with what the event loop may be late
        outdated_since: dict = {}  # view → when its image became Outdated [s]

        def is_outdated(view) -> bool:
            origin = self.origins[id(view.frame_item._buffer)]
            present = self.window.document.project
            return origin is not present and simulation_inputs(origin) != simulation_inputs(present)

        def on_document_change(change) -> None:
            for view in self.window.views.views:
                if view.frame_item.is_empty or not is_outdated(view):
                    outdated_since.pop(view, None)
                else:
                    outdated_since.setdefault(view, time.perf_counter())

        self.window.document.add_listener(on_document_change)
        show_frame = self.window.views.show_frame

        def watched_show_frame(frame, origin=None):
            view_of = {view.quantity: view for view in self.window.views.views}
            before = {
                view: self.origins.get(id(view.frame_item._buffer)) for view in view_of.values()
            }
            show_frame(frame, origin)
            for request in frame.request.views:
                view = view_of[request.quantity]
                if not is_outdated(view):
                    outdated_since.pop(view, None)
                elif self.origins[id(view.frame_item._buffer)] is not before[view]:
                    outdated_since[view] = -np.inf  # it should not have arrived in colour at all
            project = None if origin is None else origin.project
            self.shown.append((time.perf_counter(), frame.request.step_number, project))

        self.window.views.show_frame = watched_show_frame
        worker, window = self.worker, self.window
        projects_of: dict[int, object] = {}  # id of a PrecomputeResult → its Project
        results = []
        start_precompute, submit = worker.start_precompute, worker.submit

        def watched_start(project, progress, previews):
            self.started.append((time.perf_counter(), project))
            deliver = previews._deliver

            def remember_and_deliver(frame):  # on the worker's thread, where it was drawn
                for image in frame.images:
                    self.kept.append(image.pixels)
                    self.origins[id(image.pixels)] = project
                deliver(frame)

            previews._deliver = remember_and_deliver
            job = start_precompute(project, progress, previews)

            def remember(future):
                if future.exception() is None:
                    results.append(future.result())
                    projects_of[id(future.result())] = project

            job.future.add_done_callback(remember)
            return job

        def watched_submit(function, *arguments):
            def run(simulation, *arguments):
                frame = function(simulation, *arguments)
                for image in getattr(frame, "images", ()):
                    self.kept.append(image.pixels)
                    self.origins[id(image.pixels)] = projects_of[id(simulation.result)]
                return frame

            return submit(run, *arguments)

        worker.start_precompute, worker.submit = watched_start, watched_submit
        for view in window.views.views:
            item = view.frame_item
            paint = item.paint

            def watched_paint(painter, *arguments, view=view, item=item, paint=paint):
                if item.is_empty:
                    return
                if item.is_outdated:
                    self.paints["greyed out"] += 1
                elif not is_outdated(view):
                    self.paints["in colour"] += 1
                else:
                    self.paints["left in colour"] += 1
                    now = time.perf_counter()  # [s]
                    # a progress bar repaints the window at once, still within the edit and before
                    # on_document_change has been told of it: then the time begins here
                    age = now - outdated_since.setdefault(view, now)  # [s]
                    self.longest_left_in_colour = max(self.longest_left_in_colour, age)
                    if age > allowed:
                        self.false_pictures.append(f"{age:.3f} s, {window.status_label.text()}")
                paint(painter, *arguments)
                self.painted.append((time.perf_counter(), view, item.is_outdated))

            item.paint = watched_paint

    # ---- waiting ----

    def wait_until(self, predicate, timeout: float = 60.0) -> None:
        from PySide6.QtCore import QEventLoop

        deadline = time.perf_counter() + timeout
        while not predicate():
            if time.perf_counter() > deadline:
                raise TimeoutError(f"not reached: {self.window.status_label.text()}")
            self.application.processEvents(QEventLoop.ProcessEventsFlag.WaitForMoreEvents, 5)

    def wait(self, duration: float) -> None:
        end = time.perf_counter() + duration
        self.wait_until(lambda: time.perf_counter() >= end)

    def shows_the_present_scene(self) -> bool:
        """The present Scene's Precompute has ended, and a Frame of it is on screen, in colour."""
        inputs = self.window.precomputes.valid_inputs
        return (
            self.window.result is not None
            and self.window.player.last_frame is not None
            and all(
                view.computed_from(inputs) and not view.frame_item.is_outdated
                for view in self.window.views.visible_views
            )
        )

    def longest_stall(self, since: float) -> float:
        inside = [tick for tick in self.ticks if tick >= since]
        return float(np.max(np.diff(inside)))

    # ---- editing ----

    def move_lens(self, distance: float = 0.5e-6) -> None:
        from wave_dojo.app import NodeGroup, NodePath, node_at, replace_node

        document = self.window.document
        path = NodePath(NodeGroup.OPTICAL_ELEMENTS, 0)
        lens = node_at(document.project, path)
        pose = replace(lens.pose, x=lens.pose.x + distance)
        document.apply(replace_node(document.project, path, replace(lens, pose=pose)))

    def set_resolution(self, cells_per_wavelength: float) -> None:
        from wave_dojo.app import SCENE_PATH, replace_node

        document = self.window.document
        scene = document.project.scene
        scene = replace(scene, cell_size=scene.design_wavelength / cells_per_wavelength)
        document.apply(replace_node(document.project, SCENE_PATH, scene))

    def shown_time(self) -> float:
        """Simulated time [s] of the Frame on screen."""
        from wave_dojo.solver import stable_time_step

        player = self.window.player
        time_step = stable_time_step(player.run.project.scene.cell_size)  # [s]
        return player.last_frame.request.step_number * time_step

    def close(self) -> None:
        self._probe.stop()
        self.window.document.mark_saved()  # so that nobody has to answer "Save changes?"
        self.window.close()
        self.worker.close()


def run_edits(user_folder: Path) -> dict:
    """The acceptance criteria of WP2.4. Returns the report."""
    from wave_dojo.app import EDIT_DELAY
    from wave_dojo.app.precompute_controller import PrecomputePhase
    from wave_dojo.model.sources import period
    from wave_dojo.solver import stable_time_step

    desk = EditingDesk(user_folder, copied_calibration(user_folder))
    window, player, document = desk.window, desk.window.player, desk.window.document
    controller, bar = window.precomputes, window.precompute_bar
    report: dict = {"status": "failed"}
    try:
        window.start()
        desk.wait_until(desk.shows_the_present_scene)
        report["plays_after_open"] = player.playing
        solver_class = desk.worker.submit(
            lambda simulation: type(simulation.waves.solvers[0])
        ).result(30)

        # ---- edits that keep the grid shape: how long until the new Frame ----
        times, stalls = [], []
        for _ in range(3):
            desk.wait(0.5)
            edited_at = time.perf_counter()
            desk.move_lens()
            desk.wait_until(desk.shows_the_present_scene)
            times.append(time.perf_counter() - edited_at)
            stalls.append(desk.longest_stall(edited_at))
        report["edit_to_frame_times"] = times  # [s]
        report["edit_longest_stall"] = max(stalls)  # [s]

        # ---- ten edits closer together than the delay, such as an arrow key that is held ----
        count = len(desk.started)
        for _ in range(10):
            desk.wait(EDIT_DELAY / 4)
            edited_at = time.perf_counter()
            desk.move_lens()
        desk.wait_until(desk.shows_the_present_scene)
        report["ten_edits_started"] = len(desk.started) - count
        report["ten_edits_delay"] = desk.started[-1][0] - edited_at  # [s]

        # ---- an edit during a Precompute ----
        desk.move_lens()
        desk.wait_until(lambda: controller.phase is PrecomputePhase.RUNNING)
        desk.wait_until(lambda: bar.progress_bar.value() > 0)
        count = len(desk.started)
        desk.move_lens()
        report["edit_cancels"] = controller.phase is PrecomputePhase.SETTLING
        desk.wait_until(desk.shows_the_present_scene)
        report["edit_during_a_precompute_started"] = len(desk.started) - count

        # ---- undo before the next start ----
        count = len(desk.started)
        run = player.run
        desk.move_lens()
        document.undo()
        report["undo_brings_the_run_back"] = player.run is run and desk.shows_the_present_scene()
        desk.wait(0.5)
        report["undo_started"] = len(desk.started) - count

        # ---- the moment is kept, to within one step ----
        report["moment_errors"] = []  # [steps] of the new grid
        report["play_or_pause_kept"] = True
        wave_period = period(document.project.scene.design_wavelength)  # [s]
        for playing, cells in ((False, None), (False, 13), (True, 10), (True, 7.3), (False, 10)):
            player.play()
            time_step = stable_time_step(document.project.scene.cell_size)  # [s]
            player.seek(round(100 * wave_period / time_step))
            if not playing:
                player.pause()
            desk.move_lens() if cells is None else desk.set_resolution(cells)
            held = player._held.time  # [s] what the views show from now on
            if not playing:
                assert abs(held - 100 * wave_period) <= time_step
            opened_at = []
            player.run_opened.connect(lambda run, opened_at=opened_at: opened_at.append(run))
            desk.wait_until(lambda opened_at=opened_at: opened_at)
            time_step = stable_time_step(document.project.scene.cell_size)  # [s] the new one
            first_step = player.clock._anchor_step  # [-] where it goes on
            report["moment_errors"].append(abs(first_step * time_step - held) / time_step)
            report["play_or_pause_kept"] &= player.playing is playing
            desk.wait_until(desk.shows_the_present_scene)
            if not playing:
                desk.wait_until(
                    lambda held=held, step=time_step: abs(desk.shown_time() - held) <= step
                )

        # ---- cancelled by hand halfway ----
        desk.set_resolution(20)
        desk.wait_until(lambda: controller.phase is PrecomputePhase.RUNNING)
        desk.wait_until(lambda: controller.progress[0] > controller.progress[1] / 2)
        bar.cancel_button.click()
        desk.wait_until(desk.shows_the_present_scene)
        result = window.result
        report["cancelled_at"] = result.last_step / result.total_steps
        report["slider_ends_there"] = window.transport.time_slider.maximum() == result.last_step
        player.play()
        player.seek(result.last_step - 50)
        desk.wait_until(lambda: player.last_frame.request.step_number == result.last_step)
        report["cancelled_plays_to_its_end"] = not player.playing

        # ---- the limits ----
        count = len(desk.started)
        desk.set_resolution(200)
        desk.wait_until(lambda: controller.phase is not PrecomputePhase.SETTLING)
        report["refused"] = [controller.phase.name, window.status_label.text()]
        desk.set_resolution(50)  # about 15 s
        desk.wait_until(lambda: controller.phase is not PrecomputePhase.SETTLING)
        desk.wait(1.0)
        report["too_long"] = [controller.phase.name, window.status_label.text()]
        report["limits_started"] = len(desk.started) - count
        bar.precompute_button.click()
        desk.wait_until(lambda: bar.progress_bar.value() > 0)
        report["button_started"] = len(desk.started) - count

        # ---- a failure on the worker, in the middle of changing the grid ----
        load_medium = solver_class.load_medium

        def fail(self, medium):
            solver_class.load_medium = load_medium
            self.close()  # the old fields are freed before the new ones fail
            raise RuntimeError("no GPU memory left")

        solver_class.load_medium = fail
        desk.set_resolution(11)
        desk.wait_until(lambda: controller.phase is PrecomputePhase.FAILED)
        report["failure"] = window.status_label.text()
        desk.move_lens()
        desk.wait_until(desk.shows_the_present_scene)
        report["works_after_the_failure"] = window.result.completed

        # ---- another Project during a Precompute, and closing during one ----
        desk.move_lens()
        desk.wait_until(lambda: controller.phase is PrecomputePhase.RUNNING)
        example = ROOT / "examples/double_slit.json"
        document.mark_saved()
        window.file_menu.open_recent(example)
        desk.wait_until(desk.shows_the_present_scene)
        report["opened_plays"] = player.playing and window.files.name == example.name
        desk.set_resolution(25)
        desk.wait_until(lambda: controller.phase is PrecomputePhase.RUNNING)
        closing_at = time.perf_counter()
        desk.close()
        report["close_time"] = time.perf_counter() - closing_at  # [s]
        report["paints"] = desk.paints
        report["longest_left_in_colour"] = desk.longest_left_in_colour  # [s]
        report["false_pictures"] = desk.false_pictures
        report["precomputes"] = len(desk.started)
        report["status"] = "ok"
    finally:
        desk.close()
    return report


def copied_calibration(user_folder: Path) -> Path:
    """A copy of this machine's calibration, so that the user's own is only read."""
    from wave_dojo.app import default_calibration_path

    path = user_folder / "calibration.json"
    if default_calibration_path().exists():
        path.write_bytes(default_calibration_path().read_bytes())
    return path


# ============================================
# HOW SOON THE WAVES FOLLOW (WP3.5)
# ============================================


class Follower:
    """Edits one Project again and again, and times what the views show then."""

    def __init__(self, desk: EditingDesk, resize: bool = False) -> None:
        self.desk = desk
        self.resize = resize
        self.edit_count = 0  # [-]
        self.cell_size = desk.window.document.project.scene.cell_size  # [m]

    def edit(self) -> None:
        """Move the Lens by a tidy step, twice forward and then back again, or give the grid 9.5
        cells where it had 10, and back. A move never brings back the Scene before the last edit,
        because its Checkpoints might count again."""
        from wave_dojo.app import SCENE_PATH, NodeGroup, NodePath, replace_node, shift_node

        document = self.desk.window.document
        count = self.edit_count  # [-]
        self.edit_count += 1
        if self.resize:
            cell_size = self.cell_size / 0.95 if count % 2 == 0 else self.cell_size  # [m]
            scene = replace(document.project.scene, cell_size=cell_size)
            document.apply(replace_node(document.project, SCENE_PATH, scene))
        else:
            lens = NodePath(NodeGroup.OPTICAL_ELEMENTS, 0)
            document.apply(shift_node(document.project, lens, (1, 1, -2)[count % 3], 0))

    def park(self, playhead: float) -> None:
        """Pause at a fraction [-] of the run, and wait until its Frame is there."""
        player = self.desk.window.player
        player.pause()
        player.seek(round(playhead * self.desk.window.result.last_step))
        step_number = player.clock.step_number
        self.desk.wait_until(
            lambda: (
                player.last_frame is not None
                and player.last_frame.request.step_number == step_number
            )
        )

    def time_one(self, edits: int = 1, interval: float = 0.0) -> dict:
        """Edit, wait for everything that follows, and say when it came [s] after the last edit.

        Args:
            edits: how many edits [-].
            interval: time between two of them [s].
        """
        from wave_dojo.app.playback import step_at
        from wave_dojo.solver import stable_time_step

        desk, window = self.desk, self.desk.window
        player = window.player
        moment = player.clock.step_number * player._time_step()  # [s] simulated
        starts = len(desk.started)
        for edit in range(edits):
            if edit > 0:
                desk.wait(interval)
            desk.shown.clear()
            desk.painted.clear()
            edited_at = time.perf_counter()
            self.edit()
        applied_at = time.perf_counter()
        project = window.document.project
        desk.wait_until(desk.shows_the_present_scene)
        ended_at = time.perf_counter()
        time_step = stable_time_step(project.scene.cell_size)  # [s]
        step_number = step_at(moment, time_step, window.result.last_step)
        new = [(at, step) for at, step, origin in desk.shown if origin is project]
        at_the_moment = next(at for at, step in new if step == step_number)

        def painted_since(since: float) -> dict:
            """When each view was painted for the first time since then [s]."""
            first: dict = {}
            for at, view, _ in desk.painted:
                if at > since:
                    first.setdefault(view, at)
            return first

        views = window.views.visible_views
        desk.wait_until(lambda: len(painted_since(at_the_moment)) == len(views), 5)
        painted_at = max(painted_since(at_the_moment).values())
        desk.wait(0.05)
        greyed = [at for at, _, is_grey in desk.painted if is_grey]  # [s]
        grey_time = 0.0  # [s] from the first grey paint to the first one in colour after the last
        if greyed:
            in_colour = (at for at, _, is_grey in desk.painted if not is_grey)
            grey_time = next(at for at in in_colour if at > greyed[-1]) - greyed[0]
        return {
            "applied": applied_at - edited_at,
            "first_new_waves": new[0][0] - edited_at,
            "moment_painted": painted_at - edited_at,
            "ended": ended_at - edited_at,
            "previews_on_the_way": sum(step < step_number for _, step in new),
            "grey": bool(greyed),
            "grey_time": grey_time,
            "longest_stall": desk.longest_stall(edited_at),
            "started": len(desk.started) - starts,
        }


def follow_edits(user_folder: Path, arguments: argparse.Namespace) -> dict:
    """How soon the waves follow single edits (WP3.5). Returns the report."""
    from wave_dojo.model.project_json import load_project

    project = load_project(arguments.project)
    desk = EditingDesk(user_folder, copied_calibration(user_folder), project)
    report: dict = {"status": "failed", "pause": arguments.pause, "series": {}}
    try:
        desk.window.start()
        desk.wait_until(desk.shows_the_present_scene)
        follower = Follower(desk, arguments.resize)
        for playhead in arguments.playheads:
            follower.park(playhead)
            if arguments.pause < 1.5:  # the first ones only raise the GPU's clocks
                for _ in range(3):
                    follower.time_one()
            edits = []
            for _ in range(arguments.repeats):
                desk.wait(arguments.pause)
                edits.append(follower.time_one())
            series = {
                f"{key}_{name}": float(function([edit[key] for edit in edits]))
                for key in (
                    "first_new_waves",
                    "moment_painted",
                    "ended",
                    "grey_time",
                    "longest_stall",
                )
                for name, function in (("median", np.median), ("min", np.min), ("max", np.max))
            }
            series["grey_count"] = sum(edit["grey"] for edit in edits)
            series["edits"] = edits
            report["series"][str(playhead)] = series
        report["false_pictures"] = desk.false_pictures
        report["longest_left_in_colour"] = desk.longest_left_in_colour  # [s]
        report["status"] = "ok"
    finally:
        desk.close()
    return report


def edit_quickly(user_folder: Path, path: Path) -> dict:
    """Edits faster than their Precomputes (WP3.5). Returns the report."""
    from wave_dojo.app import EDIT_DELAY, free_gpu_memory
    from wave_dojo.model.project_json import load_project

    desk = EditingDesk(user_folder, copied_calibration(user_folder), load_project(path))
    report: dict = {"status": "failed"}
    lengths = []  # [-] of the worker's queue, whenever a Precompute is added
    start_precompute = desk.worker.start_precompute

    def watched_start(*start_arguments):
        job = start_precompute(*start_arguments)
        lengths.append(desk.worker._jobs.qsize())
        return job

    desk.worker.start_precompute = watched_start
    try:
        desk.window.start()
        desk.wait_until(desk.shows_the_present_scene)
        follower = Follower(desk)
        follower.park(0.5)
        follower.time_one()
        for name, edits, interval in (
            ("ten_edits_100_ms_apart", 10, 0.1),
            # not a multiple of 3, which would bring back the Scene that is still on screen
            ("many_edits_that_cancel", 61, EDIT_DELAY + 0.01),
        ):
            desk.wait(0.7)  # until NVML's reading has settled
            free_before = free_gpu_memory()  # [byte]
            lengths.clear()
            measured = follower.time_one(edits, interval)
            desk.wait(0.7)
            report[name] = {
                **measured,
                "longest_queue": max(lengths),
                "memory_change": free_before - free_gpu_memory(),  # [byte]
                "last_shown_is_the_last_edit": desk.shown[-1][2] is desk.window.document.project,
            }
        report["false_pictures"] = desk.false_pictures
        report["longest_left_in_colour"] = desk.longest_left_in_colour  # [s]
        report["status"] = "ok"
    finally:
        desk.close()
    return report


def compare_previews(user_folder: Path, path: Path) -> dict:
    """Whether the Previews show what the finished run shows (WP3.5). Returns the report."""
    from gui_fakes import FAKE_CALIBRATION

    from wave_dojo.app import save_calibration
    from wave_dojo.app.calibration import current_machine
    from wave_dojo.model.project_json import load_project
    from wave_dojo.solver.cuda_driver import device_name

    calibration = replace(FAKE_CALIBRATION, backend=device_name(), machine=current_machine())
    save_calibration(calibration, user_folder / "calibration.json")
    desk = EditingDesk(user_folder, user_folder / "calibration.json", load_project(path))
    window, player = desk.window, desk.window.player
    report: dict = {"status": "failed", "comparisons": []}
    frames = []  # those of the present Scene: (is a Preview, Frame)
    show_frame = window.views.show_frame

    def watched_show_frame(frame, origin=None):
        show_frame(frame, origin)
        if origin.project is window.document.project:
            frames.append((window.result is None, frame))

    window.views.show_frame = watched_show_frame
    try:
        window.start()
        desk.wait_until(desk.shows_the_present_scene)
        assert desk.worker.calibration == calibration
        for resize, zoom in ((False, False), (True, False), (False, True)):
            follower = Follower(desk, resize)
            follower.park(0.4)
            frames.clear()
            if zoom:
                follower.edit()
                desk.wait_until(lambda: frames)  # the moment has passed
                window.views.show_area(window.views.field_view.centre(), 0.01)  # [µm], [µm/px]
                desk.wait_until(desk.shows_the_present_scene)
                desk.wait_until(lambda: frames[-1][1].request == player.last_frame.request)
            else:
                follower.time_one()
            frame = player.last_frame
            step_number = frame.request.step_number
            same = [
                preview
                for is_preview, preview in frames
                if is_preview and preview.request == frame.request
            ]
            report["comparisons"].append(
                {
                    "resize": resize,
                    "zoom": zoom,
                    "previews": len(same),
                    "identical": all(
                        np.array_equal(image.pixels, expected.pixels)
                        and image.value_range == expected.value_range
                        for preview in same
                        for image, expected in zip(preview.images, frame.images, strict=True)
                    ),
                    "moment": step_number / window.result.last_step,
                }
            )
        report["status"] = "ok"
    finally:
        desk.close()
    return report


def start_on_a_new_machine(user_folder: Path) -> dict:
    """The first start on a machine, whose speeds are measured before the first Precompute."""
    calibration_path = user_folder / "calibration.json"
    desk = EditingDesk(user_folder, calibration_path)
    window = desk.window
    report: dict = {"status": "failed"}
    try:
        started_at = time.perf_counter()
        window.start()
        desk.wait(0.1)
        report["first_status"] = window.status_label.text()
        desk.move_lens()
        desk.wait_until(desk.shows_the_present_scene)
        report["time_to_first_frame"] = time.perf_counter() - started_at  # [s]
        report["longest_stall"] = desk.longest_stall(started_at)  # [s]
        report["precomputes"] = len(desk.started)
        report["calibration_saved"] = calibration_path.exists()
        report["status"] = "ok"
    finally:
        desk.close()
    return report


# ============================================
# THE SCOPE (WP3.10)
# ============================================


def try_scope(user_folder: Path, pictures: Path | None) -> dict:
    """The Scope's window as the window system treats it. Returns the report: what was checked, and
    whether it was so."""
    import ctypes

    from gui_mouse import drag, move, position, press, release, settle
    from PySide6.QtCore import QEvent, QPointF, Qt
    from PySide6.QtGui import QMouseEvent
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication

    from wave_dojo.app import BuilderItem, NodeGroup, NodePath, UserSettings
    from wave_dojo.gui.editor_window import EditorWindow
    from wave_dojo.solver import Quantity

    windows = ctypes.windll.user32
    owner, activate, no_activate = 4, 0x0021, 3  # GW_OWNER, WM_MOUSEACTIVATE, MA_NOACTIVATE
    for function in (windows.GetForegroundWindow, windows.GetWindow, windows.SendMessageW):
        function.restype = ctypes.c_ssize_t
    desk = EditingDesk(user_folder, copied_calibration(user_folder))
    window, scope, document = desk.window, desk.window.scope, desk.window.document
    checks: dict[str, bool] = {}
    report: dict = {"status": "failed", "checks": checks}
    path = NodePath(NodeGroup.PROBES, 0)
    field_plot = scope.plots[Quantity.FIELD]

    def handle(widget) -> ctypes.c_void_p:
        return ctypes.c_void_p(int(widget.winId()))

    def has_keyboard(widget) -> bool:
        return (
            windows.GetForegroundWindow() == int(window.winId())
            and QApplication.activeWindow() is window
            and QApplication.focusWidget() is widget
        )

    def picture(name: str) -> None:
        """The main window with the Scope where it is in front of it, and the Scope alone."""
        if pictures is None:
            return
        from PySide6.QtGui import QPainter

        pictures.mkdir(parents=True, exist_ok=True)
        both, alone = window.grab(), scope.grab()
        alone.save(str(pictures / f"{name}_scope.png"))
        if scope.isVisible():
            painter = QPainter(both)
            painter.drawPixmap(scope.pos() - window.geometry().topLeft(), alone)
            painter.end()
        both.save(str(pictures / f"{name}.png"))

    try:
        window.start()
        window.activateWindow()
        desk.wait_until(desk.shows_the_present_scene)
        field = window.views.field_view
        plot = field.plot_widget
        checks["closed without a Probe"] = not scope.isVisible()
        started = len(desk.started)

        window._add_in_the_middle(BuilderItem.PROBE)
        desk.wait(0.5)
        report["this program was in front"] = windows.GetForegroundWindow() == int(window.winId())
        checks["opens when a Probe is added"] = scope.isVisible() and not scope.rolled_up
        checks["the view keeps the keyboard"] = has_keyboard(plot)
        above = windows.GetWindow(handle(scope), owner)
        checks["stays in front of the main window"] = above == int(window.winId())
        answer = windows.SendMessageW(handle(scope), activate, handle(window), 0x02010001)
        checks["a click on it doesn't activate it"] = answer == no_activate
        checks["has curves"] = all(len(each.curves) == 1 for each in scope.plots.values())
        report["default place"] = list(scope.geometry().getRect())

        # ---- a drag goes on while the Scope opens, closes and changes ----
        window.player.pause()
        window.player.seek(window.result.last_step)
        desk.wait(0.3)
        probe = document.project.scene.probes[0]
        start = position(field, probe.pose.x, probe.pose.y + 3e-6)
        before = field_plot.curves[0].values
        press(field, start)
        move(field, start + QPointF(60, 0))
        scope.close()
        desk.wait(0.1)
        scope.bring_back()
        desk.wait(0.2)
        checks["opening doesn't cancel a drag"] = window.views.dragging.active
        after = field_plot.curves[0].values
        checks["the curve follows while paused"] = not np.array_equal(before, after)
        checks["no Edit before the release"] = document.project.scene.probes[0] == probe
        picture("dragging")
        release(field, start + QPointF(60, 0))
        desk.wait(0.2)
        checks["an Edit at the release"] = document.project.scene.probes[0] != probe
        checks["no Precompute"] = len(desk.started) == started and window.result is not None

        # ---- the keyboard, after clicks into the Scope ----
        for widget in (field_plot, scope.title_bar):
            QTest.mouseClick(widget, Qt.MouseButton.LeftButton)
        desk.wait(0.1)
        checks["the view keeps the keyboard after clicks"] = has_keyboard(plot)
        playing = window.player.playing
        QTest.keyClick(QApplication.focusWidget(), Qt.Key.Key_Space)
        settle()
        checks["Space works"] = window.player.playing is not playing
        QTest.keyClick(QApplication.focusWidget(), Qt.Key.Key_H)
        desk.wait(0.2)
        checks["H works"] = not document.project.scene.probes[0].enabled
        checks["a Probe that is off has no curve"] = field_plot.curves == ()
        picture("switched_off")
        QTest.keyClick(QApplication.focusWidget(), Qt.Key.Key_H)
        desk.wait(0.2)

        # ---- rolling up, coming back, closing ----
        place = scope.geometry()
        QTest.mouseClick(scope.title_bar.roll_button, Qt.MouseButton.LeftButton)
        desk.wait(0.2)
        report["height rolled up"] = scope.height()
        checks["rolls up to its title bar"] = (
            scope.isVisible() and scope.height() < 50 and scope.pos() == place.topLeft()
        )
        picture("rolled_up")
        probe = document.project.scene.probes[0]
        drag(field, position(field, probe.pose.x, probe.pose.y))  # a click on it, selected already
        desk.wait(0.2)
        checks["a click on the Probe brings it back"] = scope.geometry() == place
        QTest.mouseClick(scope.title_bar.close_button, Qt.MouseButton.LeftButton)
        desk.wait(0.2)
        checks["closes"] = not scope.isVisible() and window.isVisible()
        item = window.tree.item_at(path)
        QTest.mouseClick(
            window.tree.viewport(),
            Qt.MouseButton.LeftButton,
            pos=window.tree.visualItemRect(item).center(),
        )
        desk.wait(0.2)
        checks["a click in the tree brings it back"] = scope.geometry() == place

        # ---- several Probes, moved and resized with the mouse ----
        document.open(with_probes(desk.lens_project(), 4))
        desk.wait_until(desk.shows_the_present_scene)
        scope.setGeometry(window.x() + 500, window.y() + 300, 700, 620)
        window.player.pause()
        window.player.seek(window.result.last_step)
        desk.wait(0.3)
        point = QPointF(field_plot.plot_area().center().x() + 40, 0)  # [px]
        curve = field_plot.curves[0]
        point.setY(float(field_plot.to_pixels(0.0, curve.values[len(curve.values) // 2])[1]))
        where, no_button = QPointF(field_plot.mapToGlobal(point)), Qt.MouseButton.NoButton
        no_key = Qt.KeyboardModifier.NoModifier
        kind = QEvent.Type.MouseMove
        event = QMouseEvent(kind, point, where, no_button, no_button, no_key)
        QApplication.sendEvent(field_plot, event)
        checks["shows the value under the cursor"] = field_plot.value_text() != ""
        picture("several")
        checks["keyboard still in the main window"] = QApplication.activeWindow() is window

        # ---- the place is remembered, unless no screen shows it ----
        place = scope.geometry()
        desk.window.document.mark_saved()
        window.close()
        settle()
        checks["closes with the main window"] = not scope.isVisible()
        settings = UserSettings(user_folder)
        checks["the place is stored"] = settings.read("scope") == list(place.getRect())
        for name, stored, expected in (
            ("comes back where it was", list(place.getRect()), place),
            ("a place outside all screens isn't used", [90_000, 90_000, 500, 400], None),
            ("a place above the screen isn't used", [300, -80, 500, 400], None),
        ):
            settings.write("scope", stored)
            second = EditorWindow(None, user_folder, document.project)
            second.resize(1400, 900)
            second.show()
            second.scope.show_project(document.project, opened=True)
            settle()
            found = second.scope.geometry()
            if expected is None:
                visible = second.screen().availableGeometry().contains(found)
                checks[name] = visible and list(found.getRect())[2:] != stored[2:]
            else:
                checks[name] = found == expected
            second.close()
            settle()
        report["status"] = "ok" if all(checks.values()) else "some checks failed"
    finally:
        desk.close()
    return report


# ============================================
# AN OPTICAL AXIS BY MOUSE (WP3.11)
# ============================================


def try_axis(user_folder: Path, tilt: float, pictures: Path | None) -> dict:
    """An Optical Axis at an angle [°], used as a user would. Returns the report: what was checked,
    and whether it was so."""
    import math

    from gui_mouse import carry_item, drop_item, move, position, press, release
    from PySide6.QtCore import QPointF, Qt
    from PySide6.QtTest import QTest

    from wave_dojo.app import (
        BuilderItem,
        NodeGroup,
        NodePath,
        handles,
        new_project,
        node_at,
        place_node,
    )
    from wave_dojo.model import Pose

    desk = EditingDesk(user_folder, copied_calibration(user_folder), new_project(1800))
    window, document = desk.window, desk.window.document
    view = window.views.field_view
    axis_path = NodePath(NodeGroup.OPTICAL_ELEMENTS, 0)
    shift, no_key = Qt.KeyboardModifier.ShiftModifier, Qt.KeyboardModifier.NoModifier
    checks: dict[str, bool] = {}
    texts: dict[str, str] = {}  # what the status bar said before each release
    report: dict = {"status": "failed", "checks": checks, "texts": texts}

    def picture(name: str) -> None:
        desk.wait(0.15)
        texts[name] = window.statusBar().currentMessage()
        if pictures is not None:
            pictures.mkdir(parents=True, exist_ok=True)
            window.grab().save(str(pictures / f"{name}.png"))

    def point(along: float, pixels: float = 0.0) -> QPointF:
        """At a distance along the axis [µm] and across it [px], in the view [px]."""
        axis = node_at(document.project, axis_path)
        across = pixels * view.scale() * 1e-6  # [m]
        return position(view, *axis.pose.to_scene(along * 1e-6, across))

    def places() -> list[float]:
        """Where the elements are along the axis [µm]."""
        axis = node_at(document.project, axis_path)
        return [
            round(axis.pose.to_local(placed.pose.x, placed.pose.y)[0] * 1e6, 3)
            for placed in axis.placed_elements()
        ]

    def dragged(name: str, start: QPointF, *ends: QPointF, keys=no_key) -> None:
        """Drag over some points, with a picture at the last one, before the release."""
        press(view, start, keys)
        for end in ends:
            move(view, start + (end - start) / 2, keys)
            move(view, end, keys)
        picture(name)
        release(view, ends[-1], keys)
        desk.wait(0.05)

    try:
        window.start()
        window.activateWindow()
        scene = document.project.scene
        middle = scene.height / 2  # [m]
        near = position(view, 40e-6, middle) + QPointF(0, 4)
        carry_item(window, BuilderItem.OPTICAL_AXIS, view, near)
        picture("01_new_axis")
        drop_item(window, BuilderItem.OPTICAL_AXIS, view, near)
        checks["the axis is on the centre line"] = node_at(
            document.project, axis_path
        ).pose == Pose(0.0, middle)
        if tilt:
            pose = Pose(12e-6, 0.12 * scene.height, math.radians(tilt))
            document.apply(place_node(document.project, axis_path, pose))
        carry_item(window, BuilderItem.LINE_SOURCE, view, point(4, 4))
        picture("02_new_source_on_the_axis")
        drop_item(window, BuilderItem.LINE_SOURCE, view, point(4, 4))
        source = document.project.scene.sources[0]
        checks["a new Source has its direction"] = math.isclose(
            source.pose.angle, math.radians(tilt), abs_tol=1e-9
        )
        for number, (item, along) in enumerate(
            (
                (BuilderItem.PLANO_CONVEX_LENS, 20),
                (BuilderItem.BICONVEX_LENS, 45),
                (BuilderItem.BICONCAVE_LENS, 32),
            )
        ):
            carry_item(window, item, view, point(along, 30), point(along, 4))
            picture(f"03_new_lens_{number}")
            drop_item(window, item, view, point(along, 4))
        checks["three Lenses in the order of their places"] = places() == sorted(places())
        checks["they are where they were dropped"] = np.allclose(places(), [20, 32, 45], atol=0.06)
        desk.wait_until(desk.shows_the_present_scene)
        picture("04_waves")

        middle_lens = NodePath(NodeGroup.OPTICAL_ELEMENTS, 0, 1)
        document.select(middle_lens)
        before = places()
        dragged("05_along", point(32, 40), point(36, 45))
        checks["the others stay"] = np.allclose(places(), [before[0], 36, before[2]], atol=0.06)
        window.undo()
        dragged("06_along_with_shift", point(32, 40), point(36, 45), keys=shift)
        checks["Shift takes those behind"] = np.allclose(places(), [20, 36, 49], atol=0.12)
        window.undo()
        dragged("07_limit", point(32, 40), point(60, 40))
        checks["it stops at the neighbour"] = "(limit)" in texts["07_limit"]
        axis = node_at(document.project, axis_path)
        checks["it touches the neighbour exactly"] = axis.entries[2].gap == 0.0
        window.undo()

        viewport = view.plot_widget._viewport()[0]
        found = handles(
            document.project, middle_lens, viewport.rectangle(0.0), viewport.pixel_size
        )[1]
        thickness = next(each for each in found if each.quantity == "centre_thickness")
        start = position(view, thickness.x, thickness.y)
        dragged("08_thicker", start, start + point(50) - point(46))
        after = places()
        checks["a thicker one pushes those behind"] = np.allclose(
            after, [before[0], before[1] + 2, before[2] + 4], atol=0.12
        )
        window.undo()

        undone = document.project.scene
        dragged("09_held", point(32, 0), point(32, 35))
        checks["35 px away it is still attached"] = document.project.scene == undone
        beside = point(34, 80)  # nothing is near, so nothing attracts
        dragged("10_detaching", point(32, 0), beside)
        free = NodePath(NodeGroup.OPTICAL_ELEMENTS, 1)
        checks["it is detached and selected"] = document.selection == free
        dragged("11_before_attaching", beside, point(8, 20))
        checks["20 px away it stays free"] = document.selection == free
        dragged("12_attaching", point(8, 20), point(8, 4))
        checks["it is attached before the others"] = document.selection == NodePath(
            NodeGroup.OPTICAL_ELEMENTS, 0, 0
        )
        press(view, point(8, 30))
        move(view, point(12, 30))
        move(view, point(14, 80))
        QTest.keyClick(view.plot_widget, Qt.Key.Key_Escape)
        release(view, point(14, 80))
        checks["Esc leaves everything"] = np.allclose(places(), [8, 20, 45], atol=0.12)
        for _ in range(3):
            window.undo()
        checks["every drag was one Edit"] = document.project.scene == undone
        document.select(axis_path)
        window.remove_axis_action.trigger()
        picture("13_axis_removed")
        checks["the elements are still there"] = len(document.project.scene.optical_elements) == 3
        desk.wait_until(desk.shows_the_present_scene)
        report["status"] = "ok" if all(checks.values()) else "some checks failed"
        for name, passed in checks.items():
            checks[name] = bool(passed)
    finally:
        desk.close()
    return report


# ============================================
# SNAPPING
# ============================================


def try_edges(user_folder: Path, pictures: Path | None) -> dict:
    """The Scene resized with the mouse, as a user would. Returns the report: what was checked, and
    whether it was so."""
    from gui_mouse import move, position, press, release
    from PySide6.QtCore import QPointF, Qt
    from PySide6.QtTest import QTest

    from wave_dojo.app import BuilderItem, PrecomputePhase, add_node, builder_node

    project = EditingDesk.lens_project()
    height = project.scene.height  # [m]
    for item, x in ((BuilderItem.PROBE, 60e-6), (BuilderItem.CIRCLE, 85e-6)):
        project = add_node(project, builder_node(item, project.scene, x, height / 2)).project
    desk = EditingDesk(user_folder, copied_calibration(user_folder), project)
    window, document = desk.window, desk.window.document
    view = window.views.field_view
    checks: dict[str, bool] = {}
    texts: dict[str, str] = {}  # what the status bar said before each release
    report: dict = {"status": "failed", "checks": checks, "texts": texts}

    def picture(name: str) -> None:
        desk.wait(0.15)
        if pictures is not None:
            pictures.mkdir(parents=True, exist_ok=True)
            window.grab().save(str(pictures / f"{name}.png"))

    def point(x: float, y: float) -> QPointF:
        """A point [µm] of the Scene in the view [px]."""
        return position(view, x * 1e-6, y * 1e-6)

    def size() -> tuple[float, float]:
        """The size of the Scene [µm]."""
        return document.project.scene.width * 1e6, document.project.scene.height * 1e6

    def dragged(name: str, start: QPointF, end: QPointF, let_go: bool = True) -> None:
        """Drag, with pictures before and right after the release."""
        press(view, start)
        move(view, start + (end - start) / 2)
        move(view, end)
        picture(f"{name}_before")
        texts[name] = window.statusBar().currentMessage()
        if not let_go:
            QTest.keyClick(view.plot_widget, Qt.Key.Key_Escape)
        release(view, end)
        picture(f"{name}_after")

    def ready() -> bool:
        desk.wait_until(desk.shows_the_present_scene)
        return True

    def scale_positions(on: bool) -> None:
        editor = window.properties.editor
        editor.preferences = replace(editor.preferences, scale_positions=on)

    def places() -> np.ndarray:
        """Where the nodes are on the screen [px]."""
        scene = document.project.scene
        nodes = (*scene.sources, *scene.optical_elements, *scene.probes)
        points = [position(view, node.pose.x, node.pose.y) for node in nodes]
        return np.array([(point.x(), point.y()) for point in points])

    try:
        window.start()
        window.activateWindow()
        ready()
        started = len(desk.started)
        dragged("01_escaped", point(99, 10), point(80, 10), let_go=False)
        checks["Esc leaves everything"] = np.allclose(size(), (99, 33))
        checks["nothing was Precomputed"] = len(desk.started) == started
        dragged("02_right", point(99, 10), point(125, 10))
        checks["the right Edge"] = np.allclose(size(), (125, 33), atol=0.06)
        checks["the new waves came"] = ready()
        picture("03_waves")
        window.set_automatic_precompute(False)
        window.player.pause()
        window.views.show_area((14.0, 6.0), 0.05)  # [µm], [µm per px]
        desk.wait(0.2)
        before, places_before = document.project, places()
        dragged("04_corner_zoomed", point(0, 0), point(-9, -4))
        checks["the bottom left corner"] = np.allclose(size(), (125 + 8.8, 33 + 4.4), atol=0.06)
        checks["the nodes stay on the screen"] = np.allclose(places(), places_before, atol=1e-6)
        checks["it waits for the button"] = window.precomputes.phase is PrecomputePhase.MANUAL
        window.undo()
        picture("05_undone")
        checks["undone, all is as before"] = document.project == before
        window.redo()
        window.set_automatic_precompute(True)
        window.player.play()
        checks["waves of the shifted Scene"] = ready()
        window.views.fit_scene()
        picture("06_fitted")
        scale_positions(True)
        width, height = size()
        dragged("07_scaled", point(0, 0), point(width / 4, height / 4))
        scale_positions(False)
        checks["the waves of the scaled Scene"] = ready()
        picture("08_scaled_waves")
        width, height = size()
        dragged("09_limit", point(width, height / 4), point(-20, height / 4))
        checks["it stops at a cell"] = texts["09_limit"].split(":")[0].endswith("(limit)")
        window.undo()
        window.views.show_area((width, height / 2), 2.0)
        dragged("10_long", point(width, 15), point(1500, 15))
        checks["the long one was estimated"] = "Precompute about" in texts["10_long"]
        window.undo()
        window.views.show_area((width, height / 2), 100.0)
        right = point(width, height / 2)
        dragged("11_too_large", right, right + QPointF(700, 0))
        checks["the drag said so"] = "too large to Precompute" in texts["11_too_large"]
        checks["a huge one is refused"] = window.precomputes.phase is PrecomputePhase.REFUSED
        window.undo()
        window.views.fit_scene()
        checks["and back again"] = ready()
        picture("12_back")
        report["status"] = "ok" if all(checks.values()) else "some checks failed"
        for name, passed in checks.items():
            checks[name] = bool(passed)
    finally:
        desk.close()
    return report


def try_display(user_folder: Path, pictures: Path | None) -> dict:
    """The switches, the colormaps and a Probe in the focus, with real waves. Returns the report:
    what was checked, and whether it was so."""
    from gui_mouse import move, pixels, position, press, release
    from PySide6.QtCore import QPointF

    from wave_dojo.app import (
        BuilderItem,
        MarkKind,
        NodeGroup,
        NodePath,
        add_node,
        builder_node,
        colormap_table,
        scene_focal_marks,
    )
    from wave_dojo.model import FieldColormap

    project = EditingDesk.lens_project()
    scene = project.scene
    for item, x, y in (
        (BuilderItem.PROBE, 70e-6, 24e-6),
        (BuilderItem.PROBE, 85e-6, 12e-6),
        (BuilderItem.CONCAVE_MIRROR, 92e-6, 16.5e-6),
        (BuilderItem.POINT_SOURCE, 20e-6, 28e-6),
    ):
        project = add_node(project, builder_node(item, scene, x, y)).project
    desk = EditingDesk(user_folder, copied_calibration(user_folder), project)
    window, document = desk.window, desk.window.document
    view = window.views.field_view
    checks: dict[str, bool] = {}
    report: dict = {"status": "failed", "checks": checks}
    dx = scene.cell_size * 1e6  # [µm]

    def picture(name: str) -> None:
        desk.wait(0.2)
        if pictures is not None:
            pictures.mkdir(parents=True, exist_ok=True)
            window.grab().save(str(pictures / f"{name}.png"))

    def field_of_the_state(simulation) -> tuple:
        """The field [u] of the visible Scene. Runs on the worker's thread."""
        medium = simulation.waves.medium
        margins = [round(-origin / medium.cell_size) for origin in medium.origin]  # [cells]
        sizes = [round(size / medium.cell_size) for size in medium.visible_size]  # [cells]
        part = tuple(
            slice(margin, margin + size) for margin, size in zip(margins, sizes, strict=True)
        )
        return simulation.step_number, simulation.waves.solvers[0].get_state().field[part]

    def every_cell_has_its_colour() -> bool:
        """Between the lines of the grid, each cell in the Field view has the one colour of its own
        value in the solver, as far as there is no glass over it."""
        step_number, field = desk.worker.submit(field_of_the_state).result(timeout=10)
        frame = window.player.last_frame
        if frame.request.step_number != step_number:
            return False
        low, high = frame.images[0].value_range  # [u]
        table = colormap_table(frame.request.views[0].colormap).astype(int)
        cells, image = view.cells_item.cells, pixels(view).astype(int)
        looked_at, area = 0, view.view_box.sceneBoundingRect()  # [px]
        # the ticks of the axes reach into the outermost cells on the left and at the bottom
        for column in range(2, cells.shape[0]):
            for row in range(2, cells.shape[1]):
                if cells.coefficient[column, row] != 1.0 or cells.damping[column, row] != 0.0:
                    continue
                left, bottom = cells.left * 1e6 + column * dx, cells.bottom * 1e6 + row * dx
                corners = [
                    view.view_box.mapViewToScene(QPointF(left + one * dx, bottom + one * dx))
                    for one in (0, 1)
                ]
                if not all(area.contains(corner) for corner in corners):
                    continue  # the view cuts it off
                seen = image[
                    int(corners[1].y()) + 2 : int(corners[0].y()) - 1,
                    int(corners[0].x()) + 2 : int(corners[1].x()) - 1,
                ]
                value = field[round(left / dx), round(bottom / dx)]
                share = np.clip((value - low) / (high - low), 0.0, 1.0)  # [-]
                if np.abs(seen - table[int(share * 256 + 0.5), :3]).max() > 2:
                    return False
                looked_at += 1
        report["cells_compared"] = report.get("cells_compared", 0) + looked_at
        return looked_at > 100

    try:
        window.start()
        desk.wait_until(desk.shows_the_present_scene)
        window.player.pause()
        window.player.seek(round(0.7 * window.result.last_step))
        desk.wait(0.3)
        picture("01_default")
        for colormap in FieldColormap:
            window.change_display(field_colormap=colormap)
            window.document.select(NodePath(NodeGroup.OPTICAL_ELEMENTS, 0))
            picture(f"02_{colormap}")
        window.change_display(field_colormap=FieldColormap.RED_BLACK_BLUE)
        window.document.select(None)
        window.overlays_action.setChecked(False)
        for name, centre, pixels_per_cell in (
            ("inside", (60.0, 16.5), 14.3),
            ("at the rim", (31.0, 19.0), 16.0),
            ("at the Edge", (99.0, 33.0), 12.7),
        ):
            window.views.show_area(centre, dx / pixels_per_cell)
            window.raw_values_action.setChecked(False)
            window.grid_cells_action.setChecked(True)
            picture(f"03_{name}_interpolated")
            view.header.raw_values_button.click()
            picture(f"03_{name}_raw")
            checks[f"cells {name}"] = every_cell_has_its_colour()
        for colormap in FieldColormap:
            window.change_display(field_colormap=colormap)
            window.views.show_area((31.0, 19.0), dx / 16.0)
            picture(f"04_cells_{colormap}")
        window.change_display(field_colormap=FieldColormap.RED_BLACK_BLUE)
        window.grid_cells_action.setChecked(False)
        window.views.show_area((60.0, 16.5), dx / 14.3)
        picture("05_raw_without_cells")
        window.views.fit_scene()
        picture("06_raw_zoomed_out")
        window.raw_values_action.setChecked(False)
        window.overlays_action.setChecked(True)

        # a Probe into the focus of the Lens
        path = NodePath(NodeGroup.PROBES, 0)
        window.document.select(path)
        dots = [
            mark
            for mark in scene_focal_marks(document.project.scene)
            if mark.kind is MarkKind.EXPECTED_FOCUS and mark.x < 90e-6
        ]
        mark = max(dots, key=lambda dot: dot.x)  # the Lens's, behind that of the mirror
        start, goal = position(view, 70e-6, 24e-6), position(view, mark.x, mark.y)
        press(view, start)
        for share in np.linspace(0.1, 1.0, 10):
            move(view, start + (goal + QPointF(3, 2) - start) * share)
            desk.wait(0.03)
        picture("07_probe_before_release")
        window.scope.grab().save(str(pictures / "07_scope.png")) if pictures else None
        checks["the status bar says so"] = "expected focus" in window.statusBar().currentMessage()
        release(view, goal + QPointF(3, 2))
        pose = document.project.scene.probes[0].pose
        checks["the Probe is in the focus"] = np.allclose(
            (pose.x, pose.y), (mark.x, mark.y), rtol=0, atol=1e-12
        )
        window.scope.close()
        window.resize(window.minimumSizeHint())
        desk.wait(0.3)
        report["narrowest"] = [view.width() for view in window.views.views]  # [px]
        picture("08_narrowest")
        for name, passed in checks.items():
            checks[name] = bool(passed)
        report["status"] = "ok" if all(checks.values()) else "some checks failed"
    finally:
        desk.close()
    return report


def take_readme_pictures(user_folder: Path, pictures: Path) -> dict:
    """The editor, a drag from the Builder, both showcases and white light, each with its waves."""
    from gui_mouse import SOURCE_PATH, carry_item, position
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtGui import QPainter
    from PySide6.QtTest import QTest

    from wave_dojo.app import (
        BuilderItem,
        NodeGroup,
        NodePath,
        add_node,
        builder_node,
        new_project,
    )
    from wave_dojo.model.project_json import load_project

    first_element = NodePath(NodeGroup.OPTICAL_ELEMENTS, 0)
    project = new_project(1800)
    middle = project.scene.height / 2  # [m]
    source = builder_node(BuilderItem.LINE_SOURCE, project.scene, 5e-6, middle)
    project = add_node(project, source).project
    desk = EditingDesk(user_folder, copied_calibration(user_folder), project)
    window, view = desk.window, desk.window.views.field_view

    def show(project, path, share: float) -> None:
        """Open a Project, select a node, and go to a share [-] of the run."""
        window.document.open(project)
        window.document.select(path)
        desk.wait_until(desk.shows_the_present_scene)
        window.player.pause()
        window.player.seek(round(share * window.result.last_step))
        desk.wait(0.5)

    def save(name: str) -> None:
        picture = window.grab()
        if window.scope.isVisible():
            painter = QPainter(picture)
            place = window.rect().bottomRight() - QPoint(384, 420)  # [px]
            window.scope.resize(380, 400)
            desk.wait(0.2)
            painter.drawPixmap(place, window.scope.grab())
            painter.end()
        picture.save(str(pictures / f"{name}.png"))

    try:
        window.resize(1600, 900)
        window.start()
        window.activateWindow()
        show(project, SOURCE_PATH, 0.8)
        carry_item(window, BuilderItem.BICONVEX_LENS, view, position(view, 24.8e-6, middle))
        # an item asks Qt what is below the cursor, which may be another program's window
        window.views.dragging.move_to(
            24.8e-6, middle, view.plot_widget.shown_part(), straight=False, exact=False
        )
        desk.wait(0.2)
        save("dragging")
        QTest.keyClick(view.plot_widget, Qt.Key.Key_Escape)
        lens = builder_node(BuilderItem.BICONVEX_LENS, project.scene, 24.8e-6, middle)
        show(add_node(project, lens).project, first_element, 0.8)
        save("editor")
        for name in ("cooke_triplet", "telescope"):
            show(load_project(ROOT / f"examples/{name}.json"), first_element, 0.98)
            save(name)
        behind_the_prism = NodePath(NodeGroup.PROBES, 0)
        show(load_project(ROOT / "examples/white_light.json"), behind_the_prism, 1.0)
        window.scope.title_bar.wavelength_button.setChecked(True)
        desk.wait(0.2)
        save("white_light")
    finally:
        desk.close()
    return {"status": "ok"}


def try_snapping(user_folder: Path, tilt: float, pictures: Path | None) -> dict:
    """Snapping to focal points and positions, used as a user would, on an axis at an angle [°].
    Returns the report: what was checked, and whether it was so."""
    import math

    from gui_mouse import carry_item, drop_item, move, position, press, release
    from PySide6.QtCore import QPointF, Qt

    from wave_dojo.app import (
        BuilderItem,
        MarkKind,
        NodeGroup,
        NodePath,
        lens_system,
        new_project,
        node_at,
        place_node,
        scene_focal_marks,
    )
    from wave_dojo.model import Pose
    from wave_dojo.model.project_json import save_project

    sys.path.insert(0, str(ROOT / "studies"))
    import showcases

    desk = EditingDesk(user_folder, copied_calibration(user_folder), new_project(1800))
    window, document = desk.window, desk.window.document
    view = window.views.field_view
    axis_path = NodePath(NodeGroup.OPTICAL_ELEMENTS, 0)
    first, second = (replace(axis_path, attached_index=index) for index in (0, 1))
    no_key = Qt.KeyboardModifier.NoModifier
    shift, alt = Qt.KeyboardModifier.ShiftModifier, Qt.KeyboardModifier.AltModifier
    checks: dict[str, bool] = {}
    texts: dict[str, str] = {}  # what the status bar said before each release
    numbers: dict[str, float] = {}
    report: dict = {"status": "failed", "checks": checks, "texts": texts, "numbers": numbers}

    def picture(name: str) -> None:
        desk.wait(0.15)
        texts[name] = window.statusBar().currentMessage()
        if pictures is not None:
            pictures.mkdir(parents=True, exist_ok=True)
            window.grab().save(str(pictures / f"{name}.png"))

    def point(along: float, pixels: float = 0.0) -> QPointF:
        """At a distance along the axis [m] and across it [px], in the view [px]."""
        axis = node_at(document.project, axis_path)
        return position(view, *axis.pose.to_scene(along, pixels * view.scale() * 1e-6))

    def drop(name: str, item, *ends: QPointF) -> None:
        carry_item(window, item, view, *ends)
        picture(name)
        drop_item(window, item, view, ends[-1])

    def dragged(name: str, start: QPointF, end: QPointF, keys=no_key) -> None:
        press(view, start, keys)
        move(view, start + (end - start) / 2, keys)
        move(view, end, keys)
        picture(name)
        release(view, end, keys)
        desk.wait(0.05)

    def system(begin: int = 0, end: int | None = None):
        axis = node_at(document.project, axis_path)
        return lens_system(axis, document.project.scene.design_wavelength, begin, end)

    def middle_of(path) -> float:
        """Where an attached element is along the axis [m]."""
        axis = node_at(document.project, axis_path)
        pose = axis.placed_elements()[path.attached_index].pose
        return axis.pose.to_local(pose.x, pose.y)[0]

    def exactly_afocal() -> bool:
        """Whether the focal points of both Lenses meet within 10⁻¹² m."""
        front, rear = system(0, 1), system(1)
        way = rear.front_vertex - rear.distance_before - front.rear_vertex  # [m]
        return abs(way - front.distance_behind) < 1e-12 and system().is_afocal

    try:
        window.start()
        window.activateWindow()
        height = document.project.scene.height  # [m]
        near = position(view, 40e-6, height / 2) + QPointF(0, 4)
        drop("01_new_axis", BuilderItem.OPTICAL_AXIS, near)
        if tilt:
            pose = Pose(5e-6, 0.12 * height, math.radians(tilt))
            document.apply(place_node(document.project, axis_path, pose))

        # A beam expander: nothing but five drags
        drop("02_beam", BuilderItem.GAUSSIAN_BEAM, point(4e-6, 4))
        drop("03_first_lens", BuilderItem.ASPHERIC_LENS, point(12e-6, 4))
        front = system()
        far = front.rear_vertex + front.distance_behind + 38e-6  # [m] 5 µm too far
        drop("04_second_lens_beside", BuilderItem.BICONVEX_LENS, point(far, 3))
        checks["it is no expander yet"] = not system().is_afocal
        document.select(second)
        axis = node_at(document.project, axis_path)
        rear = system(1)
        gap = front.distance_behind + rear.distance_before  # [m]
        numbers["afocal gap [µm]"] = gap * 1e6
        way = gap - axis.entries[1].gap  # [m]
        pixel = view.scale() * 1e-6  # [m]
        start = middle_of(second)  # [m]
        dragged("05_expander", point(start, 30), point(start + way + 4 * pixel, 30))
        checks["dragging makes it exactly afocal"] = exactly_afocal()
        document.select(axis_path)
        checks["the axis says afocal"] = "afocal" in repr(window._derived_values())
        numbers["magnification [-]"] = system().magnification
        desk.wait_until(desk.shows_the_present_scene)
        window.player.pause()
        window.player.seek(window.result.last_step)
        desk.wait(0.5)
        picture("06_waves")
        afocal = document.project.scene
        document.select(second)
        start = middle_of(second)
        dragged("07_away", point(start, 30), point(start + 3e-6, 30))
        dragged("08_back_with_alt", point(start + 3e-6, 30), point(start + 4 * pixel, 30), alt)
        checks["Alt switches it off"] = not exactly_afocal()
        window.undo()
        dragged("09_back_with_shift", point(start + 3e-6, 30), point(start - 4 * pixel, 30), shift)
        checks["and back again"] = exactly_afocal()
        window.undo()
        window.undo()
        checks["every drag was one Edit"] = document.project.scene == afocal
        document.select(first)
        start = middle_of(first)
        dragged("10_the_front_one", point(start, 30), point(start - 2e-6, 30))
        dragged("11_the_front_one_back", point(start - 2e-6, 30), point(start + 4 * pixel, 30))
        checks["the front one can do it as well"] = exactly_afocal()

        # a Point Source at the dot of a Lens, and a Probe with the same x as another node
        document.select(axis_path)
        window.delete_action.trigger()
        drop("12_free_lens", BuilderItem.BICONVEX_LENS, position(view, 50e-6, 0.4 * height))
        dot = next(
            mark
            for mark in scene_focal_marks(document.project.scene)
            if mark.kind is MarkKind.EXPECTED_FOCUS
        )
        at_dot = position(view, dot.x, dot.y)
        drop("13_point_source", BuilderItem.POINT_SOURCE, at_dot + QPointF(4, 3))
        pose = node_at(document.project, document.selection).pose
        checks["the Point Source is at the dot"] = math.dist((pose.x, pose.y), (dot.x, dot.y)) < (
            1e-12
        )
        drop("14_same_x", BuilderItem.CIRCLE, position(view, 50e-6, 0.85 * height) + QPointF(5, 0))
        checks["the circle has the x of the Lens"] = math.isclose(
            node_at(document.project, document.selection).pose.x,
            node_at(document.project, axis_path).pose.x,
            abs_tol=1e-15,
        )

        # the eyepiece of the telescope, with the automatic Precompute off
        telescope = showcases.telescope_project("gaussian", ("straight",), 10)
        axis = node_at(telescope, axis_path)
        entries = list(axis.entries)
        entries[3] = replace(entries[3], gap=310e-6)
        telescope = replace(
            telescope,
            scene=replace(
                telescope.scene, optical_elements=(replace(axis, entries=tuple(entries)),)
            ),
            simulation=replace(telescope.simulation, auto_precompute=False),
        )
        path = user_folder / "telescope.json"
        save_project(telescope, path)
        window.file_menu._open(path)  # without asking about the changes so far
        desk.wait(0.2)
        eyepiece = replace(axis_path, attached_index=3)
        document.select(eyepiece)
        pixel = view.scale() * 1e-6  # [m]
        start = middle_of(eyepiece)
        end = start + 19.72e-6 + 4 * pixel  # [m]
        dragged("15_eyepiece", point(start, 0), point(end, 0), shift)
        numbers["telescope gap [µm]"] = node_at(document.project, axis_path).entries[3].gap * 1e6
        checks["the eyepiece ends at 329.72 µm"] = np.isclose(
            numbers["telescope gap [µm]"], 329.72, atol=0.005
        )
        document.select(axis_path)
        picture("16_telescope")
        checks["the telescope says afocal"] = "afocal" in repr(window._derived_values())
        report["status"] = "ok" if all(checks.values()) else "some checks failed"
        for name, passed in checks.items():
            checks[name] = bool(passed)
    finally:
        desk.close()
    return report


def try_docking(user_folder: Path, pictures: Path | None, play_seconds: float) -> dict:
    """The docking signs and the focal marks on the user's telescope. Returns the report: what was
    checked, and whether it was so."""
    from gui_mouse import move, position, press, release
    from PySide6.QtCore import QPointF, Qt, QTimer
    from test_app_contacts import on_axis, user_telescope

    from wave_dojo.app import NodeGroup, NodePath, lens_system, node_at, replace_node
    from wave_dojo.gui.overlays import REFUSED_COLOUR
    from wave_dojo.model import FieldColormap

    sys.path.insert(0, str(ROOT / "studies"))
    import showcases

    project = user_telescope()
    source = showcases.telescope_sources("gaussian")["straight"]
    source = replace(source, pose=replace(source.pose, x=6e-6))
    project = replace(
        project,
        scene=replace(project.scene, sources=(source,)),
        simulation=replace(project.simulation, duration=1.9e-12, auto_precompute=False),
        display=replace(project.display, gain=1.5),
    )
    desk = EditingDesk(user_folder, copied_calibration(user_folder), project)
    window, document = desk.window, desk.window.document
    view = window.views.field_view
    axis_path = NodePath(NodeGroup.OPTICAL_ELEMENTS, 0)
    wavelength = project.scene.design_wavelength  # [m]
    shift, no_key = Qt.KeyboardModifier.ShiftModifier, Qt.KeyboardModifier.NoModifier
    checks: dict[str, bool] = {}
    texts: dict[str, str] = {}  # what the status bar said before each release
    red: dict[str, bool] = {}  # whether a red sign was drawn before each release
    report: dict = {"status": "failed", "checks": checks, "texts": texts}

    def picture(name: str) -> None:
        desk.wait(0.2)
        texts[name] = window.statusBar().currentMessage()
        if pictures is not None:
            pictures.mkdir(parents=True, exist_ok=True)
            window.grab().save(str(pictures / f"{name}.png"))

    def zoom(x: float, width: float) -> None:
        """Show so much of the Scene [m] around a point of the axis."""
        view.view_box.setXRange((x - width / 2) * 1e6, (x + width / 2) * 1e6, padding=0)
        view.view_box.setYRange(0, 60)
        desk.wait(0.3)

    def dragged(name: str, index: int, way: float, keys=no_key, let_go: bool = False) -> None:
        """Drag a Lens along the axis [m]. It is taken above the axis. Notes whether a red
        sign can be seen."""
        document.select(on_axis(index))
        pose = node_at(document.project, axis_path).placed_elements()[index].pose
        start = position(view, pose.x, pose.y) + QPointF(0, -20)
        end = start + QPointF(way * 1e6 / view.scale(), 0)
        press(view, start, keys)
        move(view, start + QPointF(0, 10), keys)  # far enough for a drag
        move(view, end, keys)
        picture(name)
        red[name] = coloured(REFUSED_COLOUR) > 10
        if let_go:
            release(view, end, keys)
        else:
            window.views.dragging.cancel()
            release(view, end, keys)
        desk.wait(0.05)

    def coloured(colour) -> int:
        """How many pixels of the view have this colour."""
        image = view.plot_widget.grab().toImage()
        image = image.convertToFormat(image.Format.Format_RGB32)
        pixels = np.frombuffer(image.constBits(), np.uint8).reshape(image.height(), -1, 4)
        return int(np.all(pixels[:, :, 2::-1] == colour.toTuple()[:3], axis=2).sum())

    def gap(index: int) -> float:
        return node_at(document.project, axis_path).entries[index].gap  # [m]

    def frames_per_second(seconds: float) -> dict:
        """While the eyepiece is dragged with Shift, a mouse move every 8 ms."""
        window.precomputes.precompute_now()
        desk.wait_until(desk.shows_the_present_scene, 60)
        window.player.seek(round(0.3 * window.result.last_step))
        desk.wait(0.5)
        document.select(on_axis(3))
        pose = node_at(document.project, axis_path).placed_elements()[3].pose
        start = position(view, pose.x, pose.y) + QPointF(0, -20)
        press(view, start, shift)
        moves = 0

        def step() -> None:
            nonlocal moves
            moves += 1
            move(view, start + QPointF(60 * np.sin(moves / 40), 0), shift)

        timer = QTimer()
        timer.setTimerType(Qt.TimerType.PreciseTimer)
        timer.timeout.connect(step)
        timer.start(8)
        window.player.play()
        desk.wait(0.5)
        since = time.perf_counter()
        desk.wait(seconds)
        timer.stop()
        window.player.pause()
        times = [when for when, *_ in desk.shown if since <= when <= since + seconds]  # [s]
        window.views.dragging.cancel()
        release(view, start, shift)
        intervals = np.diff(times) * 1e3  # [ms]
        return {
            "frames per second": len(intervals) / (times[-1] - times[0]),
            "95% of the intervals [ms]": float(np.percentile(intervals, 95)),
            "longest interval [ms]": float(intervals.max()),
            "mouse moves": moves,
        }

    try:
        window.start()
        window.activateWindow()
        picture("00_before_the_waves")
        window.precomputes.precompute_now()
        desk.wait_until(desk.shows_the_present_scene, 110)
        window.player.pause()
        window.player.seek(window.result.last_step)
        desk.wait(0.5)
        for colormap in (FieldColormap.RED_BLACK_BLUE, FieldColormap.RED_WHITE_BLUE):
            view.header.colormap_chosen.emit(colormap)
            document.select(None)
            picture(f"01_nothing_{colormap}")
            document.select(axis_path)
            picture(f"02_axis_{colormap}")
            document.select(on_axis(0))
            picture(f"03_first_lens_{colormap}")
        eyepiece = 0.402e-3  # [m] about its middle
        zoom(eyepiece, 90e-6)
        document.select(axis_path)
        picture("04_axis_zoomed")
        document.select(None)
        picture("05_nothing_zoomed")
        dragged("06_docks", 4, -0.3e-6, shift)
        dragged("07_a_small_gap", 4, 1.2e-6, shift)
        bent = replace(node_at(document.project, on_axis(4)), radius_1=40e-6)
        document.apply(replace_node(document.project, on_axis(4), bent))
        dragged("08_does_not_match", 4, -0.3e-6, shift)
        hollow = replace(bent, radius_1=-55e-6)
        document.apply(replace_node(document.project, on_axis(4), hollow))
        dragged("09_collides", 4, -0.3e-6, shift)
        document.apply(replace_node(document.project, on_axis(4), replace(bent, radius_1=55e-6)))
        window.views.fit_scene()
        desk.wait(0.3)
        dragged("10_docks_whole", 4, -0.3e-6, shift, let_go=True)
        checks["the Gap is exactly 0"] = gap(4) == 0.0
        axis = node_at(document.project, axis_path)
        front, rear = lens_system(axis, wavelength, 0, 3), lens_system(axis, wavelength, 3)
        afocal = front.distance_behind + rear.distance_before  # [m]
        dragged("11_not_yet_aligned", 3, afocal - gap(3) - 8e-6, shift)
        dragged("12_aligned", 3, afocal - gap(3) + 0.8e-6, shift, let_go=True)
        checks["the eyepiece is in focus"] = abs(gap(3) - afocal) < 1e-12
        document.select(axis_path)
        picture("13_axis_whole")
        refused = {"08_does_not_match", "09_collides"}
        checks["red only where it doesn't dock"] = {name for name in red if red[name]} == refused
        # a window that loses the keyboard cancels its drag, so leave it in front
        checks["no drag was interrupted"] = all(texts[name] for name in red)
        checks["it says cemented"] = all(
            "cemented to Lens 4" in texts[name] for name in ("06_docks", "10_docks_whole")
        )
        if play_seconds:
            desk.wait(0.5)
            report["drag"] = frames_per_second(play_seconds)
        report["status"] = "ok" if all(checks.values()) else "some checks failed"
    finally:
        desk.close()
    return report


if __name__ == "__main__":
    main()
