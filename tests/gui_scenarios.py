"""The editor window driven by a script, in a fresh process (run by test_gui_viewer.py).

The window with its worker runs in a process of its own, as the application does, so nothing that
the test session has loaded already hides how long its start takes. The result is printed as JSON
on the last line of stdout. The settings and recovery copies go to a temporary folder.

Usage:
    python tests/gui_scenarios.py [--project PATH] [--play-seconds SECONDS] [--screenshot PNG]
                                  [--size WIDTH HEIGHT] [--fullscreen] [--scale-mode MODE]
                                  [--drag INTERVAL [--reshape SIZE]] [--offscreen]
    python tests/gui_scenarios.py --application [--offscreen]
    python tests/gui_scenarios.py --edits [--offscreen]
    python tests/gui_scenarios.py --new-machine [--offscreen]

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
                    clear_aperture, up to its limits and back
    --offscreen     use Qt's offscreen platform: no window appears
    --application   run the application itself instead of measuring (see below)
    --edits         edit during and after Precomputes instead (see below)
    --new-machine   start without a machine calibration instead (see below)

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
the document's. The machine calibration is a copy, so the user's own is only read.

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
    parser.add_argument("--offscreen", action="store_true")
    parser.add_argument("--application", action="store_true")
    parser.add_argument("--edits", action="store_true")
    parser.add_argument("--new-machine", action="store_true")
    arguments = parser.parse_args()
    if arguments.offscreen:
        os.environ["QT_QPA_PLATFORM"] = "offscreen"
    with tempfile.TemporaryDirectory() as folder:
        if arguments.application:
            report = run_application(Path(folder))
        elif arguments.edits:
            report = run_edits(Path(folder))
        elif arguments.new_machine:
            report = start_on_a_new_machine(Path(folder))
        else:
            report = measure(arguments, Path(folder))
    print(json.dumps(report))


def start_drag(window, interval: int, size: str | None):
    """Drag the first Optical Element in a circle about its place, across the Scene's centre line,
    or its handle for a size, such as "radius_1", with a mouse move every interval [ms]. Returns a
    function that cancels the drag and says how many moves there were."""
    from gui_mouse import LENS_PATH, move, position, press, release, settle
    from PySide6.QtCore import QPointF, Qt, QTimer

    from wave_dojo.app import handles

    view = window.views.field_view
    window.document.select(LENS_PATH)
    settle()
    pose = window.document.project.scene.optical_elements[0].pose
    start, radius = position(view, pose.x, pose.y), 120  # [px]
    if size is not None:
        viewport = view.plot_widget._viewport()[0]
        _, shapes = handles(
            window.document.project, LENS_PATH, viewport.rectangle(0.0), viewport.pixel_size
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

    from wave_dojo.app import SCENE_PATH, SimulationWorker, render_frame, steps_per_period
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
        window = EditorWindow(worker, user_folder, project, arguments.project)
        player = window.player
        window.resize(*arguments.size)
        window.document.select(SCENE_PATH)  # fills the Properties panel (WP2.5)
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
            stop_drag = start_drag(window, arguments.drag, arguments.reshape)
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
    """A window on the real worker, a script's hands on it, and a witness at every paint."""

    def __init__(self, user_folder: Path, calibration_path: Path) -> None:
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
        self.window = EditorWindow(self.worker, user_folder, self.lens_project())
        self.window.resize(1800, 1000)
        self.window.show()
        self.started: list[tuple[float, object]] = []  # (time [s], Project) of each Precompute
        self.origins: dict[int, object] = {}  # id of an image's pixels → its Project
        self.kept: list = []  # keeps those pixels alive, so that no id is used twice
        self.paints = {"in colour": 0, "greyed out": 0}
        self.false_pictures: list[str] = []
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

        worker, window = self.worker, self.window
        projects_of: dict[int, object] = {}  # id of a PrecomputeResult → its Project
        results = []
        start_precompute, submit = worker.start_precompute, worker.submit

        def watched_start(project, progress=None):
            self.started.append((time.perf_counter(), project))
            job = start_precompute(project, progress)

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

            def watched_paint(painter, *arguments, item=item, paint=paint):
                if not item.is_empty:
                    origin = self.origins[id(item._buffer)]
                    document = window.document.project
                    if item.is_outdated:
                        self.paints["greyed out"] += 1
                    else:
                        self.paints["in colour"] += 1
                        if simulation_inputs(origin) != simulation_inputs(document):
                            self.false_pictures.append(window.status_label.text())
                paint(painter, *arguments)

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
        """A Frame of the present run is on screen, in colour."""
        return self.window.player.last_frame is not None and not any(
            view.frame_item.is_outdated for view in self.window.views.views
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
    from wave_dojo.app import default_calibration_path
    from wave_dojo.app.precompute_controller import PrecomputePhase
    from wave_dojo.model.sources import period
    from wave_dojo.solver import stable_time_step

    calibration_path = user_folder / "calibration.json"
    if default_calibration_path().exists():
        calibration_path.write_bytes(default_calibration_path().read_bytes())
    desk = EditingDesk(user_folder, calibration_path)
    window, player, document = desk.window, desk.window.player, desk.window.document
    controller, bar = window.precomputes, window.precompute_bar
    report: dict = {"status": "failed"}
    try:
        window.start()
        desk.wait_until(desk.shows_the_present_scene)
        report["plays_after_open"] = player.playing
        solver_class = desk.worker.submit(lambda simulation: type(simulation.solver)).result(30)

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

        # ---- ten edits 0.1 s apart ----
        count = len(desk.started)
        for _ in range(10):
            desk.wait(0.1)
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
        desk.wait(0.2)
        document.undo()
        report["undo_brings_the_run_back"] = player.run is run and desk.shows_the_present_scene()
        desk.wait(0.8)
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
        report["false_pictures"] = desk.false_pictures
        report["precomputes"] = len(desk.started)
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


if __name__ == "__main__":
    main()
