"""The editor window driven by a script, in a fresh process (run by test_gui_viewer.py).

Taichi is bound to the thread that initialized it, and the test session has already initialized
it on its main thread, so the window with its worker runs in a process of its own. The result is
printed as JSON on the last line of stdout. The settings and recovery copies go to a temporary
folder.

Usage:
    python tests/gui_scenarios.py [--project PATH] [--play-seconds SECONDS] [--screenshot PNG]
                                  [--size WIDTH HEIGHT] [--scale-mode MODE] [--offscreen]
    python tests/gui_scenarios.py --application [--offscreen]

Arguments:
    --project       Project file to open (str), default examples/plano_convex_lens.json
    --play-seconds  wall-clock time [s] of playback to measure (float), default 3
    --screenshot    save a picture of the window after playback (str, PNG path)
    --size          window size [px] (two int), default 1800 1000
    --scale-mode    fixed or auto (str), for both views, default: what the Project file says
    --offscreen     use Qt's offscreen platform: no window appears
    --application   run the application itself instead of measuring (see below)

Measures the acceptance criteria of WP1.10, which WP2.2 keeps:
    - the longest stall of the GUI event loop during the Precompute (a 5 ms timer's late ticks),
    - Frames shown per second during playback at the Project's speed,
    - whether the colour bars always show the value range of the Frame on screen (WP2.3),
    - for random scrubs of the time slider: the time until the Frame of the new step is shown,
      and whether it is identical, bit for bit, to that step rendered directly by the worker.

``--application`` calls the command line's ``main`` without a file. In the running application it
opens every example (the next one always during a Precompute), lets it play, clicks on the time
slider at 25%, 50% and 75% while playing and paused, and quits.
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
    parser.add_argument("--scale-mode", choices=("fixed", "auto"), default=None)
    parser.add_argument("--offscreen", action="store_true")
    parser.add_argument("--application", action="store_true")
    arguments = parser.parse_args()
    if arguments.offscreen:
        os.environ["QT_QPA_PLATFORM"] = "offscreen"
    with tempfile.TemporaryDirectory() as folder:
        report = (
            run_application(Path(folder))
            if arguments.application
            else measure(arguments, Path(folder))
        )
    print(json.dumps(report))


def measure(arguments: argparse.Namespace, user_folder: Path) -> dict:
    """Open one Project and measure it. Returns the report."""
    import pyqtgraph as pg
    from PySide6.QtCore import QEventLoop, Qt, QTimer
    from PySide6.QtWidgets import QApplication

    from wave_dojo.app import SimulationWorker, render_frame, steps_per_period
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
        worker.ready.result(timeout=60)  # Taichi up before the window shows (WP1.8 notes)
        project = load_project(arguments.project)
        if arguments.scale_mode is not None:
            display = replace(project.display, scale_mode=ScaleMode(arguments.scale_mode))
            project = replace(project, display=display)
        window = EditorWindow(worker, user_folder, project, arguments.project)
        player = window.player
        window.resize(*arguments.size)
        window.show()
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
        if arguments.screenshot is not None:
            window.grab().save(str(arguments.screenshot))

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


if __name__ == "__main__":
    main()
