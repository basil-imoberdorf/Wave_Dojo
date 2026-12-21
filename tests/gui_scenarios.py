"""The minimal viewer driven by a script, in a fresh process (run by test_gui_viewer.py).

Taichi is bound to the thread that initialized it, and the test session has already initialized
it on its main thread, so the viewer with its worker runs in a process of its own. The result is
printed as JSON on the last line of stdout.

Usage:
    python tests/gui_scenarios.py [--project PATH] [--play-seconds SECONDS] [--screenshot PNG]
                                  [--size WIDTH HEIGHT] [--offscreen]

Arguments:
    --project       Project file to open (str), default examples/plano_convex_lens.json
    --play-seconds  wall-clock time [s] of playback to measure (float), default 3
    --screenshot    save a picture of the window after playback (str, PNG path)
    --size          window size [px] (two int), default 1100 1000
    --offscreen     use Qt's offscreen platform: no window appears

Measures the WP1.10 acceptance criteria:
    - the longest stall of the GUI event loop during the Precompute (a 5 ms timer's late ticks),
    - Frames shown per second during playback at the Project's speed,
    - for random scrubs of the time slider: the time until the Frame of the new step is shown,
      and whether it is identical, bit for bit, to that step rendered directly by the worker.
"""

import argparse
import json
import os
import sys
import time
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
    parser.add_argument("--size", type=int, nargs=2, default=(1100, 1000))
    parser.add_argument("--offscreen", action="store_true")
    arguments = parser.parse_args()
    if arguments.offscreen:
        os.environ["QT_QPA_PLATFORM"] = "offscreen"

    import pyqtgraph as pg
    from PySide6.QtCore import QEventLoop, Qt, QTimer
    from PySide6.QtWidgets import QApplication

    from wave_dojo.app import SimulationWorker, render_frame
    from wave_dojo.gui.viewer import ViewerWindow
    from wave_dojo.model.project_json import load_project

    application = QApplication(sys.argv[:1])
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
        window = ViewerWindow(project, worker, arguments.project.name)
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
        wait_until(lambda: window.frames_shown > 0, 5)
        wait_until(lambda: False, 0.5)  # past the first Frames
        frames_before = window.frames_shown
        paints_before = window.field_view.frame_item.paint_count
        shown_times: list[float] = []
        step_before = window.clock.step_number
        play_start = time.perf_counter()
        counted = window.frames_shown

        def record() -> bool:
            nonlocal counted
            if window.frames_shown != counted:
                counted = window.frames_shown
                shown_times.append(time.perf_counter())
            return time.perf_counter() - play_start >= arguments.play_seconds

        wait_until(record, arguments.play_seconds + 5)
        play_elapsed = time.perf_counter() - play_start  # [s]
        steps_played = window.clock.step_number - step_before
        report["playing"] = window.clock.playing
        report["frame_rate"] = (window.frames_shown - frames_before) / play_elapsed
        report["paint_rate"] = (
            window.field_view.frame_item.paint_count - paints_before
        ) / play_elapsed
        intervals = np.diff(shown_times) if len(shown_times) > 1 else np.array([np.nan])
        report["frame_interval_median"] = float(np.median(intervals))
        report["frame_interval_95th_percentile"] = float(np.percentile(intervals, 95))
        report["frame_interval_max"] = float(np.max(intervals))
        report["playback_speed"] = steps_played / play_elapsed / window._steps_per_period
        report["set_speed"] = window.clock.speed
        report["frame_compute_time"] = window.last_frame.compute_time
        report["frame_size"] = [view.output_size for view in window.last_frame.request.views]
        if arguments.screenshot is not None:
            window.grab().save(str(arguments.screenshot))

        # ---- Scrubbing ----
        window.pause()
        rng = np.random.default_rng(3)
        last_step = window.result.last_step
        targets = [int(step) for step in rng.integers(0, last_step + 1, SCRUB_COUNT)]
        targets[0] = last_step  # the far end, past every Checkpoint
        targets[1] = max(targets[2] - 1, 0)  # a step backward: must load a Checkpoint
        latencies, identical = [], []
        for target in targets:
            scrub_start = time.perf_counter()
            window.time_slider.setValue(target)
            shown = wait_until(
                lambda target=target: (
                    window.last_frame is not None
                    and window.last_frame.request.step_number == target
                ),
                SCRUB_TIMEOUT,
            )
            latencies.append(time.perf_counter() - scrub_start if shown else float("inf"))
            if not shown:
                identical.append(False)
                continue
            frame = window.last_frame
            # the same request computed again by another path: from rest, then seek
            worker.seek(0).result(timeout=10)
            reference = worker.submit(render_frame, frame.request).result(timeout=10)
            identical.append(
                all(
                    np.array_equal(shown_image, reference_image)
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
    print(json.dumps(report))


if __name__ == "__main__":
    main()
