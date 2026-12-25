"""SimulationWorker (SPEC §4, WP1.8): all GPU work on one dedicated thread, jobs through futures,
cancelling, and a clean shutdown.

It runs in a fresh process (``app_scenarios.py worker``), because this test session has already
started the GPU, and the worker has to do that by itself. When it measures the machine again is
tested here, with a Simulation that takes as long as the test says.
"""

import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
from gui_fakes import FAKE_CALIBRATION

from wave_dojo.app import SimulationWorker, estimate_precompute
from wave_dojo.app import worker as worker_module
from wave_dojo.model.project_json import load_project

SCENARIOS = Path(__file__).with_name("app_scenarios.py")
PROJECT = load_project(Path(__file__).parents[1] / "examples/plano_convex_lens_2048.json")
SLOW = replace(FAKE_CALIBRATION, tile_time=1.5 * FAKE_CALIBRATION.tile_time)  # on a busy GPU


def test_the_worker_runs_precomputes_seeks_and_cancels_on_its_own_thread():
    completed = subprocess.run(
        [sys.executable, str(SCENARIOS), "worker"], capture_output=True, text=True, timeout=300
    )
    assert completed.returncode == 0, completed.stderr
    report = json.loads(completed.stdout.strip().splitlines()[-1])
    assert report["status"] == "ok"
    assert report["cancel_latency"] < 0.2
    assert "CUDA_ERROR" not in completed.stderr, completed.stderr
    print(
        f"cancel latency {report['cancel_latency'] * 1e3:.0f} ms, longest main-thread stall "
        f"{report['longest_main_thread_stall'] * 1e3:.0f} ms"
    )


class TimedSimulation:
    """Computes nothing, and says that it took ``share`` [-] of the time estimated."""

    memory_limit = 4 * 2**30  # [byte]

    def __init__(self, calibration):
        self.calibration = calibration
        self.share = 1.0
        self.completed = True

    def precompute(self, project, cancel, progress, previews):
        estimate = estimate_precompute(project, self.calibration, self.memory_limit)
        return SimpleNamespace(
            estimate=estimate,
            completed=self.completed,
            elapsed_time=self.share * estimate.precompute_time,
        )

    def close(self):
        pass


@pytest.fixture
def timed_worker(tmp_path, monkeypatch):
    """A worker without a GPU that has loaded the calibration SLOW from its cache, and that
    measures FAKE_CALIBRATION."""

    def start(self):
        self._simulation = TimedSimulation(SLOW)

    monkeypatch.setattr(SimulationWorker, "_start", start)
    monkeypatch.setattr(worker_module, "measure_machine", lambda *_: FAKE_CALIBRATION)
    path = tmp_path / "calibration.json"
    path.write_text("cached", encoding="utf-8")
    with SimulationWorker(path) as worker:
        worker.ready.result(10)
        yield worker, worker._simulation, path


def test_a_calibration_measured_on_a_busy_gpu_is_measured_again(timed_worker):
    """A Precompute in 0.67 of the estimated time shows that it is wrong. The next one measures
    the machine first, or the next start, as the cache is gone, too."""
    worker, simulation, path = timed_worker
    simulation.share = 0.67
    assert worker.start_precompute(PROJECT).result(10).completed
    assert worker.calibration is None and not path.exists()
    simulation.share = 1.0
    worker.start_precompute(PROJECT).result(10)
    assert worker.calibration == FAKE_CALIBRATION and path.exists()


def test_a_calibration_is_dropped_only_once_per_start(timed_worker):
    """If the GPU is busy now and then, measuring again after every quick run would only disturb."""
    worker, simulation, path = timed_worker
    simulation.share = 0.67
    for _ in range(3):
        worker.start_precompute(PROJECT).result(10)
    assert worker.calibration == FAKE_CALIBRATION and path.exists()


@pytest.mark.parametrize(("share", "completed"), [(1.0, True), (5.0, True), (0.1, False)])
def test_a_slow_or_cancelled_precompute_says_nothing_about_the_calibration(
    timed_worker, share, completed
):
    worker, simulation, path = timed_worker
    simulation.share, simulation.completed = share, completed
    worker.start_precompute(PROJECT).result(10)
    assert worker.calibration == SLOW and path.exists()
