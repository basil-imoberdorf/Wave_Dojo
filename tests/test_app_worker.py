"""SimulationWorker (SPEC §4, WP1.8): all GPU work on one dedicated thread, jobs through futures,
cancelling, and a clean shutdown.

It runs in a fresh process (``app_scenarios.py worker``), because this test session has already
started the GPU, and the worker has to do that by itself.
"""

import json
import subprocess
import sys
from pathlib import Path

SCENARIOS = Path(__file__).with_name("app_scenarios.py")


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
