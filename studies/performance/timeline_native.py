"""From an edit to the new waves on screen, with the real EditorWindow, offscreen.
usage: timeline.py PROJECT.json [--repeats N] [--delay SECONDS] [--mode fixed|burst|resize] [--no-preview]"""
import argparse, os, sys, tempfile, time, json
from pathlib import Path
from dataclasses import replace
os.environ["QT_QPA_PLATFORM"] = "offscreen"
import numpy as np, threading
_dog = threading.Timer(90, lambda: (print("WATCHDOG", flush=True), os._exit(3))); _dog.daemon = True; _dog.start()
parser = argparse.ArgumentParser()
parser.add_argument("project"); parser.add_argument("--repeats", type=int, default=6)
parser.add_argument("--delay", type=float, nargs="*", default=[0.5]); parser.add_argument("--mode", default="fixed")
parser.add_argument("--gilfree", type=int, nargs="*", default=[0])
parser.add_argument("--switch", type=float, nargs="*", default=[0.005])
parser.add_argument("--preview", type=int, nargs="*", default=[0])
arguments = parser.parse_args()
import pyqtgraph as pg
from PySide6.QtCore import QEventLoop, Qt, QTimer
from PySide6.QtWidgets import QApplication
from wave_dojo.app import SCENE_PATH, SimulationWorker, shift_node, NodePath, NodeGroup, replace_node
from wave_dojo.app import precompute_controller as pc, simulation as sim_module
from wave_dojo.app.simulation import Simulation
from wave_dojo.gui.editor_window import EditorWindow
from wave_dojo.gui.theme import apply_dark_theme
from wave_dojo.model.project_json import load_project
sys.path.insert(0, str(Path(__file__).parent)); import cuda_solver; TaichiSolver = cuda_solver.CudaSolver
LENS = NodePath(NodeGroup.OPTICAL_ELEMENTS, 0)
clock = time.perf_counter
events = []
def wrap(cls, name, label):
    original = getattr(cls, name)
    def wrapped(*a, **k):
        events.append((clock(), label + ">"))
        try: return original(*a, **k)
        finally: events.append((clock(), label + "<"))
    setattr(cls, name, wrapped)
wrap(Simulation, "precompute", "precompute"); wrap(TaichiSolver, "load_sources", "sources")
wrap(Simulation, "seek", "seek"); wrap(TaichiSolver, "prepare_rendering", "prepare")
app = QApplication(sys.argv[:1]); apply_dark_theme(app); pg.setConfigOptions(antialias=False)
def wait(predicate, timeout=60):
    end = clock() + timeout
    while not predicate():
        if clock() > end: raise TimeoutError
        app.processEvents(QEventLoop.ProcessEventsFlag.WaitForMoreEvents, 50)
def pause(seconds):
    end = clock() + seconds; wait(lambda: clock() >= end)
ticks = []; probe = QTimer(); probe.setTimerType(Qt.TimerType.PreciseTimer); probe.setInterval(2)
probe.timeout.connect(lambda: ticks.append(clock()))
def stall(a, b):
    t = np.array([x for x in ticks if a <= x <= b] or [a]); gaps = np.diff(t); i = int(np.argmax(gaps)) if len(gaps) else 0
    return (float(gaps[i]), float(t[i] - a)) if len(gaps) else (0.0, 0.0)
folder = tempfile.mkdtemp()
worker = SimulationWorker(solver_factory=lambda m: cuda_solver.CudaSolver(m)); worker.ready.result(60)
project = load_project(arguments.project)
window = EditorWindow(worker, Path(folder), project, Path(arguments.project))
player = window.player; window.resize(1800, 1000); window.document.select(SCENE_PATH); window.show(); probe.start()
shown = []  # (time, step, project of the frame, painted?)
show_frame = window.views.show_frame
def record(frame, run=None):
    show_frame(frame, run); shown.append((clock(), frame.request.step_number, None if run is None else run.project))
window.views.show_frame = record
paint_times = []
from wave_dojo.gui.views import FrameItem
_paint = FrameItem.paint
def paint(self, *a): _paint(self, *a); paint_times.append(clock())
FrameItem.paint = paint
def current(entry): return entry[2] is window.document.project
pause(0.3); window.start(); wait(lambda: any(current(e) for e in shown)); pause(1.0)
direction = 1
def move():
    global direction
    direction = -direction
    window.document.apply(shift_node(window.document.project, LENS, direction, 0))
def first(label, since): return next((t for t, l in events if l == label and t >= since), None)
def last(label, since): return next((t for t, l in reversed(events) if l == label and t >= since), None)
def one(edit):
    shown.clear(); events.clear(); paint_times.clear(); ticks.clear()
    pause(0.05); held = player.clock.step_number if player.clock else 0
    held_time = held * player._time_step() if player.clock else None
    t0 = clock(); edit(); applied = clock()
    wait(lambda: any(current(e) for e in shown))
    first_new = next(e for e in shown if current(e))
    wait(lambda: any(t > first_new[0] for t in paint_times), 1); painted = next(t for t in paint_times if t > first_new[0])
    wait(lambda: window.result is not None and player.last_frame is not None)
    final = next(e for e in shown if current(e) and e[0] >= last("precompute<", t0))
    s = stall(t0, final[0] + 0.05)
    target = round(held_time / player._time_step()) if held_time is not None else held
    at_held = next((e[0] for e in shown if current(e) and e[1] == target), final[0])
    ms = lambda t: None if t is None else round(1000 * (t - t0), 1)
    return dict(apply=ms(applied), start=ms(last("precompute>", t0)), stepping=ms(last("sources<", t0)), end=ms(last("precompute<", t0)),
                first=ms(first_new[0]), first_step=first_new[1], painted=ms(painted), final=ms(final[0]), held=ms(at_held), final_step=final[1], stall=round(1000*s[0],1), stall_at=round(1000*s[1],1),
                new_frames=sum(current(e) for e in shown), started=sum(l == "precompute>" for _, l in events))
def summary(rows, label):
    keys = ("apply", "start", "stepping", "end", "first", "painted", "held", "final", "stall", "stall_at")
    print(label, "| median [min..max] ms |", " ".join(f"{k} {np.median([r[k] for r in rows]):.0f} [{min(r[k] for r in rows):.0f}..{max(r[k] for r in rows):.0f}]" for k in keys),
          "| first at step", rows[-1]["first_step"], "of", window.result.last_step, "| new frames", [r["new_frames"] for r in rows], "| starts", [r["started"] for r in rows], flush=True)
def park(fraction):
    player.pause(); player.seek(round(fraction * window.result.last_step)); pause(0.4)
from wave_dojo.solver import taichi_solver
for gil, repeat_preview, switch in [(g, p, w) for g in arguments.gilfree for p in arguments.preview for w in arguments.switch]:
    sys.setswitchinterval(switch)
    taichi_solver.WAIT_WITHOUT_THE_GIL = bool(gil)
    if hasattr(sim_module, "PREVIEWS"): sim_module.PREVIEWS = bool(repeat_preview)
    for delay in arguments.delay:
        pc.EDIT_DELAY = delay; tag = f"switch {switch} gilfree {gil} preview {repeat_preview} delay {delay}"
        if arguments.mode == "fixed":
            for fraction in (0.05, 0.9):
                park(fraction); rows = [one(move) for _ in range(arguments.repeats)]
                summary(rows, f"{tag} playhead {fraction}")
        elif arguments.mode == "burst":
            park(0.9); rows = []
            for _ in range(arguments.repeats):
                burst_direction = -1 if len(rows) % 2 else 1
                def nudge(): window.document.apply(shift_node(window.document.project, LENS, burst_direction, 0))
                def burst():
                    for _ in range(9): nudge(); pause(0.1)
                    nudge()
                a = clock(); r = one(burst); rows.append(r)
                for k in ("start", "stepping", "end", "first", "painted", "held", "final"): r[k] -= r["apply"]
            summary(rows, f"{tag} ten edits 100 ms apart, times from the LAST edit")
        elif arguments.mode == "resize":
            park(0.9)
            for cells in (9.5, 10.5, 9.5, 10.5):
                def resize():
                    p = window.document.project
                    s = replace(p.scene, cell_size=project.scene.cell_size * 10 / cells)
                    window.document.apply(replace_node(p, SCENE_PATH, s, "resolution"))
                print(tag, cells, one(resize), flush=True)
player.start_over(); window.precomputes.close(); worker.close(); sys.stdout.flush(); os._exit(0)
