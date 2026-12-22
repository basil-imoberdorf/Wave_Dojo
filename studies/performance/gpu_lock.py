"""Run a command while holding the GPU lock, so that no two measurements overlap.
usage: python gpu_lock.py <command> [args...]    PERF_MAIN=1 goes first in the queue."""
import msvcrt, os, subprocess, sys, time
here = os.path.dirname(os.path.abspath(__file__)); main = os.environ.get("PERF_MAIN") == "1"
waiting = os.path.join(here, "main_waiting")
handle = open(os.path.join(here, "gpu.lock"), "a+")
if main: open(waiting, "w").close()
while True:
    if not main and os.path.exists(waiting) and time.time() - os.path.getmtime(waiting) < 120:
        time.sleep(0.2); continue
    try:
        handle.seek(0); msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1); break
    except OSError:
        time.sleep(0.1)
if main: os.path.exists(waiting) and os.remove(waiting)
env = dict(os.environ); env.setdefault("TI_OFFLINE_CACHE_FILE_PATH", os.path.join(here, "ti_cache"))
env["PYTHONIOENCODING"] = "utf-8"; env["TI_LOG_LEVEL"] = "warn"
sys.exit(subprocess.call(sys.argv[1:], env=env))
