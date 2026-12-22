R=C:/Users/basil/.claude/jobs/d45a75a6/tmp/perf
P=$R/repo_app/.venv/Scripts/python.exe
$P $R/gpu_lock.py $P "$@" 2>&1 | grep -v "Warning\|dtype is\|^\[Taichi\]\|TI_LOG"
