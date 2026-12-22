#!/bin/sh
R=C:/Users/basil/.claude/jobs/d45a75a6/tmp/perf
$R/repo_taichi/.venv/Scripts/python.exe $R/gpu_lock.py $R/repo_taichi/.venv/Scripts/python.exe "$@" 2>&1 | grep -v "SyntaxWarning\|dtype is float\|TI_LOG_LEVEL\|Taichi\] "
