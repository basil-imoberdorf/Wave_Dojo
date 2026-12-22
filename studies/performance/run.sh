#!/bin/sh
# usage: sh run.sh proto/x.py args : runs a script of the scratchpad under the GPU lock
export PERF_MAIN=1
R=C:/Users/basil/.claude/jobs/d45a75a6/tmp/perf
$R/repo/.venv/Scripts/python.exe $R/gpu_lock.py $R/repo/.venv/Scripts/python.exe "$@"
