import os, sys
os.chdir("C:/Users/basil/.claude/jobs/d45a75a6/tmp/perf/repo")
sys.path.insert(0, "C:/Users/basil/.claude/jobs/d45a75a6/tmp/perf/proto"); sys.path.insert(0, "tests")
import pytest
sys.exit(pytest.main(["-p", "native_plugin", "--no-header", "-m", "not performance", *[a for a in sys.argv[1:] if a != "-x"]]))
