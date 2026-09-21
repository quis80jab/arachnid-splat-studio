#!/usr/bin/env python3
"""Run one bounded command, recording argv, cwd, status, timing, stdout and stderr."""
import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
name, *argv = sys.argv[1:]
cwd = os.environ.get("PROBE_CWD", str(ROOT))
env = dict(os.environ, TMPDIR=str(ROOT / "tmp"), PYTHONDONTWRITEBYTECODE="1",
           PIP_CACHE_DIR=str(ROOT / "cache/pip"), PIP_DISABLE_PIP_VERSION_CHECK="1",
           CLANG_MODULE_CACHE_PATH=str(ROOT / "cache/clang"),
           SWIFT_MODULECACHE_PATH=str(ROOT / "cache/swift"),
           OMP_NUM_THREADS="2", CMAKE_BUILD_PARALLEL_LEVEL="2", MAKEFLAGS="-j2")
start = time.monotonic()
try:
    p = subprocess.run(argv, cwd=cwd, env=env, capture_output=True, text=True, timeout=90)
    output, status = p.stdout + p.stderr, p.returncode
except subprocess.TimeoutExpired as e:
    output = str(e.stdout) + str(e.stderr) + "\nTIMEOUT (90 seconds)\n"
    status = 124
record = {"name": name, "utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
          "argv": argv, "cwd": cwd, "exit_code": status,
          "elapsed_seconds": time.monotonic() - start, "log": "logs/" + name + ".log"}
(ROOT / record["log"]).write_text(output)
with (ROOT / "commands.jsonl").open("a") as f:
    f.write(json.dumps(record) + "\n")
print(json.dumps(record))
print(output[-12000:])
sys.exit(status)
