"""Reproduce both negative upstream results and restricted positive controls.
Exit 0 means these findings reproduced, not that CUDAM translation works.
"""
from pathlib import Path
import json
import os
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
python = str(ROOT / ".venv39/bin/python")
pin = (ROOT / "PINNED_COMMIT").read_text().strip()
assert subprocess.check_output(["git", "-C", "source", "rev-parse", "HEAD"], text=True).strip() == pin
assert not subprocess.check_output(["git", "-C", "source", "status", "--porcelain"], text=True).strip(), "Source clone must stay pristine"
run_id = "repro_" + time.strftime("%Y%m%d_%H%M%S")
records = []

def run(label, args, expected=0, contains=None):
    name = run_id + "_" + label
    p = subprocess.run([python, "harness/run_logged.py", name] + args, capture_output=True, text=True)
    log = ROOT / "logs" / (name + ".log")
    output = log.read_text()
    if p.returncode != expected or (contains is not None and contains not in output):
        print(p.stdout, p.stderr)
        raise RuntimeError("Unexpected result: " + label)
    records.append({"name": label, "exit_code": p.returncode, "expected_exit_code": expected, "log": str(log.relative_to(ROOT))})
    print(label + ": reproduced (exit " + str(p.returncode) + ")", flush=True)
    return output

run("stock_install", [python, "-m", "pip", "install", "--no-deps", "--no-build-isolation", "./source"], 1, "No .egg-info directory")
run("stock_cli", [python, "-m", "source.cli.cli", "translate", "inputs/vector_depth.cu", "generated/stock", "--optimize", "0"], 1, "No module named 'core'")
run("stock_example", [python, "-S", "source/examples/simple_vector_add/vector_add.py"], 1, "No module named 'CUDAM'")
run("repair_import_limit", [python, "harness/import_probe.py", "repaired", "CUDAM.parser.cuda_parser", "CUDAM", "CUDAM.parser"], 1, "cannot import name 'CUDANode'")
run("repaired_install", [python, "-m", "pip", "install", "--no-deps", "--no-build-isolation", "./repaired"], 0)
run("installed_cli_limit", [str(ROOT / ".venv39/bin/cuda_to_metal_mps"), "translate", "inputs/vector_depth.cu", "generated/repaired", "--optimize", "0"], 1, "No module named 'core'")
run("clang_control", [python, "harness/clang_syntax_control.py"], 0, "syntax_control_pass")
run("extract", [python, "harness/extract_helpers.py"])
run("build", ["xcrun", "clang++", "-std=c++17", "-fobjc-arc", "-O1", "-framework", "Foundation", "-framework", "Metal", "harness/metal_probe.mm", "-o", "build/metal_probe"])
raw = run("upstream_gpu", ["build/metal_probe", "generated/upstream_probe.metal", "warp"], 10, "numerical_fail")
rows = [json.loads(x) for x in raw.splitlines()]
assert sum(sum(r.get("mismatches", {}).values()) for r in rows) == 2634
assert sum(r.get("checked_outputs", 0) for r in rows) == 3996
run("unqualified_gpu", ["build/metal_probe", "generated/upstream_unqualified_probe.metal", "warp"], 5, "ambiguous")
raw = run("candidate_gpu", ["build/metal_probe", "generated/candidate_fixed_probe.metal", "warp"], 0, "numerical_pass")
rows = [json.loads(x) for x in raw.splitlines()]
assert sum(r.get("checked_outputs", 0) for r in rows) == 3996
assert sum(r.get("status") == "numerical_pass" for r in rows) == 9
assert all(r.get("guard_ok", True) for r in rows)
raw = run("vector_control", ["build/metal_probe", "generated/handwritten_vector_control.metal", "vector"], 0, "numerical_pass")
rows = [json.loads(x) for x in raw.splitlines()]
assert sum(r.get("count", 0) for r in rows) == 1506
assert sum(r.get("status") == "numerical_pass" for r in rows) == 7
run("semantic_patches", [python, "harness/make_semantic_patches.py"])
for patch in ("import-repair.patch", "packaging-only.patch", "reject-unsafe-warp.patch", "restricted-helpers-candidate.patch"):
    run("patch_check_" + patch, ["git", "-C", "source", "apply", "--check", "../patches/" + patch])
result = {"status": "findings_reproduced", "cudam_end_to_end_translation_pass": False,
          "run_id": run_id, "records": records}
(ROOT / "reproduction.json").write_text(json.dumps(result, indent=2) + "\n")
print("All recorded findings reproduced. CUDAM end-to-end translation remains blocked.")
