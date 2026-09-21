"""Build the final evidence index from retained numerical logs."""
import datetime
import hashlib
import json
from pathlib import Path
import shlex
import subprocess

ROOT = Path(__file__).resolve().parents[1]
def rows(name):
    return [json.loads(x) for x in (ROOT / "logs" / name).read_text().splitlines() if x.startswith("{")]
upstream = rows("final_gpu_upstream.log")
candidate = rows("final_gpu_candidate.log")
vector = rows("final_gpu_vector.log")
assert sum(sum(r.get("mismatches", {}).values()) for r in upstream) == 2634
assert sum(r.get("checked_outputs", 0) for r in candidate) == 3996
assert sum(r.get("status") == "numerical_pass" for r in candidate) == 9
assert sum(r.get("count", 0) for r in vector) == 1506
pin = (ROOT / "PINNED_COMMIT").read_text().strip()
commands = [json.loads(x) for x in (ROOT / "commands.jsonl").read_text().splitlines()]
repro = json.loads((ROOT / "reproduction.json").read_text())
assert repro["status"] == "findings_reproduced"
source_clean = not subprocess.check_output(["git", "-C", str(ROOT / "source"), "status", "--porcelain"], text=True).strip()
unsupported = [
    "Stock or import-repaired CUDA source-to-Metal translation: blocked before parsing by missing/inconsistent AST classes",
    "Running CUDA source, binaries, frameworks, neural networks, depth models or LichtFeld through CUDAM",
    "Warp masks and all _sync intrinsics; stock function mapper leaves tested _sync names untranslated",
    "Divergent control flow, inactive/partial SIMD groups, non-32 lane hardware, custom shuffle widths",
    "Out-of-range source lanes in shuffle_up/down (excluded from comparisons), non-uint32 shuffle values",
    "FP64, CUDA libraries, atomics, memory ordering, CUDA device reference parity and performance claims",
]
report = {
    "schema_version": 1, "experiment": "CUDAM isolated on-device execution probe",
    "completed_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    "started_utc": "2026-09-12T00:43:08+00:00", "local_date": "2026-09-11",
    "upstream": {"url": "https://github.com/MEHDI342/CUDAM", "commit": pin, "source_clone_pristine": source_clean,
                 "snapshot": "source-8ca0c3b.tar.gz"},
    "device": upstream[0], "toolchain_log": "logs/toolchain.txt",
    "overall_status": "stock_translation_blocked; upstream_warp_numerical_failure_confirmed; restricted_component_repair_passes",
    "cudam_end_to_end_translation_pass": False, "stock_generated_vector_kernel": None,
    "stock": {"install": "failed: no .egg-info directory", "cli": "failed: no module named core",
              "example": "failed: no module named CUDAM", "input": "inputs/vector_depth.cu",
              "logs": ["logs/stock_install.log", "logs/stock_cli.log", "logs/stock_example.log"]},
    "minimal_repairs": {"packaging": {"status": "local wheel build/install passed; installed CLI still fails import",
                                      "patch": "patches/packaging-only.patch", "log": "logs/repaired_packaging.log"},
                        "imports": {"status": "corrected three local import errors; absent CUDANode/CUDAKernel remains",
                                    "patch": "patches/import-repair.patch", "log": "logs/repaired_parser_deeper.log"}},
    "numerics": {
        "upstream_helpers": {"code_origin": "exact literal from upstream _generate_simd_utilities; handwritten caller uses :: qualification",
                             "cases": 9, "checked_outputs": 3996, "mismatches": 2634, "pass": False,
                             "log": "logs/final_gpu_upstream.log", "details": upstream[1:]},
        "upstream_unqualified": {"status": "Metal compile failed: ambiguous simd_ballot/all/any calls",
                                 "log": "logs/final_gpu_unqualified.log"},
        "candidate_helpers": {"code_origin": "handwritten restricted helper correction, saved as an upstream patch; not source translation",
                              "cases": 9, "checked_outputs": 3996, "mismatches": 0, "pass_within_test_scope": True,
                              "patch": "patches/restricted-helpers-candidate.patch", "log": "logs/final_gpu_candidate.log", "details": candidate[1:]},
        "vector_control": {"code_origin": "handwritten Metal control and Objective-C++ harness, NOT CUDAM-generated",
                           "lengths": [1,31,32,33,127,257,1025], "checked_elements": 1506, "mismatches": 0,
                           "max_abs_error": 0, "guard_elements_per_case": 16, "pass": True,
                           "log": "logs/final_gpu_vector.log", "details": vector[1:]}},
    "conservative_patch": {"path": "patches/reject-unsafe-warp.patch", "status": "16 isolated mapper rejection cases passed",
                           "log": "logs/final_semantic_patches.log", "scope": "isolated methods; full package cannot import"},
    "syntax_control": {"status": "libclang 18.1.1 parsed original CUDA fixture with zero diagnostics using handwritten CUDA declarations",
                       "log": "logs/clang_syntax_control.log", "cudam_parser_used": False},
    "unsupported_or_unverified": unsupported,
    "reproduction": {"command": "./reproduce.sh", "bootstrap": "./bootstrap.sh", "status": repro["status"],
                     "log": "logs/full_reproduction.log", "record": "reproduction.json"},
    "isolation": {"owned_root": str(ROOT), "production_app_edited": False, "lichtfeld_edited": False,
                  "global_installs_or_settings_changes": False, "private_data_uploaded": False, "model_weights_downloaded": False,
                  "build": "one Objective-C++ translation unit; MAKEFLAGS=-j2 and CMAKE_BUILD_PARALLEL_LEVEL=2 in command wrapper"},
    "commands_record": "commands.jsonl", "generated_source_provenance": "generated/provenance.json",
}
(ROOT / "results.json").write_text(json.dumps(report, indent=2) + "\n")
readable = ["# Initial setup (before structured runner existed)",
            "git clone --depth 1 https://github.com/MEHDI342/CUDAM source",
            "python3 -m venv .venv  # failed ensurepip; logs/venv.log",
            "uv --cache-dir cache/uv pip install --python .venv/bin/python --only-binary=:all: pip==25.2 setuptools==80.9.0 wheel==0.45.1 libclang==18.1.1  # failed interpreter mac_ver probe",
            "/opt/homebrew/bin/python3.12 -m venv .venv312  # failed ensurepip; logs/venv312.log",
            "TMPDIR=$PWD/tmp /usr/bin/python3 -m venv .venv39",
            ".venv39/bin/python -m pip install --cache-dir cache/pip --only-binary=:all: setuptools==80.9.0 wheel==0.45.1 libclang==18.1.1",
            "git clone --shared --no-hardlinks source repaired",
            "# Recorded probe commands; execution working directory is experiment root unless specified"]
for c in commands:
    readable.extend(["# " + c["name"] + " ; exit=" + str(c["exit_code"]) + " ; " + c["log"], shlex.join(c["argv"])])
(ROOT / "commands.txt").write_text("\n".join(readable) + "\n")
paths = [p for folder in ["inputs", "harness", "generated", "patches", "logs"] for p in (ROOT / folder).rglob("*") if p.is_file()]
paths += [ROOT / x for x in ["PINNED_COMMIT", "source-8ca0c3b.tar.gz", "results.json", "reproduction.json", "bootstrap.sh", "reproduce.sh", "requirements-repro.txt", "build/metal_probe"]]
manifest = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(paths)}
(ROOT / "sha256-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
print(json.dumps({"status": report["overall_status"], "source_clean": source_clean, "artifacts_hashed": len(manifest)}, indent=2))
