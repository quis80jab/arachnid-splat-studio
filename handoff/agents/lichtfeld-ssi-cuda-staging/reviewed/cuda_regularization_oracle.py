#!/usr/bin/env python3
"""Bounded actual pinned regularization CUDA oracle; never full application parity.

python3 -B tools/training_parity/cuda_regularization_oracle.py --run
Without --run, only prepare/authenticate in memory. Reuses the immutable prior
NVRTC/driver scaffold and wheel metadata, copying verified cached archives to a
new isolated remote TEMP directory. No installs, services or old-output writes.
Each run writes a NEW evidence/cuda-regularization-<UTC> directory. The C++ header
is emitted only after actual repeated CUDA output passes independent CPU checks.
"""
import argparse
import base64
import datetime
import inspect
import json
import math
from pathlib import Path
import struct
import subprocess
import sys
import textwrap

sys.dont_write_bytecode = True
import cuda_runtime_oracle as previous
from freeze import PIN, ROOT, git, sha
from prepare_oracle import WARP, function_excerpt
from probe_reference import SSH_OPTIONS, configured_aliases

HERE = Path(__file__).resolve().parent
REG = "src/training/kernels/regularization.cu"
WRAPPER = "src/training/losses/regularization.cpp"
HEADER = ROOT / "tests/mac_regularization_cuda_fixture.hpp"


def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def float_bytes(values):
    return struct.pack("<" + "f" * len(values), *values)


def prepare_source():
    raw = {p: git("show", PIN + ":" + p) for p in (REG, WARP, WRAPPER, "src/training/CMakeLists.txt")}
    excerpts = []

    def take(path, token, start):
        body, first, last = function_excerpt(raw[path].decode(), token, start)
        excerpts.append({"path": path, "symbol": token.rstrip("("), "start_line": first,
                         "end_line": last, "excerpt_sha256": sha(body.encode()),
                         "source_sha256": sha(raw[path])})
        return body

    preamble = ("// SPDX-License-Identifier: GPL-3.0-or-later\n"
                "// Exact pinned kernel bodies; NVRTC supplies CUDA intrinsics and size_t.\n"
                "static_assert(sizeof(size_t) == 8);\n")
    parts = [preamble, "namespace lfs::core::warp_ops {",
             take(WARP, "warp_reduce_sum(", "template <typename T>"),
             take(WARP, "block_reduce_sum(", "template <typename T>"), "}",
             "namespace lfs::training::kernels {"]
    symbols = {}
    for kind in ("scale", "opacity"):
        for key, symbol in ((kind, "fused_" + kind + "_regularization_kernel"),
                            (kind + "_reduce", "final_" + kind + "_reduce_kernel")):
            parts.append(take(REG, symbol + "(", "__global__"))
            symbols[key] = "&lfs::training::kernels::" + symbol
    parts.append("}")
    source = "\n\n".join(parts) + "\n"
    return {"text": source, "sha256": sha(source.encode()), "pinned_ref": PIN,
            "symbols": symbols, "excerpts": excerpts,
            "sources": [{"path": p, "sha256": sha(b), "git_blob": git("rev-parse", PIN + ":" + p).decode().strip()}
                        for p, b in raw.items()],
            "preamble_sha256": sha(preamble.encode()),
            "upstream_fast_math_lines": [{"line": i, "text": line} for i, line in
                                          enumerate(raw["src/training/CMakeLists.txt"].decode().splitlines(), 1)
                                          if "use_fast_math" in line],
            "adaptation": "Verbatim four kernels and two warp/block sum helpers; namespace/preamble assembly only. Host launch geometry and wrapper zero/skip semantics reproduced in harness; original Tensor wrappers are NOT executed."}


def fixture_inputs():
    def case(name, n, ws=.03125, wo=.0625, loss_only=False, passes=1):
        # Distinct dyadic vectors preserve input bits across Python/C++/CUDA.
        return {"name": name, "n": n, "scale_weight": f32(ws), "opacity_weight": f32(wo),
                "loss_only": loss_only, "passes": passes,
                "raw_scale": [f32(((i * 17) % 67 - 33) / 16) for i in range(3 * n)],
                "raw_opacity": [f32(((i * 19) % 47 - 23) / 8) for i in range(n)],
                "initial_grad_scale": [f32((1 if i % 2 else -1) * (i % 13 + 1) / 16384) for i in range(3 * n)],
                "initial_grad_opacity": [f32((1 if i % 3 else -1) * (i % 11 + 1) / 32768) for i in range(n)]}
    cases = [case("additive_n" + str(n), n) for n in (1, 257, 513)]
    cases += [case("additive_twice_n257", 257, passes=2),
              case("loss_only_n513", 513, loss_only=True),
              case("disabled_both_n257", 257, ws=0, wo=0),
              case("disabled_scale_n257", 257, ws=0),
              case("disabled_opacity_n257", 257, wo=0),
              case("empty_after_enabled_n0", 0),
              case("high_scale_no_cap_n1", 1),
              case("saturated_opacity_n9", 9),
              case("saturated_opacity_additive_n9", 9)]
    cases[9]["raw_scale"] = [21., 22., 23.]
    for c in cases[10:]:
        c["raw_opacity"] = [-80., -20., -16., -0., 0., 16., 20., 80., 2.]
    cases[10]["initial_grad_opacity"] = [0.] * 9
    cases[0]["raw_scale"] = [-0., 0., 1.]
    cases[0]["raw_opacity"] = [-0.]
    for c in cases:
        c["input_sha256"] = sha(b"".join(float_bytes(c[k]) for k in
                                      ("raw_scale", "raw_opacity", "initial_grad_scale", "initial_grad_opacity")))
    return cases


def remote_cases(request, C, cu, upload, download, launch, free_all):
    """Injected into the reused worker. This function does NO CPU expectation math."""
    import hashlib
    import json
    import struct
    import time

    def byte_hash(values):
        return hashlib.sha256(struct.pack("<" + "f" * len(values), *values)).hexdigest()

    runs, timings = [], []
    for repeat in range(2):
        observed = []
        begin = time.perf_counter()
        # Loss storage is reused through enabled -> disabled/empty transitions.
        losses = {k: upload([37. if k == "scale" else 41.], C.c_float) for k in ("scale", "opacity")}
        for fixture in request["inputs"]:
            case = dict(fixture)
            case["components"] = {}
            started = time.perf_counter()
            for kind, count in (("scale", 3 * case["n"]), ("opacity", case["n"])):
                values = case["raw_" + kind]
                initial = case["initial_grad_" + kind]
                assert len(values) == len(initial) == count
                weight = case[kind + "_weight"]
                # Two distinct guard floats detect writes beyond logical arrays.
                guards = [12345.25, -6789.5]
                params = upload(values + guards, C.c_float)
                grads = upload(initial + guards, C.c_float)
                blocks = min((count + 255) // 256, 1024)
                partial = upload([-37.] * max(1, blocks), C.c_float)
                stale = download(losses[kind], 1, C.c_float)[0]
                steps = []
                for step in range(case["passes"]):
                    # Tensor::zeros public behavior is HOST HARNESS emulation.
                    cu("cuMemsetD32_v2", [C.c_uint64, C.c_uint, C.c_size_t], losses[kind], 0, 1)
                    executed = bool(count and weight > 0)
                    if executed:
                        pointer = C.c_uint64(0) if case["loss_only"] else grads
                        launch(kind, blocks, [params, pointer, partial, C.c_size_t(count), C.c_float(weight / count)])
                        launch(kind + "_reduce", 1,
                               [partial, losses[kind], C.c_int(blocks), C.c_float(weight), C.c_size_t(count)])
                    steps.append({"loss": download(losses[kind], 1, C.c_float)[0],
                                  "gradient": download(grads, count, C.c_float) if count else []})
                full_grad = download(grads, count + 2, C.c_float)
                full_params = download(params, count + 2, C.c_float)
                case["components"][kind] = {
                    "scalar_count": count, "blocks": blocks, "threads": 256,
                    "kernel_executed": executed, "loss_before_reset": stale,
                    "loss": steps[-1]["loss"], "gradient": steps[-1]["gradient"], "steps": steps,
                    "partial_sums": download(partial, blocks, C.c_float) if executed else [],
                    "parameter_bytes_unchanged": byte_hash(full_params) == byte_hash(values + guards),
                    "gradient_guard_bytes_unchanged": byte_hash(full_grad[-2:]) == byte_hash(guards),
                    "gradient_bytes_unchanged": byte_hash(full_grad[:-2]) == byte_hash(initial),
                    "output_sha256": byte_hash(steps[-1]["gradient"] + [steps[-1]["loss"]])}
            observed.append(case)
            timings.append({"repeat": repeat + 1, "case": case["name"],
                            "synchronized_case_wall_seconds": time.perf_counter() - started})
        runs.append(observed)
        timings.append({"repeat": repeat + 1, "all_cases_wall_seconds": time.perf_counter() - begin})
        free_all()
    encoded = [json.dumps(c, sort_keys=True, separators=(",", ":"), allow_nan=False).encode() for c in runs]
    return {"cases": runs[0], "repeat_sha256": [hashlib.sha256(b).hexdigest() for b in encoded],
            "repeat_equal": encoded[0] == encoded[1], "timings": timings,
            "timing_scope": "Synchronized host wall time including allocation/copy/dispatch; not a kernel benchmark"}


def build_worker():
    # Keep the proven transport/dependency/NVRTC/driver path verbatim. Explicit
    # marker checks fail closed if that helper changes. Full derived worker is
    # retained with its own hash, distinct from the immutable old oracle.
    original = inspect.getsource(previous.remote_worker)
    begin = original.index('            offset = ptx.index(".entry "')
    end = original.index("        finally:\n            nv(\"nvrtcDestroyProgram\"", begin)
    worker = original[:begin] + original[end:]
    begin = worker.index("            def l1_case(u8):")
    end = worker.index("        finally:\n            if module:", begin)
    workload = '''            result["stage"] = "kernel_execution"
            result.update(remote_cases(request, C, cu, upload, download, launch, free_all))
            result["status"] = "cuda_executed_pending_independent_cpu_validation"
            result["stage"] = "complete"
'''
    worker = worker[:begin] + workload + worker[end:]
    begin = worker.index('    result["not_validated"] = ')
    end = worker.index('    (scratch / "result.json")', begin)
    worker = worker[:begin] + '    result["not_validated"] = request["not_validated"]\n' + worker[end:]
    worker = ("import json, sys\nfrom pathlib import Path\n" + inspect.getsource(remote_cases) + "\n" + worker +
              "\nrequest=json.loads(Path(sys.argv[1]).read_text())\n"
              "print(json.dumps(remote_worker(request, Path(sys.argv[1]).parent), allow_nan=False))\n")
    compile(worker, "regularization-worker.py", "exec")
    return worker, {"path": str(Path(previous.__file__).relative_to(ROOT)),
                    "file_sha256": sha(Path(previous.__file__).read_bytes()),
                    "original_remote_worker_sha256": sha(original.encode()),
                    "derived_worker_sha256": sha(worker.encode()),
                    "changes": ["Remove uint8-only PTX assertion", "Replace L1/Adam workloads with regularization fixtures",
                                "Replace scope exclusions; compiler/driver/memory/launch helpers unchanged"]}


def preflight():
    payload = '''import json,subprocess
try:
 p=subprocess.run(['nvidia-smi','--query-gpu=name,driver_version,utilization.gpu,memory.used,memory.total','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=6)
 rows=[s.strip().split(', ') for s in p.stdout.strip().splitlines()]
 if p.returncode or len(rows)!=1 or len(rows[0])!=5: raise ValueError('gpu_query_failed')
 name,driver,util,used,total=rows[0]
 print(json.dumps({'name':name,'driver':driver,'utilization_percent':int(util),'used_mib':int(used),'total_mib':int(total)}))
except Exception as e: print(json.dumps({'error':type(e).__name__}))
'''
    process = subprocess.run(["ssh", *SSH_OPTIONS, "scanstation2", 'python -c "import sys;exec(sys.stdin.read())"'],
                             input=payload, text=True, capture_output=True, timeout=12)
    if process.returncode:
        raise RuntimeError("preflight_ssh_failed_output_discarded")
    result = json.loads(process.stdout)
    result["checked_at_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    result["policy"] = "Skip if utilization >10 percent or used GPU memory >1024 MiB; no retries"
    result["idle_enough"] = ("error" not in result and result["utilization_percent"] <= 10 and result["used_mib"] <= 1024)
    return result


def cpu_validation(case):
    checks = {}
    for kind, count in (("scale", 3 * case["n"]), ("opacity", case["n"])):
        raw, initial = case["raw_" + kind], case["initial_grad_" + kind]
        weight = case[kind + "_weight"]
        actual = case["components"][kind]
        enabled = count > 0 and weight > 0
        activated = [math.exp(x) if kind == "scale" else
                     (1 / (1 + math.exp(-x)) if x >= 0 else math.exp(x) / (1 + math.exp(x))) for x in raw]
        loss_ref = weight * math.fsum(activated) / count if enabled else 0.
        derivatives = [a if kind == "scale" else math.exp(-abs(x)) / (1 + math.exp(-abs(x))) ** 2
                       for x, a in zip(raw, activated)]
        increments = [weight / count * d if enabled and not case["loss_only"] else 0. for d in derivatives]
        gradients = actual["gradient"]
        reference = [v + case["passes"] * inc for v, inc in zip(initial, increments)]
        errors = [abs(a - b) for a, b in zip(gradients, reference)]
        # Strict increment-relative diagnostics prevent the modest absolute
        # gradient tolerance from hiding absent updates at N=513.
        normalized_errors, saturation = [], []
        increment_pass = True
        for i, (x, a, init, inc, deriv) in enumerate(zip(raw, gradients, initial, increments, derivatives)):
            if not enabled or case["loss_only"]:
                continue
            measured = (a - init) / case["passes"] * count / weight
            normalized_errors.append(abs(measured - deriv) / max(deriv, 1e-100))
            if kind == "opacity" and abs(x) >= 16:
                sig32 = f32(1 / f32(1 + f32(math.exp(-x))))
                model_inc = f32(f32(f32(weight / count) * sig32) * f32(1 - sig32))
                modeled = init
                for _ in range(case["passes"]):
                    modeled = f32(modeled + model_inc)
                # CUDA fast exp/rcp may differ slightly; positive logits >=20
                # must saturate to EXACT zero, negative tiny derivatives must
                # survive when the initial gradient is zero.
                allowed = 0. if x >= 20 else max(abs(modeled) * 4e-6, abs(init) * 2e-7)
                ok = abs(a - modeled) <= allowed
                if init == 0 and x < 0:
                    ok = ok and a > 0
                saturation.append({"index": i, "raw": x, "double_derivative": deriv,
                                   "normalized_observed_increment": measured,
                                   "fp32_saturation_model_gradient": modeled, "actual_gradient": a,
                                   "abs_error": abs(a - modeled), "tolerance": allowed, "passed": ok})
                increment_pass &= ok
            else:
                increment_pass &= abs(measured - deriv) <= 3e-5 * abs(deriv)
        unchanged_required = not enabled or case["loss_only"]
        exact = (actual["parameter_bytes_unchanged"] and actual["gradient_guard_bytes_unchanged"] and
                 (not unchanged_required or actual["gradient_bytes_unchanged"]) and
                 (enabled or actual["loss"] == 0.))
        finite = all(math.isfinite(v) for v in gradients + [actual["loss"]])
        # High scales use only relative loss error, never the moderate abs floor.
        high = kind == "scale" and any(x > 20 for x in raw)
        loss_tol = (0 if high else 2e-7) + 3e-5 * abs(loss_ref)
        gradient_ok = all(e <= 2e-7 + 3e-5 * abs(b) for e, b in zip(errors, reference))
        # Verify BOTH passes, not just the final twice-added vector.
        step_checks = []
        for step, out in enumerate(actual["steps"], 1):
            exp = [v + step * inc for v, inc in zip(initial, increments)]
            step_checks.append(all(abs(a-b) <= 2e-7 + 3e-5 * abs(b) for a,b in zip(out["gradient"], exp)))
        checks[kind] = {"independent_double_loss": loss_ref, "loss_abs_error": abs(actual["loss"] - loss_ref),
                        "loss_tolerance": loss_tol, "max_gradient_abs_error": max(errors, default=0),
                        "max_normalized_increment_relative_error_including_saturation": max(normalized_errors, default=0),
                        "normalized_increment_check_passed": increment_pass, "saturation_diagnostics": saturation,
                        "exact_ownership_and_zero_checks": exact, "finite": finite, "each_additive_pass": step_checks,
                        "passed": finite and exact and increment_pass and gradient_ok and all(step_checks) and
                                  abs(actual["loss"] - loss_ref) <= loss_tol}
    return {"components": checks, "passed": all(v["passed"] for v in checks.values()),
            "authority": "Independent Python binary64 exp/stable sigmoid, fsum, analytic derivatives; fp32 saturation model audited separately"}


def generate_header(result, fixture_path):
    def literal(v):
        return float(v).hex() + "f"

    def vector(v):
        return "{" + ", ".join(literal(x) for x in v) + "}"

    source = result["source_provenance"]
    lines = ["// Generated ONLY from actual CUDA outputs. SPDX-License-Identifier: GPL-3.0-or-later",
             "#pragma once", "#include <cstddef>", "#include <vector>",
             "namespace mac_regularization_cuda_fixture {",
             'inline constexpr const char* pinned_ref = "' + PIN + '";',
             'inline constexpr const char* source_sha256 = "' + source["sha256"] + '";',
             'inline constexpr const char* fixture_path = "' + str(fixture_path.relative_to(ROOT)) + '";',
             'inline constexpr const char* fixture_sha256 = "' + sha(fixture_path.read_bytes()) + '";',
             "// n is Gaussian count. Scale vectors are 3*n; opacity vectors are n.",
             "// Apply passes times from initial gradients; losses are per pass (not multiplied).",
             "struct Case { const char* name; std::size_t n; float scale_weight, opacity_weight;",
             "bool loss_only; unsigned passes;",
             "std::vector<float> raw_scale, raw_opacity, initial_grad_scale, initial_grad_opacity, expected_grad_scale, expected_grad_opacity;",
             "float expected_scale_loss, expected_opacity_loss; };",
             "inline const std::vector<Case>& cases() { static const std::vector<Case> data = {"]
    for c in result["cases"]:
        fields = [json.dumps(c["name"]), str(c["n"]), literal(c["scale_weight"]), literal(c["opacity_weight"]),
                  "true" if c["loss_only"] else "false", str(c["passes"])]
        fields += [vector(c[k]) for k in ("raw_scale", "raw_opacity", "initial_grad_scale", "initial_grad_opacity")]
        fields += [vector(c["components"][k]["gradient"]) for k in ("scale", "opacity")]
        fields += [literal(c["components"][k]["loss"]) for k in ("scale", "opacity")]
        lines.append("{" + ",\n ".join(fields) + "},")
    lines += ["}; return data; }", "} // namespace mac_regularization_cuda_fixture", ""]
    HEADER.write_text("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()
    source = prepare_source()
    worker, reused = build_worker()
    if not args.run:
        print(json.dumps({"status": "prepared_not_executed", "pinned_ref": PIN, "source_sha256": source["sha256"],
                          "worker_sha256": sha(worker.encode()), "cases": [c["name"] for c in fixture_inputs()]}))
        return 0
    if "scanstation2" not in configured_aliases():
        parser.error("Existing scanstation2 SSH alias required")
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output = HERE / ("evidence/cuda-regularization-" + stamp)
    output.mkdir(parents=True, exist_ok=False)
    protected = [Path(previous.__file__), previous.FIXTURE, previous.EVIDENCE,
                 HERE / "oracle/oracle.cu", HERE / "oracle/provenance.json"]
    before = {str(p.relative_to(ROOT)): sha(p.read_bytes()) for p in protected}
    result = {"status": "not_run", "full_cuda_app_parity": False, "apple_comparison": "not_run_by_this_oracle"}
    try:
        result["preflight"] = preflight()
        if not result["preflight"]["idle_enough"]:
            result["status"] = "blocked_remote_busy_or_unavailable"
        else:
            old = json.loads(previous.FIXTURE.read_text())
            packages = old["packages"]
            assert [(p["name"], p["version"], p["sha256"]) for p in packages] == list(previous.PACKAGES)
            request = {"source": source, "packages": packages, "inputs": fixture_inputs(),
                       "not_validated": ["Full CUDA application", "Apple GPU execution", "Tensor wrappers/stream ownership",
                                         "Fused FastGS backward", "Renderer/visibility", "Adam", "Training/checkpoint parity",
                                         "Grid-stride inputs beyond 1024 blocks", "Overflow handling"]}
            bootstrap = '''import hashlib,json,pathlib,shutil,subprocess,sys,tempfile
scratch = pathlib.Path(tempfile.gettempdir()) / SCRATCH_NAME
scratch.mkdir(exist_ok=False)
cache = pathlib.Path(tempfile.gettempdir()) / 'lfs-cuda-runtime-oracle-12.8.93-02f40876803a'
for p in REQUEST['packages']:
 archive=cache/p['filename']
 if not archive.is_file() or archive.stat().st_size!=p['size'] or hashlib.sha256(archive.read_bytes()).hexdigest()!=p['sha256']:
  print(json.dumps({'status':'blocked_verified_cached_wheel_missing'}));sys.exit(0)
 shutil.copyfile(archive,scratch/p['filename'])
(scratch/'worker.py').write_text(WORKER)
(scratch/'request.json').write_text(json.dumps(REQUEST))
try:
 proc=subprocess.run([sys.executable,'-B',str(scratch/'worker.py'),str(scratch/'request.json')],capture_output=True,text=True,timeout=90)
 if proc.returncode: print(json.dumps({'status':'remote_worker_failed','exit_code':proc.returncode,'stderr_discarded':True}))
 else: print(json.dumps(json.loads(proc.stdout),allow_nan=False))
except subprocess.TimeoutExpired: print(json.dumps({'status':'remote_worker_timeout','timeout_seconds':90}))
'''
            payload = ("WORKER=" + ascii(worker) + "\nREQUEST=" + ascii(request) +
                       "\nSCRATCH_NAME=" + ascii("lfs-cuda-regularization-" + stamp) + "\n" + bootstrap)
            (output / "authored-worker.py").write_text(worker)
            (output / "authored-bootstrap.py").write_text(bootstrap)
            (output / "request.json").write_text(json.dumps(request, indent=2) + "\n")
            (output / "extracted.cu").write_text(source["text"])
            process = subprocess.run(["ssh", *SSH_OPTIONS, "scanstation2", 'python -c "import sys;exec(sys.stdin.read())"'],
                                     input=payload, capture_output=True, text=True, timeout=105)
            if process.returncode:
                result.update(status="ssh_failed", exit_code=process.returncode)
            else:
                result.update(json.loads(process.stdout))
            result["transport_payload_sha256"] = sha(payload.encode())
            if result.get("cases"):
                for c in result["cases"]:
                    c["validation"] = cpu_validation(c)
                ok = result.get("repeat_equal") and all(c["validation"]["passed"] for c in result["cases"])
                result["status"] = "bounded_cuda_regularization_oracle_validated" if ok else "independent_cpu_validation_failed"
            for ext, blob in result.get("build", {}).get("artifacts", {}).items():
                data = base64.b64decode(blob.pop("base64"))
                assert sha(data) == blob["sha256"]
                (output / ("compiled." + ext)).write_bytes(data)
    except (subprocess.TimeoutExpired, ValueError, OSError, RuntimeError, AssertionError) as exc:
        result.update(status="blocked_or_failed", error_type=type(exc).__name__)
    after = {str(p.relative_to(ROOT)): sha(p.read_bytes()) for p in protected}
    result.update(source_provenance=source, scaffold_provenance=reused,
                  controller_sha256=sha(Path(__file__).read_bytes()),
                  prior_oracle_preservation={"before": before, "after": after, "unchanged": before == after})
    if before != after:
        result["status"] = "prior_oracle_changed_during_run"
    fixture = output / "fixtures.json"
    fixture.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    if result["status"] == "bounded_cuda_regularization_oracle_validated":
        generate_header(result, fixture)
    summary = {"status": result["status"], "fixture_path": str(fixture.relative_to(ROOT)),
               "fixture_sha256": sha(fixture.read_bytes()), "repeat_equal": result.get("repeat_equal"),
               "source_sha256": source["sha256"], "prior_oracle_unchanged": before == after,
               "full_cuda_app_parity": False,
               "cases": [{"name": c["name"], "n": c["n"], "passed": c["validation"]["passed"]} for c in result.get("cases", [])]}
    if result["status"] == "bounded_cuda_regularization_oracle_validated":
        summary.update(header_path=str(HEADER.relative_to(ROOT)), header_sha256=sha(HEADER.read_bytes()))
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return 0 if result["status"] == "bounded_cuda_regularization_oracle_validated" else 2


if __name__ == "__main__":
    sys.exit(main())
