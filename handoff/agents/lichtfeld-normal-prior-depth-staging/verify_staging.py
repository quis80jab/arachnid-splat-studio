#!/usr/bin/env python3
"""Isolated CPU/syntax/SPIR-V checks only. Never builds/initializes Vulkan or CUDA."""
import hashlib
import json
from pathlib import Path
import re
import shlex
import subprocess

root = Path(__file__).resolve().parent
out = root / "verification"
out.mkdir(exist_ok=True)
results = []


def run(name, command):
    result = subprocess.run(command, cwd=root, capture_output=True, text=True)
    (out / f"{name}.log").write_text(result.stdout + result.stderr)
    results.append({"name": name, "exit": result.returncode, "command": list(map(str, command))})
    print(name, result.returncode, result.stdout.strip(), result.stderr.strip(), flush=True)
    result.check_returncode()
    return result.stdout


manifest = json.loads((root / "source-evidence/manifest.json").read_text())
for source in manifest["files"]:
    assert hashlib.sha256((root / "source-evidence" / source["staged"]).read_bytes()).hexdigest() == source["sha256"]
for source in manifest["reused_frozen_files"]:
    assert hashlib.sha256((root / source["staged"]).read_bytes()).hexdigest() == source["sha256"]
print("Pinned source/reused helper hashes verified:", len(manifest["files"]), len(manifest["reused_frozen_files"]))
db = json.loads(Path("/Users/ben/work/lichtfeld-local-build/training/compile_commands.json").read_text())
entry = next(e for e in db if e["file"].endswith("/regularization.cpp"))
original = shlex.split(entry["command"])
flags, i = [], 1
while i < len(original):
    flag = original[i]
    if flag == "-o":
        i += 2
        continue
    if flag not in ("-c", entry["file"]):
        flags.append(flag.replace('\\"', '"'))
    i += 1
common = [original[0], *flags, "-Wall", "-Wextra", "-Werror", "-Wno-missing-field-initializers", "-I" + str(root)]
for name in ("normal_prior_depth.cpp", "mac_normal_prior_depth_test.cpp"):
    run(name + ".syntax", [*common, "-fsyntax-only", root / name])
for sanitizer in (False, True):
    suffix = "-sanitized" if sanitizer else ""
    extra = ["-O1", "-g", "-fsanitize=address,undefined", "-fno-omit-frame-pointer"] if sanitizer else []
    for name, command in [
        ("prior-depth-cpu", [*common, "-ffp-contract=off", *extra, "-DNORMAL_PRIOR_DEPTH_CPU_ONLY", root / "mac_normal_prior_depth_test.cpp"]),
        ("soft64", [original[0], "-std=c++23", "-O2", "-Wall", "-Wextra", "-Werror", "-ffp-contract=off", *extra, root / "normal_loss_soft64_test.cpp"]),
    ]:
        binary = out / (name + suffix + "-test")
        run(name + suffix + "-compile", [*command, "-o", binary])
        run(name + suffix + "-test", [binary])
linkage = run("cpu-linkage", ["/usr/bin/otool", "-L", out / "prior-depth-cpu-test"])
assert "vulkan" not in linkage.lower() and "molten" not in linkage.lower()
for value, name in enumerate(("stats", "finalize", "gradient", "loss", "gather", "probe")):
    binary = out / f"normal_prior_depth_{name}.spv"
    run(name + ".slang", ["/Users/ben/work/lichtfeld-local-build/deps/slang/bin/slangc", root / "normal_prior_depth.slang",
        "-stage", "compute", "-target", "spirv", "-O", "-fp-mode", "precise", "-line-directive-mode", "none",
        "-entry", f"normal_prior_depth_{name}_main", f"-DNORMAL_PRIOR_DEPTH_PASS={value}", "-o", binary])
    run(name + ".spirv-val", ["/opt/homebrew/bin/spirv-val", binary])
    dis = subprocess.check_output(["/opt/homebrew/bin/spirv-dis", binary], text=True)
    (out / (name + ".spvasm")).write_text(dis)
    assert set(re.findall(r"OpCapability (\w+)", dis)) == ({"Shader"} if value == 4 else {"Shader", "Int64"})
    assert "OpTypeFloat 64" not in dis
    if value != 4: assert "OpTypeInt 64 0" in dis
    expected_strides = {4} if value == 4 else {8} if value == 5 else {4, 8}
    assert set(map(int, re.findall(r"ArrayStride (\d+)", dis))) == expected_strides
    assert "LocalSize 256 1 1" in dis
    assert re.findall(r"OpMemberDecorate %Push_std430 (\d+) Offset (\d+)", dis) == [(str(i), str(i*4)) for i in range(10)]
    assert sorted(map(int, re.findall(r"OpDecorate %\w+ Binding (\d+)", dis))) == list(range((6, 3, 9, 4, 7, 2)[value]))
    if value < 5: assert "OpAtomicOr" in dis
    if value < 4: assert "OpControlBarrier" in dis
    if value in (0, 2):
        assert "OpIsNan" in dis and "OpIsInf" in dis
    print(name, "SPIR-V layout/Int64/no-Float64 audit PASS")
(out / "verification.json").write_text(json.dumps({
    "pinned_revision": manifest["commit"], "gpu_executed": False, "cuda_executed": False,
    "central_build_executed": False, "commands": results,
}, indent=2) + "\n")
