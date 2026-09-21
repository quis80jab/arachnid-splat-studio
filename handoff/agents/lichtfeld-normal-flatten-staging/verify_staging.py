#!/usr/bin/env python3
"""Isolated CPU, C++ syntax and shader checks. No native library build or GPU run."""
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
    command = list(map(str, command))
    result = subprocess.run(command, cwd=root, capture_output=True, text=True)
    (out / f"{name}.log").write_text(result.stdout + result.stderr)
    results.append({"name": name, "exit": result.returncode, "command": command})
    preview = result.stdout.strip()
    if len(preview) > 1600:
        preview = preview[:1600] + "\n[full output retained in verification log]"
    print(name, result.returncode, preview, result.stderr.strip(), flush=True)
    result.check_returncode()
    return result.stdout


manifest = json.loads((root / "source-evidence/manifest.json").read_text())
for source in manifest["files"]:
    assert hashlib.sha256((root / "source-evidence" / source["staged"]).read_bytes()).hexdigest() == source["sha256"]
assert not manifest["reused_helpers"]
print("Verified exact pinned source blob hashes:", len(manifest["files"]), flush=True)
utils = (root / "source-evidence/src__training__rasterization__fastgs__rasterization__include__kernel_utils.cuh").read_text()
begin = utils.index("    // L = weight * mean_over_primitives")
end = utils.index("    __device__ inline float opacity_extra_grad", begin)
excerpt = utils[begin:end]
assert excerpt.count("add_flatten_regularization_grads") == 1
(out / "pinned_flatten_excerpt.hpp").write_text(
    "// Generated ONLY for host source-semantics tests. Not a CUDA compilation.\n"
    "#define __device__\nnamespace fast_lfs::rasterization {\nusing uint = unsigned int;\n" +
    excerpt + "}\n#undef __device__\n")
(out / "pinned-excerpt.json").write_text(json.dumps({
    "commit": manifest["commit"], "source": "src/training/rasterization/fastgs/rasterization/include/kernel_utils.cuh",
    "first_line": utils[:begin].count("\n") + 1,
    "last_line": utils[:end].count("\n"), "unmodified_body_sha256": hashlib.sha256(excerpt.encode()).hexdigest(),
    "adaptation": "Erase __device__ qualifier; provide unsigned int uint alias; include actual pinned FusedAdam declarations; host libm only",
}, indent=2) + "\n")

# Read flags from the existing build; do not reconfigure or build its targets.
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
linker = run("toolchain-linker", ["/usr/bin/xcrun", "--find", "ld"]).strip()
sdk = run("toolchain-sdk", ["/usr/bin/xcrun", "--show-sdk-path"]).strip()
common = [original[0], *flags, "-isysroot", sdk, "-Wall", "-Wextra", "-Werror", "-Wno-missing-field-initializers", "-I" + str(root)]
for name in ("normal_flatten.cpp", "mac_normal_flatten_test.cpp"):
    run(name + ".syntax", [*common, "-fsyntax-only", root / name])
for sanitizer in (False, True):
    suffix = "-sanitized" if sanitizer else ""
    extra = ["-O1", "-g", "-fsanitize=address,undefined", "-fno-omit-frame-pointer"] if sanitizer else []
    binary = out / ("flatten-cpu" + suffix + "-test")
    run("cpu" + suffix + "-compile", [*common, "--ld-path=" + linker, "-ffp-contract=off", *extra, "-DNORMAL_FLATTEN_CPU_ONLY",
        root / "mac_normal_flatten_test.cpp", "-o", binary])
    run("cpu" + suffix + "-test", [binary, "--cpu-only"])
    host_binary = out / ("pinned-host" + suffix + "-test")
    run("pinned-host" + suffix + "-compile", [*common, "--ld-path=" + linker, "-ffp-contract=off", *extra,
        "-I" + str(out), root / "pinned_flatten_host_test.cpp", "-o", host_binary])
    run("pinned-host" + suffix + "-test", [host_binary])
linkage = run("cpu-linkage", ["/usr/bin/otool", "-L", out / "flatten-cpu-test"])
assert "vulkan" not in linkage.lower() and "molten" not in linkage.lower()

binary = out / "normal_flatten_add.spv"
run("add.slang", ["/Users/ben/work/lichtfeld-local-build/deps/slang/bin/slangc", root / "normal_flatten.slang",
    "-stage", "compute", "-target", "spirv", "-emit-spirv-via-glsl", "-O", "-fp-mode", "precise", "-line-directive-mode", "none",
    "-entry", "normal_flatten_add_main", "-o", binary])
run("add.spirv-val", ["/opt/homebrew/bin/spirv-val", binary])
dis = run("add.spirv-dis", ["/opt/homebrew/bin/spirv-dis", binary])
(out / "add.spvasm").write_text(dis)
assert set(re.findall(r"OpCapability (\w+)", dis)) == {"Shader"}
assert "OpTypeFloat 64" not in dis and "OpTypeInt 64" not in dis
assert set(map(int, re.findall(r"ArrayStride (\d+)", dis))) == {4}
assert "LocalSize 256 1 1" in dis
assert re.findall(r"OpMemberDecorate %block_Push_0 (\d+) Offset (\d+)", dis) == [(str(i), str(i*4)) for i in range(4)]
assert sorted(map(int, re.findall(r"OpDecorate %\w+ Binding (\d+)", dis))) == [0, 1, 2, 3]
assert re.findall(r"OpDecorate %\w+ DescriptorSet (\d+)", dis) == ["0"] * 4
assert re.search(r"%block_Push_0 = OpTypeStruct %uint %uint %uint %float", dis)
assert "OpAtomicOr" in dis and "OpFDiv" in dis and " Exp " in dis
decorated = set(re.findall(r"OpDecorate (%\w+) NoContraction", dis))
arithmetic = re.findall(r"(%\w+) = Op(FMul|FDiv|FAdd) %float", dis)
assert sorted(op for _, op in arithmetic) == ["FAdd", "FDiv", "FMul", "FMul"]
assert all(result in decorated for result, _ in arithmetic)
assert " Fma " not in dis
print("SPIR-V bindings/strides/push offsets/Float32/NoContraction audit PASS", flush=True)
(out / "verification.json").write_text(json.dumps({
    "pinned_revision": manifest["commit"], "gpu_executed": False, "cuda_executed": False,
    "central_build_executed": False, "commands": results,
}, indent=2) + "\n")
