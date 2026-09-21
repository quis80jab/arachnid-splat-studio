#!/usr/bin/env python3
"""CPU and static validation only; never initializes Vulkan/CUDA or builds the fork."""
import sys
sys.dont_write_bytecode = True
import hashlib
import json
from pathlib import Path
import re
import shlex
import subprocess
from extract_pinned_probe import extract

root = Path(__file__).resolve().parent
out = root / "verification"
out.mkdir(exist_ok=True)
results = []


def run(name, command):
    command = list(map(str, command))
    result = subprocess.run(command, cwd=root, text=True, capture_output=True)
    (out / (name + ".log")).write_text(result.stdout + result.stderr)
    results.append({"name": name, "exit": result.returncode, "command": command})
    print(name, result.returncode, result.stdout[:1000].strip(), result.stderr[:4000].strip(), flush=True)
    result.check_returncode()
    return result.stdout


manifest = json.loads((root / "source-evidence/manifest.json").read_text())
for item in manifest["files"]:
    assert hashlib.sha256((root / "source-evidence" / item["staged"]).read_bytes()).hexdigest() == item["sha256"]
print("Verified pinned blobs:", len(manifest["files"]), flush=True)
extract(root)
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
for name in ("primitive_normal.cpp", "mac_primitive_normal_test.cpp"):
    run(name + ".syntax", [*common, "-fsyntax-only", root / name])
for sanitizer in (False, True):
    for host in (False, True):
        label = ("pinned-host" if host else "cpu") + ("-sanitized" if sanitizer else "")
        extra = ["-O1", "-g", "-fsanitize=address,undefined", "-fno-omit-frame-pointer"] if sanitizer else []
        define = ["-DPRIMITIVE_NORMAL_PINNED_HOST", "-I" + str(out)] if host else []
        binary = out / (label + "-test")
        run(label + "-compile", [*common, "--ld-path=" + linker, "-ffp-contract=off", *extra,
            "-DPRIMITIVE_NORMAL_CPU_ONLY", *define, root / "mac_primitive_normal_test.cpp", "-o", binary])
        run(label + "-test", [binary, "--cpu-only"])
linkage = run("cpu-linkage", ["/usr/bin/otool", "-L", out / "cpu-test"])
assert "vulkan" not in linkage.lower() and "molten" not in linkage.lower()
for pass_id, name in enumerate(("forward", "backward")):
    binary = out / ("primitive_normal_" + name + ".spv")
    run(name + ".slang", ["/Users/ben/work/lichtfeld-local-build/deps/slang/bin/slangc", root / "primitive_normal.slang",
        "-stage", "compute", "-target", "spirv", "-emit-spirv-via-glsl", "-O", "-fp-mode", "precise", "-line-directive-mode", "none",
        "-entry", "primitive_normal_" + name + "_main", "-DPRIMITIVE_NORMAL_PASS=" + str(pass_id), "-o", binary])
    run(name + ".spirv-val", ["/opt/homebrew/bin/spirv-val", binary])
    dis = run(name + ".spirv-dis", ["/opt/homebrew/bin/spirv-dis", binary])
    (out / (name + ".spvasm")).write_text(dis)
    assert set(re.findall(r"OpCapability (\w+)", dis)) == {"Shader"}
    assert "OpTypeFloat 64" not in dis and "OpTypeInt 64" not in dis
    assert set(map(int, re.findall(r"ArrayStride (\d+)", dis))) == {4}
    assert "LocalSize 256 1 1" in dis
    assert re.findall(r"OpMemberDecorate %block_Push_0 (\d+) Offset (\d+)", dis) == [(str(i), str(i * 4)) for i in range(4)]
    count = 9 if pass_id == 0 else 11
    assert sorted(map(int, re.findall(r"OpDecorate %\w+ Binding (\d+)", dis))) == list(range(count))
    assert re.findall(r"OpDecorate %\w+ DescriptorSet (\d+)", dis) == ["0"] * count
    assert re.search(r"%block_Push_0 = OpTypeStruct %uint %uint %uint %uint", dis)
    decorated = set(re.findall(r"OpDecorate (%\w+) NoContraction", dis))
    arithmetic = re.findall(r"(%\w+) = Op(FMul|FDiv|FAdd|FSub) %float", dis)
    assert arithmetic and all(value in decorated for value, _ in arithmetic)
    assert " Fma " not in dis and " Exp " in dis and "OpAtomicOr" in dis
    print(name, "Float32/ABI/NoContraction audit PASS", flush=True)
(out / "verification.json").write_text(json.dumps({
    "pinned_revision": manifest["commit"], "gpu_executed": False, "cuda_executed": False,
    "central_build_executed": False, "commands": results,
}, indent=2) + "\n")
