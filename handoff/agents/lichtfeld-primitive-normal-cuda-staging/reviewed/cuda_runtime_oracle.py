#!/usr/bin/env python3
"""Execute small pinned CUDA kernels via isolated NVRTC wheels on scanstation2.

python3 -B tools/training_parity/cuda_runtime_oracle.py --run

Only --run contacts the existing SSH alias. Official, hash-checked Windows wheels
are extracted under a dedicated remote TEMP directory, never pip-installed. No
host compiler, global environment, service, production source, or driver changes.
This is an extracted-kernel oracle, not a full CUDA application or Apple parity.
"""
import argparse
import datetime
import inspect
import json
from pathlib import Path
import subprocess
import sys
import urllib.request
import urllib.parse

sys.dont_write_bytecode = True
from freeze import PIN, git, sha
from prepare_oracle import ADAM, CODEC, L1, WARP, function_excerpt
from probe_reference import SSH_OPTIONS, configured_aliases

HERE = Path(__file__).resolve().parent
EVIDENCE = HERE / "evidence/cuda-runtime-probe.json"
FIXTURE = HERE / "evidence/cuda-runtime-fixtures.json"
PACKAGES = (
    ("nvidia-cuda-nvrtc-cu12", "12.8.93", "7a4b6b2904850fe78e0bd179c4b655c404d4bb799ef03ddc60804247099ae909"),
    ("nvidia-cuda-cccl-cu12", "12.8.90", "33c87915430299b024f5c1426e757dd24ba497094caae7a6c3398b81d921e3ec"),
)
DOWNLOAD_LIMIT = 150_000_000


def package_metadata():
    packages = []
    for name, version, expected_hash in PACKAGES:
        url = f"https://pypi.org/pypi/{name}/{version}/json"
        with urllib.request.urlopen(url, timeout=20) as response:
            raw = response.read(2_000_001)
        if len(raw) > 2_000_000:
            raise ValueError("PyPI metadata too large")
        data = json.loads(raw)
        info = data["info"]
        if (info["name"], info["version"], info["author_email"]) != (
                name, version, "compute_installer@nvidia.com"):
            raise ValueError("Unexpected NVIDIA package metadata")
        if info["project_urls"].get("Homepage") != "https://developer.nvidia.com/cuda-zone":
            raise ValueError("Unexpected publisher homepage")
        files = [f for f in data["urls"] if f["filename"].endswith("-py3-none-win_amd64.whl")]
        if len(files) != 1 or files[0]["yanked"]:
            raise ValueError("Expected one unyanked Windows wheel")
        wheel = files[0]
        if wheel["digests"]["sha256"] != expected_hash:
            raise ValueError("Wheel hash differs from reviewed official release")
        parsed = urllib.parse.urlsplit(wheel["url"])
        if parsed.scheme != "https" or parsed.hostname != "files.pythonhosted.org":
            raise ValueError("Unexpected wheel host")
        packages.append({"name": name, "version": version, "filename": wheel["filename"],
                         "url": wheel["url"], "size": wheel["size"], "sha256": expected_hash,
                         "metadata_url": url, "metadata_sha256": sha(raw),
                         "author": info["author"], "author_email": info["author_email"],
                         "publisher_homepage": info["project_urls"]["Homepage"],
                         "publisher_verification": "PyPI release metadata and nvidia maintainer page; pinned published SHA256; no signed publisher attestation claimed"})
    if sum(p["size"] for p in packages) > DOWNLOAD_LIMIT:
        raise ValueError("Dependency downloads exceed 150 MB")
    return packages


def prepare_source():
    raw = {p: git("show", PIN + ":" + p).decode() for p in (L1, WARP, CODEC, ADAM)}
    excerpts = []

    def take(path, token, start=None):
        text, first, last = function_excerpt(raw[path], token, start)
        excerpts.append({"path": path, "symbol": token.rstrip("("),
                         "start_line": first, "end_line": last,
                         "source_sha256": sha(raw[path].encode()), "excerpt_sha256": sha(text.encode())})
        return text

    # NVRTC supplies CUDA intrinsics/vector types itself. Official libcudacxx
    # supplies standard types/traits without requiring MSVC's host headers.
    preamble = """// SPDX-License-Identifier: GPL-3.0-or-later
#include <cuda/std/cstdint>
#include <cuda/std/type_traits>
using cuda::std::uint8_t;
using cuda::std::uint16_t;
using cuda::std::int64_t;
namespace std { using cuda::std::is_same_v; using cuda::std::remove_cv_t; }
static_assert(sizeof(uint8_t) == 1 && sizeof(uint16_t) == 2 && sizeof(int64_t) == 8);
static_assert(sizeof(size_t) == 8 && sizeof(bool) == 1);
"""
    constant = next(line for line in raw[L1].splitlines() if "constexpr float UINT8_TO_FLOAT" in line)
    parts = [preamble, "namespace lfs::core::warp_ops {",
             take(WARP, "warp_reduce_sum(", "template <typename T>"),
             take(WARP, "block_reduce_sum(", "template <typename T>"),
             take(WARP, "block_reduce_min4(", "__device__"), "}",
             take(CODEC, "namespace lfs::training::joint_adam"),
             "namespace fast_lfs::optimizer::kernels::adam {",
             take(ADAM, "adam_step_joint_contiguous_cu(", "template <int BITS>"), "}",
             "namespace lfs::training::kernels { namespace {", constant,
             take(L1, "target_value(", "template <typename T>"), "}",
             take(L1, "fused_l1_kernel(", "template <typename TargetT>"),
             take(L1, "final_reduce_kernel(", "__global__"), "}"]
    source = "\n\n".join(parts) + "\n"
    build_reference = []
    for path, needles in (("CMakeLists.txt", ("find_package(CUDAToolkit",)),
                          ("src/training/CMakeLists.txt", ("use_fast_math",)),
                          ("src/training/rasterization/fastgs/CMakeLists.txt", ("use_fast_math",))):
        build_source = git("show", PIN + ":" + path)
        build_reference.append({"path": path, "sha256": sha(build_source),
                                "lines": [{"line": i, "text": line} for i, line in
                                          enumerate(build_source.decode().splitlines(), 1)
                                          if any(needle in line for needle in needles)]})
    symbols = {
        "l1_float32": "&lfs::training::kernels::fused_l1_kernel<float>",
        "l1_uint8": "&lfs::training::kernels::fused_l1_kernel<uint8_t>",
        "l1_reduce": "&lfs::training::kernels::final_reduce_kernel",
        "joint_adam_8": "&fast_lfs::optimizer::kernels::adam::adam_step_joint_contiguous_cu<8>",
        "joint_adam_16": "&fast_lfs::optimizer::kernels::adam::adam_step_joint_contiguous_cu<16>",
    }
    return {"text": source, "sha256": sha(source.encode()), "pinned_ref": PIN,
            "excerpts": excerpts, "symbols": symbols,
            "preamble": preamble, "preamble_sha256": sha(preamble.encode()),
            "upstream_build_reference": build_reference,
            "constant_line": constant, "constant_sha256": sha(constant.encode()),
            "adaptation": "Verbatim kernel/helper bodies and codec namespace from git show. Namespace assembly and official cuda::std type aliases only; no arithmetic, CUDA intrinsics, or API substitutes."}


def remote_worker(request, scratch):
    import base64
    import ctypes as C
    import datetime
    from email.parser import BytesParser
    import hashlib
    import json
    import math
    import os
    from pathlib import Path, PurePosixPath
    import platform
    import struct
    import sys
    import time
    import urllib.request
    import zipfile

    def digest(data):
        return hashlib.sha256(data).hexdigest()

    def file_hash(path):
        with path.open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest()

    def f32(value):
        return struct.unpack("<f", struct.pack("<f", value))[0]

    result = {"schema_version": 1, "reference_kind": "extracted_pinned_cuda_kernels_nvrtc",
              "pinned_ref": request["source"]["pinned_ref"],
              "captured_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
              "host": {"machine": platform.node(), "python": sys.version,
                       "python_executable": sys.executable, "os": platform.platform()},
              "scratch": str(scratch), "packages": [], "build": {}, "cases": [],
              "status": "started", "stage": "dependencies"}
    try:
        if os.name != "nt" or C.sizeof(C.c_void_p) != 8:
            raise RuntimeError("Windows x64 Python required")
        if sum(p["size"] for p in request["packages"]) > 150_000_000:
            raise RuntimeError("Download limit")
        dependencies = scratch / "dependencies"
        dependencies.mkdir(exist_ok=True)
        downloaded = 0
        for package in request["packages"]:
            archive = scratch / package["filename"]
            cached = archive.is_file() and archive.stat().st_size == package["size"] and file_hash(archive) == package["sha256"]
            if not cached:
                deadline = time.monotonic() + 90
                received = 0
                staging = archive.with_suffix(".part")
                try:
                    with urllib.request.urlopen(package["url"], timeout=20) as response, staging.open("wb") as out:
                        if response.geturl() != package["url"]:
                            raise RuntimeError("Wheel redirect rejected")
                        while chunk := response.read(1024 * 1024):
                            received += len(chunk)
                            downloaded += len(chunk)
                            if received > package["size"] or downloaded > 150_000_000 or time.monotonic() > deadline:
                                raise RuntimeError("Download byte/time limit")
                            out.write(chunk)
                    if received != package["size"] or file_hash(staging) != package["sha256"]:
                        raise RuntimeError("Wheel size/hash mismatch")
                    staging.replace(archive)
                finally:
                    staging.unlink(missing_ok=True)
            with zipfile.ZipFile(archive) as wheel:
                members = wheel.infolist()
                if len(members) > 10000 or sum(m.file_size for m in members) > 400_000_000:
                    raise RuntimeError("Wheel extraction bound exceeded")
                for member in members:
                    path = PurePosixPath(member.filename)
                    if path.is_absolute() or ".." in path.parts or ":" in member.filename or "\\" in member.filename:
                        raise RuntimeError("Unsafe wheel member path")
                metadata_files = [m for m in members if m.filename.endswith(".dist-info/METADATA")]
                if len(metadata_files) != 1:
                    raise RuntimeError("Missing wheel metadata")
                meta = BytesParser().parsebytes(wheel.read(metadata_files[0]))
                if (meta["Name"], meta["Version"], meta["Author-email"]) != (
                        package["name"], package["version"], "compute_installer@nvidia.com"):
                    raise RuntimeError("Wheel publisher/name/version mismatch")
                wheel.extractall(dependencies)
            result["packages"].append({**package, "archive": str(archive), "cache_used": cached,
                                       "verified_sha256": file_hash(archive),
                                       "wheel_metadata": {key: meta[key] for key in ("Name", "Version", "Author", "Author-email")}})
        result["downloaded_bytes_this_run"] = downloaded
        compiler = dependencies / "nvidia/cuda_nvrtc/bin/nvrtc64_120_0.dll"
        builtins = list(compiler.parent.glob("nvrtc-builtins64_128*.dll"))
        if not compiler.is_file() or len(builtins) != 1:
            raise RuntimeError("Expected NVRTC 12.8 compiler and one matching builtins DLL")
        include = dependencies / "nvidia/cuda_cccl/include"
        if not (include / "cuda/std/type_traits").is_file():
            raise RuntimeError("CCCL type_traits header absent")
        result["build"]["dlls"] = [{"path": str(p), "sha256": file_hash(p), "bytes": p.stat().st_size}
                                    for p in [compiler, *builtins]]
        dll_directory = os.add_dll_directory(str(compiler.parent))
        nvrtc = C.WinDLL(str(compiler))
        # NVRTC's internal LoadLibrary call does not necessarily honor Python's
        # safe-DLL search flags. Preload the matching, verified builtins by path.
        builtins_dll = C.WinDLL(str(builtins[0]))
        # Retain the DLL search-directory handle until all compilation is done.
        _ = dll_directory, builtins_dll

        def bind(dll, name, argtypes, restype=C.c_int):
            fn = getattr(dll, name)
            fn.argtypes, fn.restype = argtypes, restype
            return fn

        error_string = bind(nvrtc, "nvrtcGetErrorString", [C.c_int], C.c_char_p)

        def nv(name, types, *args):
            code = bind(nvrtc, name, types)(*args)
            if code:
                raise RuntimeError(f"{name}: {code} {error_string(code).decode()}")

        major, minor = C.c_int(), C.c_int()
        nv("nvrtcVersion", [C.POINTER(C.c_int), C.POINTER(C.c_int)], C.byref(major), C.byref(minor))
        if (major.value, minor.value) != (12, 8):
            raise RuntimeError("NVRTC version mismatch")
        result["build"]["nvrtc_version"] = [major.value, minor.value]
        options = ["--std=c++20", "--gpu-architecture=sm_75", "--use_fast_math", "--include-path=" + str(include)]
        result["build"]["options"] = options
        source = request["source"]["text"].encode()
        if digest(source) != request["source"]["sha256"]:
            raise RuntimeError("Source transfer hash mismatch")
        (scratch / "oracle.cu").write_bytes(source)
        result["stage"] = "nvrtc_compile"
        program = C.c_void_p()
        nv("nvrtcCreateProgram", [C.POINTER(C.c_void_p), C.c_char_p, C.c_char_p, C.c_int, C.c_void_p, C.c_void_p],
           C.byref(program), source, b"oracle.cu", 0, None, None)
        try:
            for expr in request["source"]["symbols"].values():
                nv("nvrtcAddNameExpression", [C.c_void_p, C.c_char_p], program, expr.encode())
            argv = (C.c_char_p * len(options))(*(s.encode() for s in options))
            compile_code = bind(nvrtc, "nvrtcCompileProgram", [C.c_void_p, C.c_int, C.POINTER(C.c_char_p)])(program, len(argv), argv)

            def compiled_blob(kind):
                size = C.c_size_t()
                nv("nvrtcGet" + kind + "Size", [C.c_void_p, C.POINTER(C.c_size_t)], program, C.byref(size))
                if size.value > 2_000_000:
                    raise RuntimeError("Compiler output bound exceeded")
                buffer = C.create_string_buffer(size.value)
                nv("nvrtcGet" + kind, [C.c_void_p, C.c_void_p], program, buffer)
                return buffer.raw

            log = compiled_blob("ProgramLog").rstrip(b"\0").decode(errors="replace")
            result["build"]["compiler_log"] = log
            if compile_code:
                raise RuntimeError(f"nvrtcCompileProgram: {compile_code} {error_string(compile_code).decode()}")
            lowered = {}
            for key, expr in request["source"]["symbols"].items():
                name = C.c_char_p()
                nv("nvrtcGetLoweredName", [C.c_void_p, C.c_char_p, C.POINTER(C.c_char_p)], program, expr.encode(), C.byref(name))
                lowered[key] = name.value.decode()
            result["build"]["lowered_names"] = lowered
            result["build"]["artifacts"] = {}
            for kind, ext in (("PTX", "ptx"), ("CUBIN", "cubin")):
                data = compiled_blob(kind)
                if not data:
                    raise RuntimeError("Empty compiler artifact")
                path = scratch / ("oracle." + ext)
                path.write_bytes(data)
                result["build"]["artifacts"][ext] = {
                    "path": str(path), "bytes": len(data), "sha256": digest(data),
                    "base64": base64.b64encode(data).decode()}
            cubin = base64.b64decode(result["build"]["artifacts"]["cubin"]["base64"])
            ptx = base64.b64decode(result["build"]["artifacts"]["ptx"]["base64"]).decode().rstrip("\0")
            offset = ptx.index(".entry " + lowered["l1_uint8"] + "(")
            opening = ptx.index("{", offset)
            body = ptx[opening:ptx.index("\n}", opening)]
            diff_fma = [line.strip() for line in body.splitlines()
                        if "fma.rn.ftz.f32" in line and "0fBB808081" in line]
            if len(diff_fma) != 1:
                raise RuntimeError("Expected pinned fast-math uint8 diff FMA in PTX; revisit CPU model")
            result["build"]["uint8_diff_ptx_instruction"] = diff_fma[0]
        finally:
            nv("nvrtcDestroyProgram", [C.POINTER(C.c_void_p)], C.byref(program))

        result["stage"] = "cuda_driver"
        driver_path = Path(os.environ.get("WINDIR", "C:/Windows")) / "System32/nvcuda.dll"
        driver = C.WinDLL(str(driver_path))

        def cu(name, types, *args):
            code = bind(driver, name, types)(*args)
            if code:
                message = C.c_char_p()
                bind(driver, "cuGetErrorString", [C.c_int, C.POINTER(C.c_char_p)])(code, C.byref(message))
                raise RuntimeError(f"{name}: {code} " + (message.value.decode() if message.value else "unknown"))

        cu("cuInit", [C.c_uint], 0)
        version, device = C.c_int(), C.c_int()
        cu("cuDriverGetVersion", [C.POINTER(C.c_int)], C.byref(version))
        cu("cuDeviceGet", [C.POINTER(C.c_int), C.c_int], C.byref(device), 0)
        major, minor, name = C.c_int(), C.c_int(), C.create_string_buffer(128)
        cu("cuDeviceComputeCapability", [C.POINTER(C.c_int), C.POINTER(C.c_int), C.c_int], C.byref(major), C.byref(minor), device)
        cu("cuDeviceGetName", [C.c_char_p, C.c_int, C.c_int], name, len(name), device)
        result["host"]["driver"] = {"path": str(driver_path), "sha256": file_hash(driver_path),
                                    "api_version": version.value, "device_ordinal": 0,
                                    "device_name": name.value.decode(), "compute_capability": [major.value, minor.value]}
        if (major.value, minor.value) != (7, 5):
            raise RuntimeError("This bounded oracle is pinned to scanstation2 sm_75")
        context, module = C.c_void_p(), C.c_void_p()
        cu("cuCtxCreate_v2", [C.POINTER(C.c_void_p), C.c_uint, C.c_int], C.byref(context), 0, device)
        try:
            image = C.create_string_buffer(cubin)
            cu("cuModuleLoadData", [C.POINTER(C.c_void_p), C.c_void_p], C.byref(module), image)
            functions = {}
            for key, name in lowered.items():
                handle = C.c_void_p()
                cu("cuModuleGetFunction", [C.POINTER(C.c_void_p), C.c_void_p, C.c_char_p], C.byref(handle), module, name.encode())
                functions[key] = handle

            allocations = []

            def upload(values, ctype):
                host = (ctype * len(values))(*values)
                size = C.sizeof(host)
                if size > 1_000_000:
                    raise RuntimeError("Tiny oracle allocation bound")
                pointer = C.c_uint64()
                cu("cuMemAlloc_v2", [C.POINTER(C.c_uint64), C.c_size_t], C.byref(pointer), size)
                allocations.append(pointer)
                cu("cuMemcpyHtoD_v2", [C.c_uint64, C.c_void_p, C.c_size_t], pointer, host, size)
                return pointer

            def download(pointer, count, ctype):
                host = (ctype * count)()
                cu("cuMemcpyDtoH_v2", [C.c_void_p, C.c_uint64, C.c_size_t], host, pointer, C.sizeof(host))
                return list(host)

            def launch(key, blocks, args):
                pointers = (C.c_void_p * len(args))(*(C.addressof(a) for a in args))
                cu("cuLaunchKernel", [C.c_void_p, C.c_uint, C.c_uint, C.c_uint, C.c_uint, C.c_uint, C.c_uint,
                                       C.c_uint, C.c_void_p, C.POINTER(C.c_void_p), C.c_void_p],
                   functions[key], blocks, 1, 1, 256, 1, 1, 0, None, pointers, None)
                cu("cuCtxSynchronize", [])

            def free_all():
                while allocations:
                    cu("cuMemFree_v2", [C.c_uint64], allocations.pop())

            def l1_case(u8):
                n = 513
                targets = [(i * 127) % 256 if u8 else f32((i % 11 - 5) * .125) for i in range(n)]
                scale = f32(1 / n)
                factor = f32(1 / 255)
                values = [f32(f32(t * factor) + (i % 3 - 1) * .25) if u8 else
                          f32(t + (i % 3 - 1) * .25) for i, t in enumerate(targets)]
                values[0], targets[0] = -0.0, 0
                x, y = upload(values, C.c_float), upload(targets, C.c_ubyte if u8 else C.c_float)
                gradient = upload([0] * n, C.c_float)
                partial, loss = upload([0] * 3, C.c_float), upload([0], C.c_float)
                key = "l1_uint8" if u8 else "l1_float32"
                launch(key, 3, [x, y, gradient, partial, C.c_size_t(n), C.c_float(scale)])
                launch("l1_reduce", 1, [partial, loss, C.c_int(3), C.c_float(scale)])
                gradients = download(gradient, n, C.c_float)
                actual_loss = download(loss, 1, C.c_float)[0]
                # With --use_fast_math, inlined uint8 conversion may contract the
                # multiply/subtract. Record both CPU models and any sign changes.
                diff = [f32(v - (f32(t * factor) if u8 else t)) for v, t in zip(values, targets)]
                fused_diff = [f32(v - t * factor) if u8 else d for v, t, d in zip(values, targets, diff)]
                def expected(ds):
                    return [scale if d > 0 else -scale if d < 0 else 0 for d in ds]
                errors = {label: max(abs(a - b) for a, b in zip(gradients, expected(ds)))
                          for label, ds in (("separate_float32_ops", diff), ("contracted_multiply_subtract", fused_diff))}
                expected_loss = sum(abs(d) for d in diff) / n
                validation = {"cpu_loss": expected_loss, "loss_abs_error": abs(actual_loss - expected_loss),
                              "loss_tolerance": 2e-6, "gradient_errors_by_cpu_model": errors,
                              "gradient_tolerance": 1e-7,
                              "separate_ops_gradient_mismatches": sum(a != b for a, b in zip(gradients, expected(diff))),
                              "signed_zero_gradient": gradients[0]}
                model = "contracted_multiply_subtract" if u8 else "separate_float32_ops"
                validation["required_gradient_cpu_model"] = model
                validation["passed"] = (validation["loss_abs_error"] <= 2e-6 and errors[model] <= 1e-7 and
                                        gradients[0] == 0 and all(math.isfinite(v) for v in [actual_loss, *gradients]))
                case = {"name": key, "n": n, "blocks": 3, "threads": 256,
                        "input": values, "target": targets, "gradient": gradients,
                        "partial_sums": download(partial, 3, C.c_float), "loss": actual_loss,
                        "validation": validation}
                free_all()
                return case

            def adam_case(bits):
                n, attrs = 257, 3
                count = n * attrs
                initial = [f32((i % 17 - 8) * .125) for i in range(count)]
                gradients = [f32((i % 7 - 3) * .03125) for i in range(count)]
                frozen, crop = [0] * n, [0] * n
                frozen[0] = frozen[256] = crop[1] = crop[256] = 1
                frozen_scale, crop_scale = (0., f32(.1)) if bits == 16 else (.5, 0.)
                lr, beta1, beta2, eps = map(f32, (.001, .9, .999, 1e-15))
                packed_count = count * (4 if bits == 16 else 2)
                p, g = upload(initial, C.c_float), upload(gradients, C.c_float)
                packed, bounds = upload([0] * packed_count, C.c_ubyte), upload([0] * 8, C.c_float)
                f, c = upload(frozen, C.c_ubyte), upload(crop, C.c_ubyte)
                case = {"name": f"joint_adam_{bits}", "n_prims": n, "n_attr": attrs, "blocks": 2, "threads": 256,
                        "lr": lr, "beta1": beta1, "beta2": beta2, "eps": eps,
                        "initial_params": initial, "gradients": gradients, "frozen_mask": frozen,
                        "crop_mask": crop, "frozen_lr_scale": frozen_scale, "crop_lr_scale": crop_scale,
                        "initial_packed_and_bounds": "all_zero", "steps": []}
                previous, old_packed, old_bounds = initial[:], [0] * packed_count, [0.] * 8
                for step in range(1, 4):
                    bc1 = f32(1 / (1 - .9 ** step))
                    bc2 = f32(1 / math.sqrt(1 - .999 ** step))
                    launch(case["name"], 2, [p, packed, bounds, g, f, C.c_int(n), C.c_float(frozen_scale),
                                            c, C.c_int(n), C.c_float(crop_scale), C.c_int(n), C.c_int(attrs),
                                            *map(C.c_float, (lr, beta1, beta2, eps, bc1, bc2))])
                    params = download(p, count, C.c_float)
                    packed_bytes = download(packed, packed_count, C.c_ubyte)
                    bound_values = download(bounds, 8, C.c_float)
                    # Independent scalar recurrence decodes the previous observed
                    # quantized state. This checks update math, not codec bit parity.
                    codes = list(struct.unpack("<" + ("H" if bits == 16 else "B") * (count * 2), bytes(old_packed)))
                    expected, skipped = [], []
                    for cell in range(count):
                        row = cell // attrs
                        skip = (frozen[row] and frozen_scale == 0) or (crop[row] and crop_scale == 0)
                        skipped.append(bool(skip))
                        if skip:
                            expected.append(previous[cell])
                            continue
                        mm = old_bounds[(row // 256) * 4:(row // 256) * 4 + 4]
                        qmax = (1 << bits) - 1
                        u = mm[0] + (mm[1] - mm[0]) * codes[cell * 2] / qmax
                        s = mm[2] + (mm[3] - mm[2]) * codes[cell * 2 + 1] / qmax
                        sqrt_v = eps * math.expm1(s)
                        m = u * (sqrt_v + eps)
                        v = sqrt_v * sqrt_v
                        m = beta1 * m + f32(1 - beta1) * gradients[cell]
                        v = beta2 * v + f32(1 - beta2) * gradients[cell] ** 2
                        row_lr = lr * (frozen_scale if frozen[row] else 1) * (crop_scale if crop[row] else 1)
                        expected.append(previous[cell] - row_lr * bc1 * m / (math.sqrt(v) * bc2 + eps))
                    error = max(abs(a - b) for a, b in zip(params, expected))
                    unchanged = all(a == b for a, b, skip in zip(params, previous, skipped) if skip)
                    validation = {"cpu_param_max_abs_error": error, "cpu_param_abs_tolerance": 2e-6,
                                  "zero_lr_rows_unchanged": unchanged,
                                  "finite_params_and_bounds": all(math.isfinite(x) for x in params + bound_values)}
                    validation["passed"] = error <= 2e-6 and unchanged and validation["finite_params_and_bounds"]
                    case["steps"].append({"step": step, "bias_correction1_rcp": bc1, "bias_correction2_sqrt_rcp": bc2,
                                          "params": params, "packed_bytes": packed_bytes, "bounds": bound_values,
                                          "validation": validation})
                    previous, old_packed, old_bounds = params, packed_bytes, bound_values
                free_all()
                case["validation"] = {"passed": all(s["validation"]["passed"] for s in case["steps"]),
                                      "scope": "Scalar update recurrence against previous CUDA quantized state; finite bounds and exact zero-lr rows. No independent codec-byte equivalence claim."}
                return case

            result["stage"] = "kernel_execution"
            runs = []
            for repeat in range(2):
                cases = [l1_case(False), l1_case(True), adam_case(16), adam_case(8)]
                runs.append(cases)
            result["cases"] = runs[0]
            encoded_runs = [json.dumps(cases, sort_keys=True, separators=(",", ":"), allow_nan=False).encode() for cases in runs]
            result["repeat_sha256"] = [digest(data) for data in encoded_runs]
            result["repeat_equal"] = encoded_runs[0] == encoded_runs[1]
            result["numeric_findings"] = [{
                "case": "l1_uint8", "separate_float32_ops_gradient_mismatches": runs[0][1]["validation"]["separate_ops_gradient_mismatches"],
                "explanation": "Pinned fast-math PTX contracts uint8 conversion and subtraction into FMA. Rounded-equal inputs can yield a nonzero sign. Actual CUDA gradients are retained; an unfused host sign calculation is not the expected result for this build."}]
            passed = result["repeat_equal"] and all(case["validation"]["passed"] for case in result["cases"])
            result["status"] = "cuda_kernel_oracle_validated" if passed else "kernel_validation_failed"
            result["stage"] = "complete"
        finally:
            if module:
                cu("cuModuleUnload", [C.c_void_p], module)
            cu("cuCtxDestroy_v2", [C.c_void_p], context)
    except Exception as exc:
        result["status"] = "failed"
        result["error"] = {"type": type(exc).__name__, "message": str(exc)}
    result["not_validated"] = ["Full CUDA application", "Apple/Vulkan comparison", "Dense FP32 Adam equivalence",
                               "Tensor/stream wrappers", "Rasterization/backward", "Training/checkpoint parity"]
    (scratch / "result.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="Download isolated official dependencies and execute on scanstation2")
    args = parser.parse_args()
    source = prepare_source()
    if not args.run:
        print(json.dumps({"status": "prepared_in_memory_not_executed", "source_sha256": source["sha256"],
                          "pinned_ref": PIN, "symbols": source["symbols"]}, indent=2))
        return 0
    if "scanstation2" not in configured_aliases():
        parser.error("scanstation2 must be an explicit existing SSH alias")
    request = {"source": source, "packages": package_metadata()}
    worker = ("import json, sys\nfrom pathlib import Path\n" + inspect.getsource(remote_worker) +
              "\nrequest=json.loads(Path(sys.argv[1]).read_text())\n"
              "print(json.dumps(remote_worker(request, Path(sys.argv[1]).parent), allow_nan=False))\n")
    # A remote supervisor bounds the child even if an SSH client disconnects.
    bootstrap = """import json, pathlib, subprocess, sys, tempfile
scratch = pathlib.Path(tempfile.gettempdir()) / 'lfs-cuda-runtime-oracle-12.8.93-02f40876803a'
scratch.mkdir(exist_ok=True)
(scratch/'worker.py').write_text(WORKER)
(scratch/'request.json').write_text(json.dumps(REQUEST))
try:
    proc = subprocess.run([sys.executable, '-B', str(scratch/'worker.py'), str(scratch/'request.json')], capture_output=True, text=True, timeout=180)
    if proc.returncode:
        print(json.dumps({'status':'remote_worker_failed','exit_code':proc.returncode,'scratch':str(scratch),'stderr_tail':proc.stderr[-6000:]}))
    else:
        result = json.loads(proc.stdout)
        print(json.dumps(result, allow_nan=False))
except subprocess.TimeoutExpired:
    print(json.dumps({'status':'remote_worker_timeout','scratch':str(scratch),'timeout_seconds':180}))
"""
    # Windows OpenSSH/Python stdin need not use UTF-8. ASCII-escape source comments
    # so their original UTF-8 bytes survive transport and the source hash matches.
    payload = "WORKER=" + ascii(worker) + "\nREQUEST=" + ascii(request) + "\n" + bootstrap
    try:
        process = subprocess.run(["ssh", *SSH_OPTIONS, "scanstation2", 'python -c "import sys;exec(sys.stdin.read())"'],
                                 input=payload, capture_output=True, text=True, timeout=200)
        if process.returncode:
            result = {"status": "ssh_failed", "exit_code": process.returncode}
        else:
            result = json.loads(process.stdout)
    except (subprocess.TimeoutExpired, ValueError) as exc:
        result = {"status": "transport_failed", "error": type(exc).__name__}
    result["source_provenance"] = source
    result["controller_provenance"] = {"script_sha256": sha(Path(__file__).read_bytes()),
                                       "worker_sha256": sha(worker.encode()), "request_sha256": sha(json.dumps(request).encode()),
                                       "host_alias": "scanstation2", "download_limit_bytes": DOWNLOAD_LIMIT,
                                       "package_metadata": request["packages"],
                                       "remote_worker_timeout_seconds": 180, "ssh_timeout_seconds": 200}
    FIXTURE.parent.mkdir(parents=True, exist_ok=True)
    FIXTURE.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    previous = json.loads(EVIDENCE.read_text()) if EVIDENCE.exists() else {}
    # Keep the original bounded discovery, while the top-level status reflects
    # the authorized isolated dependency provision and actual execution.
    discovery = previous.get("initial_discovery", {k: v for k, v in previous.items() if k != "runtime_oracle"})
    evidence = {"schema_version": 2, "status": result["status"], "initial_discovery": discovery}
    evidence["runtime_oracle"] = {
        "status": result["status"], "captured_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "fixture_path": str(FIXTURE.relative_to(HERE.parent.parent)), "fixture_sha256": sha(FIXTURE.read_bytes()),
        "source_sha256": source["sha256"], "pinned_ref": PIN,
        "cases": [{"name": c["name"], "validation": c["validation"]} for c in result.get("cases", [])],
        "repeat_equal": result.get("repeat_equal"), "scratch": result.get("scratch"),
        "numeric_findings": result.get("numeric_findings", []),
        "error": result.get("error"), "not_validated": result.get("not_validated", [])}
    EVIDENCE.write_text(json.dumps(evidence, indent=2, allow_nan=False) + "\n")
    print(json.dumps(evidence["runtime_oracle"], indent=2))
    return 0 if result["status"] == "cuda_kernel_oracle_validated" else 2


if __name__ == "__main__":
    sys.exit(main())
