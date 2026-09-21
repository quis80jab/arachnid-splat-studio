import json,sys
from pathlib import Path
# SPDX-License-Identifier: GPL-3.0-or-later
# Authored Driver-API dispatch; no CPU tensor arithmetic or synthetic results.
def remote_cases(request, C, cu, upload, download, launch, free_all, scratch):
    import hashlib, json, struct, time
    def words_bytes(x): return struct.pack('<' + 'I' * len(x), *x)
    def digest(x): return hashlib.sha256(words_bytes(x)).hexdigest()
    def canonical(x): return json.dumps(x, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    def fv(x): return struct.unpack('<f', struct.pack('<I', x))[0]
    class Intrinsics(C.Structure):
        _fields_ = [(name, C.c_float) for name in ('fx', 'fy', 'cx', 'cy')]
    if C.sizeof(Intrinsics) != 16 or C.alignment(Intrinsics) != 4:
        raise RuntimeError('Authored host Intrinsics ABI mismatch')
    if len(request['inputs']) > 256 or request['bounds']['repeats'] != 2:
        raise ValueError('Workload bound')
    guard, canary, tail = request['guards'], request['canary'], request['tail_words']
    runs, timings, peak = [], [], 0
    for repeat in range(2):
        results = []
        for inp in request['inputs']:
            begin = time.perf_counter(); c = dict(inp); n = c['height'] * c['width']
            if n > 4096 or c['applications'] not in (1, 2): raise ValueError('Case bound')
            buffers, owned = {}, 0
            def alloc(name, words):
                nonlocal owned, peak
                owned += 4 * (len(words) + 2 * len(guard)); peak = max(peak, owned)
                if owned > request['bounds']['maximum_owned_device_bytes']:
                    raise ValueError('Owned device payload budget')
                base = upload(guard + words + guard, C.c_uint32)
                ptr = C.c_uint64(base.value + 4 * len(guard))
                buffers[name] = (base, ptr, len(words)); return ptr
            def read(name):
                _, ptr, count = buffers[name]
                return download(ptr, count, C.c_uint32) if count else []
            def execute(name, groups, args):
                launch(name, groups, args)
                c['launches'].append(dict(kernel=name, groups=groups, threads=256))
            normal = alloc('normal', c['normal_bits']); depth = alloc('depth', c['depth_bits'])
            alpha = alloc('alpha', c['alpha_bits']); roi = alloc('roi', c['roi_bits'])
            gn = alloc('grad_normal', c['seed_normal_bits']); gd = alloc('grad_depth', c['seed_depth_bits'])
            ga = alloc('grad_alpha', c['seed_alpha_bits']); loss = alloc('loss', [canary])
            g = (n + 255) // 256; c['groups'] = g
            workspace = alloc('workspace', [canary] * (6 + 6 * g + tail))
            finals, partials = workspace, C.c_uint64(workspace.value + 24)
            if partials.value % 8: raise ValueError('Binary64 partial alignment')
            camera = Intrinsics(*(fv(c[key + '_bits']) for key in ('fx', 'fy', 'cx', 'cy')))
            c.update(launches=[], host_actions=[], kernel_executed=0, wrapper_skip=0,
                     stats_authority=0, finals_authority=0, gradient_authority=0, loss_authority=0,
                     stats_partial_words=[canary] * (6 * g), finals_bits=[canary] * 6)
            suffix = '_weighted' if c['weighted'] else '_unweighted'
            pixel_weight = roi if c['weighted'] else C.c_uint64(0)
            valid = n > 0 and c['dtype'] == 0 and c['route'] < 2
            if not valid:
                c['wrapper_skip'] = 1
                c['host_actions'].append('Authored metadata skip: no source kernel or original host/native refusal executed. Device outputs retain initialization/seeds.')
                c['first_grad_normal_bits'] = read('grad_normal')
                c['first_grad_depth_bits'] = read('grad_depth')
                c['first_grad_alpha_bits'] = read('grad_alpha')
            else:
                for application in range(c['applications']):
                    if c['route'] == 0:
                        execute('stats' + suffix, g, [normal, depth, alpha, pixel_weight, partials,
                            camera, C.c_int(c['width']), C.c_int(c['height']), C.c_int(g)])
                        c['stats_partial_words'] = read('workspace')[6:6 + 6 * g]
                        execute('finalize_stats', 1, [partials, finals, C.c_int(g), C.c_float(fv(c['weight_bits']))])
                        c['stats_authority'] = 1; c['finals_authority'] = 1
                    else:
                        baseline = c['frozen_from_index']
                        if baseline >= len(results) or results[baseline]['finals_authority'] != 1:
                            raise ValueError('Frozen finals require previous actual CUDA result in this repeat')
                        words = results[baseline]['finals_bits']
                        host = (C.c_uint32 * 6)(*words)
                        cu('cuMemcpyHtoD_v2', [C.c_uint64, C.c_void_p, C.c_size_t], finals, host, 24)
                        c['finals_authority'] = 2
                        c['host_actions'].append('Authored frozen experiment: exact same-repeat CUDA finals copied, other rendered normals zeroed in prepared input; source grad/loss kernels unchanged. Not original wrapper execution.')
                    c['finals_bits'] = read('workspace')[:6]
                    execute('grad' + suffix, g, [normal, depth, alpha, pixel_weight, gn, gd, ga,
                        finals, partials, camera, C.c_int(c['width']), C.c_int(c['height']), C.c_int(g)])
                    execute('finalize_loss', 1, [partials, finals, loss, C.c_int(g)])
                    if application == 0:
                        c['first_grad_normal_bits'] = read('grad_normal')
                        c['first_grad_depth_bits'] = read('grad_depth')
                        c['first_grad_alpha_bits'] = read('grad_alpha')
                    c['gradient_authority'] = 1; c['loss_authority'] = 1
            c['grad_normal_bits'] = read('grad_normal'); c['grad_depth_bits'] = read('grad_depth')
            c['grad_alpha_bits'] = read('grad_alpha'); c['loss_bits'] = read('loss')
            c['workspace_after_words'] = read('workspace')
            c['loss_partial_words'] = c['workspace_after_words'][6:6 + 6 * g]
            c['padding_words'] = c['workspace_after_words'][6 + 6 * g:]
            c['readonly_after'] = {name: read(name) for name in ('normal', 'depth', 'alpha', 'roi')}
            c['guards'] = {name: {'prefix': download(base, len(guard), C.c_uint32),
                'suffix': download(C.c_uint64(ptr.value + count * 4), len(guard), C.c_uint32)}
                for name, (base, ptr, count) in buffers.items()}
            c['device_payload_sha256'] = {name: digest(read(name)) for name in buffers}
            c['output_sha256'] = {field: digest(c[field]) for field in request['array_fields']}
            c['kernel_executed'] = int(bool(c['launches']))
            results.append(c)
            timings.append(dict(repeat=repeat + 1, case=c['name'], synchronized_host_seconds=time.perf_counter() - begin))
            free_all()
            (scratch / 'partial-observations.json').write_text(json.dumps(dict(completed_runs=runs, current_repeat=repeat + 1,
                current_cases=results), sort_keys=True, separators=(',', ':'), allow_nan=False))
        runs.append(results)
    hashes = [hashlib.sha256(canonical(run)).hexdigest() for run in runs]
    return dict(runs=runs, cases=len(request['inputs']), repeat_sha256=hashes, repeat_equal=hashes[0] == hashes[1],
                repeat_authority='Actual observed raw words. Atomic equality is measured, not required.', timings=timings,
                timing_scope='Synchronized host timing includes dispatch and transfers; not a CUDA-event benchmark',
                peak_owned_device_payload_bytes=peak)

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
                raise RuntimeError("Verified cache required; downloads forbidden")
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

            result["stage"] = "kernel_execution"
            result.update(remote_cases(request,C,cu,upload,download,launch,free_all,scratch))
            result["status"] = "actual_cuda_executed_pending_offline_audit"
            result["stage"] = "complete"
        finally:
            if module:
                cu("cuModuleUnload", [C.c_void_p], module)
            cu("cuCtxDestroy_v2", [C.c_void_p], context)
    except Exception as exc:
        result["status"] = "failed"
        result["error"] = {"type": type(exc).__name__, "message": str(exc)}
    result["not_validated"] = request["not_validated"]
    progress = scratch / "partial-observations.json"
    if progress.is_file() and "runs" not in result:
        result["partial_observations"] = json.loads(progress.read_text())
    (scratch / "result.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return result

request_path=Path(sys.argv[1])
request=json.loads(request_path.read_text())
print(json.dumps(remote_worker(request,request_path.parent),allow_nan=False))
