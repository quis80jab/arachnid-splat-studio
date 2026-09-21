import json,sys
from pathlib import Path
def remote_cases(request,C,cu,upload,download,launch,free_all):
    """Injected scaffold: no CPU loss, gradient or expected-output arithmetic."""
    import hashlib
    import json
    import struct
    import time
    def fv(word): return struct.unpack('<f',struct.pack('<I',word))[0]
    def digest(words): return hashlib.sha256(struct.pack('<'+'I'*len(words),*words)).hexdigest()
    runs,timings=[],[]
    guard=request['guards']
    for repeat in range(2):
        results=[]
        for inp in request['inputs']:
            start=time.perf_counter();c=dict(inp);n=c['n'];mode=c['mode'];buffers={}
            c.update(launches=[],wrapper_actions=[],photo_authority=0,gradient_authority=0,loss_authority=0,prepared_authority=0)
            def alloc(name,words):
                ptr=upload(words+guard,C.c_uint32);buffers[name]=(ptr,len(words),words);return ptr
            def read(name):
                ptr,count,_=buffers[name];return download(ptr,count,C.c_uint32) if count else []
            def execute(key,blocks,args):
                launch(key,blocks,args);c['launches'].append({'kernel':key,'blocks':blocks,'threads':256})
            def fill(name,word):
                ptr,count,_=buffers[name]
                if count: cu('cuMemsetD32_v2',[C.c_uint64,C.c_uint,C.c_size_t],ptr,word,count)
            mask=alloc('mask',c['mask_words']);roi=alloc('roi',c['roi_bits']);alpha=alloc('alpha',c['alpha_bits'])
            photo=alloc('photo',[0x41f80000]*n);gradient=alloc('gradient',[0x42140000]*n);loss=alloc('loss',[0x42240000])
            groups=min((n+255)//256,1024);partial=alloc('partial',[0x421c0000]*groups)
            prepared=alloc('prepared',c['mask_words'] if c['operation']==2 else [])
            image=alloc('image',c['image_gradient_bits']);bg=alloc('background',c['background_bits'])
            null=C.c_uint64(0);rp=roi if c['has_roi'] else null
            if not n:
                c['wrapper_actions'].append('n<=0 authored launch-wrapper skip; initialized output canaries retained; no CUDA kernel')
            elif c['operation']==0:
                dtype='float' if c['dtype']==0 else 'uint8_t'
                if c['has_mask'] and mode in (1,2,3):
                    execute('photo_'+dtype,(n+255)//256,[mask,rp,photo,C.c_int(n),C.c_int(mode==3)])
                    c['photo_authority']=1
                    if mode!=3 and not c['has_roi']:
                        c['wrapper_actions'].append('direct fused photo kernel exercised; real Tensor wrapper would return original mask when ROI absent')
                else:
                    if c['has_roi']:
                        cu('cuMemcpyDtoD_v2',[C.c_uint64,C.c_uint64,C.c_size_t],photo,roi,n*4);c['photo_authority']=3
                    else: fill('photo',0x3f800000);c['photo_authority']=2
                    c['wrapper_actions'].append('photo absent/ROI-only tensor materialized by scaffold for Foundation comparison')
                term=c['has_mask'] and c['has_alpha'] and mode in (1,3,4)
                scale=fv(c['weight_bits'] if mode==4 else c['scale_bits'])
                if term and (mode==4 or scale!=0):
                    args=[alpha,mask,rp,gradient,partial,C.c_int(n)]
                    if mode in (1,3):
                        args += [C.c_float(fv(c['power_bits'])),C.c_float(scale/n),C.c_int(mode==3)]
                        execute('opacity_'+dtype,groups,args)
                    else: execute('alpha_'+dtype,groups,args+[C.c_float(scale/n)])
                    execute('reduce',1,[partial,loss,C.c_int(groups),C.c_float(scale),C.c_int(n)])
                    c['gradient_authority']=c['loss_authority']=1
                else:
                    fill('gradient',0);fill('loss',0);c['gradient_authority']=c['loss_authority']=2
                    c['wrapper_actions'].append('opacity scale-zero wrapper memset' if term else 'absent auxiliary term materialized as zeros by scaffold')
            elif c['operation']==1:
                key='background_image' if c['background_kind'] else 'background_chw' if not c['layout'] else 'background_hwc_vec' if c.get('vectorized') else 'background_hwc'
                execute(key,(n+255)//256,[image,bg,gradient,C.c_int(c['height']),C.c_int(c['width'])]);c['gradient_authority']=1
                c['wrapper_actions'].append('explicit scalar/vectorized entry selection; all allocations aligned, original pointer-alignment wrapper not executed')
            else:
                c['prepared_authority']=3
                if c['invert']:
                    execute('invert',(n+255)//256,[prepared,C.c_size_t(n)]);c['prepared_authority']=1
                threshold=fv(c['threshold_bits'])
                if threshold>0:
                    execute('threshold',(n+255)//256,[prepared,C.c_size_t(n),C.c_float(threshold)]);c['prepared_authority']=1
                c['wrapper_actions'].append('normalized FP32 inversion/positive-threshold primitives only; no Camera/Pipeline Tensor normalization, clamp, byte conversion or geometry')
            for field,name in (('photo_bits','photo'),('gradient_bits','gradient'),('loss_bits','loss'),('partial_bits','partial'),('prepared_bits','prepared')):
                c[field]=read(name)
            c['guards']={name:download(ptr,count+len(guard),C.c_uint32)[count:] for name,(ptr,count,_) in buffers.items()}
            c['readonly_unchanged']={name:read(name)==initial for name,(ptr,_,initial) in buffers.items() if name in ('mask','roi','alpha','image','background')}
            c['kernel_executed']=int(bool(c['launches']))
            c['output_sha256']={field:digest(c[field]) for field in request['array_fields']}
            results.append(c);free_all()
            timings.append({'repeat':repeat+1,'case':c['name'],'synchronized_wall_seconds':time.perf_counter()-start})
        runs.append(results)
    blobs=[json.dumps(run,sort_keys=True,separators=(',',':'),allow_nan=False).encode() for run in runs]
    return {'runs':runs,'repeat_sha256':[hashlib.sha256(b).hexdigest() for b in blobs],
            'repeat_equal':blobs[0]==blobs[1],'timings':timings,
            'timing_scope':'synchronized host allocations/transfers/dispatch, not kernel benchmark'}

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
            result.update(remote_cases(request,C,cu,upload,download,launch,free_all))
            result["status"] = "actual_cuda_executed_pending_local_audit"
            result["stage"] = "complete"
        finally:
            if module:
                cu("cuModuleUnload", [C.c_void_p], module)
            cu("cuCtxDestroy_v2", [C.c_void_p], context)
    except Exception as exc:
        result["status"] = "failed"
        result["error"] = {"type": type(exc).__name__, "message": str(exc)}
    result["not_validated"] = request["not_validated"]
    (scratch / "result.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return result

request=json.loads(Path(sys.argv[1]).read_text())
print(json.dumps(remote_worker(request,Path(sys.argv[1]).parent),allow_nan=False))
