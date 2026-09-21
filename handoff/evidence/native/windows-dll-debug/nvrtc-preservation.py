#!/usr/bin/env python3
"""Verify existing NVRTC artifacts and compile in memory; no GPU kernel/job."""
import ctypes as C
import hashlib
import json
import os
from pathlib import Path
import tempfile


def main():
    scratch = Path(tempfile.gettempdir()) / 'lfs-cuda-runtime-oracle-12.8.93-02f40876803a'
    previous = json.loads((scratch / 'result.json').read_text())
    dlls = previous['build']['dlls']
    for item in dlls:
        actual = hashlib.sha256(Path(item['path']).read_bytes()).hexdigest()
        if actual != item['sha256']:
            raise RuntimeError('Existing oracle DLL hash changed: ' + str(item['path']))
    directory = scratch / 'dependencies/nvidia/cuda_nvrtc/bin'
    with os.add_dll_directory(str(directory)):
        nvrtc = C.WinDLL(str(directory / 'nvrtc64_120_0.dll'))
        builtins = C.WinDLL(str(next(directory.glob('nvrtc-builtins64_128*.dll'))))
        def call(dll, name, types, *args):
            fn = getattr(dll, name)
            fn.argtypes, fn.restype = types, C.c_int
            rc = fn(*args)
            if rc:
                raise RuntimeError(f'{name}: {rc}')
        major, minor = C.c_int(), C.c_int()
        call(nvrtc, 'nvrtcVersion', [C.POINTER(C.c_int)] * 2, C.byref(major), C.byref(minor))
        program = C.c_void_p()
        source = b'extern "C" __global__ void windows_dll_smoke(float* out) { out[0] = 23.0f; }'
        call(nvrtc, 'nvrtcCreateProgram', [C.POINTER(C.c_void_p), C.c_char_p, C.c_char_p, C.c_int, C.c_void_p, C.c_void_p],
             C.byref(program), source, b'windows_dll_smoke.cu', 0, None, None)
        try:
            options = (C.c_char_p * 2)(b'--std=c++20', b'--gpu-architecture=compute_75')
            call(nvrtc, 'nvrtcCompileProgram', [C.c_void_p, C.c_int, C.POINTER(C.c_char_p)], program, 2, options)
            size = C.c_size_t()
            call(nvrtc, 'nvrtcGetPTXSize', [C.c_void_p, C.POINTER(C.c_size_t)], program, C.byref(size))
            if not 0 < size.value < 1024 * 1024:
                raise RuntimeError('PTX size outside smoke-test bound')
            ptx = C.create_string_buffer(size.value)
            call(nvrtc, 'nvrtcGetPTX', [C.c_void_p, C.c_void_p], program, ptx)
        finally:
            call(nvrtc, 'nvrtcDestroyProgram', [C.POINTER(C.c_void_p)], C.byref(program))
        driver = C.WinDLL('C:/Windows/System32/nvcuda.dll')
        version, count = C.c_int(), C.c_int()
        call(driver, 'cuInit', [C.c_uint], 0)
        call(driver, 'cuDriverGetVersion', [C.POINTER(C.c_int)], C.byref(version))
        call(driver, 'cuDeviceGetCount', [C.POINTER(C.c_int)], C.byref(count))
        print(json.dumps({'passed': True, 'nvrtcVersion': [major.value, minor.value],
                          'driverApiVersion': version.value, 'deviceCount': count.value,
                          'ptxBytes': size.value, 'ptxSha256': hashlib.sha256(ptx.raw).hexdigest(),
                          'oracleDllsHashUnchanged': dlls, 'gpuKernelExecuted': False,
                          'scope': 'compile-only preservation smoke; full parity oracle not rerun'}, indent=2))


if __name__ == '__main__':
    main()
