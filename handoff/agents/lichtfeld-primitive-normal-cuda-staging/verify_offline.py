#!/usr/bin/env python3
"""Stage-local CPU/static qualification only. Never imports a device runtime."""
import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
sys.dont_write_bytecode=True
from primitive_normal_common import *
from primitive_normal_source import prepare_source
import cuda_primitive_normal_reference as controller

def main():
    verify_sources();folder=ROOT/'verification'/datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ');folder.mkdir()
    commands=[]
    def run(name,argv):
        p=subprocess.run(list(map(str,argv)),cwd=ROOT,capture_output=True,text=True,encoding="utf-8",timeout=60,env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1','ASAN_OPTIONS':'detect_leaks=0:halt_on_error=1','UBSAN_OPTIONS':'halt_on_error=1:print_stacktrace=1'})
        (folder/(name+'.log')).write_bytes((p.stdout+p.stderr).encode('utf-8'))
        commands.append(dict(name=name,argv=list(map(str,argv)),exit=p.returncode,log=str(folder/(name+'.log'))))
        print(name,p.returncode,flush=True)
        if p.returncode:raise RuntimeError(name+' failed: '+p.stderr[-2000:]+p.stdout[-2000:])
        return p.stdout
    cc='/opt/homebrew/opt/llvm/bin/clang++';link='--ld-path=/Applications/Xcode.app/Contents/Developer/Toolchains/XcodeDefault.xctoolchain/usr/bin/ld'
    flags=[cc,'-std=c++23','-Wall','-Wextra','-Werror','-O1','-ffp-contract=off',link]
    code={p:sha(read_regular(ROOT/p)) for p in controller.OWNED_CODE}
    try:
        run('python-tests',[sys.executable,'-X','utf8','-B','-m','unittest','-v','test_primitive_normal_oracle','test_primitive_normal_file_identity'])
        for suffix,extra in [('',[]),('-sanitized',['-g','-fsanitize=address,undefined','-fno-omit-frame-pointer'])]:
            run('parser-compile'+suffix,flags+extra+['primitive_normal_fixture_test.cpp','-o',folder/('parser-test'+suffix)])
            run('parser-test'+suffix,[folder/('parser-test'+suffix)])
            run('parser-cli-compile'+suffix,flags+extra+['-DPRIMITIVE_NORMAL_CUDA_PARSER_ONLY','mac_primitive_normal_cuda_test.cpp','-o',folder/('parser-cli'+suffix)])
            # Independent writer -> native parser interoperability, explicitly synthetic.
            from test_primitive_normal_oracle import mock_case
            from primitive_normal_audit import binary_fixture
            _,case=mock_case()
            for key in META[-3:]:case[key]=0
            data=binary_fixture([case],1,'1'*64,'2'*64,'3'*64,True)
            binary=folder/('parser-interoperability'+suffix+'.synthetic.bin');binary.write_bytes(data)
            run('parser-cli'+suffix,[folder/('parser-cli'+suffix),'--synthetic-parser-only',binary,sha(data),'1'*64,'2'*64,'3'*64,'1','synthetic'])
        original=json.loads((ROOT/'reviewed/primitive-verification.json').read_text(encoding='utf-8'))['commands']
        full=next(c['command'] for c in original if c['name']=='mac_primitive_normal_test.cpp.syntax')
        full=[a for a in full if not a.startswith('-I/Users/ben/work/lichtfeld-primitive-normal-staging') and not a.endswith('/mac_primitive_normal_test.cpp')]
        full+=['-I'+str(ROOT/'reviewed'),'-I'+str(ROOT),'-ffp-contract=off']
        run('native-comparator-syntax',full+['-DPRIMITIVE_NORMAL_CUDA_SYNTAX_ONLY',ROOT/'mac_primitive_normal_cuda_test.cpp'])
        full.remove('-fsyntax-only')
        for suffix,extra in [('',[]),('-sanitized',['-O1','-g','-fsanitize=address,undefined','-fno-omit-frame-pointer'])]:
            run('independent-cpu-compile'+suffix,full+[link,'-DPRIMITIVE_NORMAL_CPU_ONLY',*extra,ROOT/'reviewed/independent_primitive_normal_test.cpp','-o',folder/('independent-cpu'+suffix)])
            run('independent-cpu'+suffix,[folder/('independent-cpu'+suffix),'--cpu-only'])
        run('parser-linkage',['/usr/bin/otool','-L',folder/'parser-test'])
        run('independent-cpu-linkage',['/usr/bin/otool','-L',folder/'independent-cpu'])
        # Offline Clang CUDA frontend syntax only, with declared vector/builtin
        # substitutes. This is NOT an NVRTC compile or proof of CUDA vector ABI.
        shim=folder/'cuda-syntax-shim';(shim/'cuda/std').mkdir(parents=True)
        (shim/'cuda/std/cstdint').write_bytes(b'namespace cuda {namespace std {using uint64_t=unsigned long long;}}\n')
        (shim/'builtins.hpp').write_text('''#define __device__ __attribute__((device))
#define __host__ __attribute__((host))
#define __global__ __attribute__((global))
struct float3 {float x,y,z;};struct alignas(16) float4 {float x,y,z,w;};
struct uint3 {unsigned x,y,z;};extern __device__ const uint3 blockIdx,blockDim,threadIdx;
__device__ float expf(float);__device__ float fminf(float,float);__device__ float fmaxf(float,float);
__device__ unsigned __ballot_sync(unsigned,bool);
''',encoding='utf-8',newline='\n')
        (folder/'extracted.cu').write_bytes(prepare_source()['text'].encode('utf-8'))
        run('cuda-frontend-syntax-substitute-headers',[cc,'-x','cuda','--target=x86_64-linux-gnu','--cuda-device-only','--cuda-gpu-arch=sm_75','-nocudainc','-nocudalib','-std=c++20','-Wall','-Wextra','-Werror','-Wno-unused-parameter','-Wno-unused-variable','-fsyntax-only','-include',shim/'builtins.hpp','-I'+str(shim),folder/'extracted.cu'])
        verify_sources()
        if code!={p:sha(read_regular(ROOT/p)) for p in controller.OWNED_CODE}:raise ValueError('Code changed during checks')
        result=dict(passed=True,cuda_executed=False,apple_executed=False,central_build=False,remote_executed=False,
          synthetic_parser_tests=True,cuda_frontend_uses_substitute_headers=True,nvrtc_compile=False,
          source_sha256=prepare_source()['sha256'],code_sha256=code,commands=commands,evidence=str(folder))
    except Exception as exc:
        result=dict(passed=False,error=str(exc),commands=commands,evidence=str(folder));raise
    finally:
        (folder/'verification.json').write_bytes(canonical(result)+b'\n')
        (ROOT/'verification/offline-verification.json').write_bytes(canonical(result)+b'\n')
    manifest(folder)
    print(json.dumps(dict(passed=True,evidence=str(folder)),indent=2))
if __name__=='__main__':main()
