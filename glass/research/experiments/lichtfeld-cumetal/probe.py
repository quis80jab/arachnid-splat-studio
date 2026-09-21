#!/usr/bin/env python3
"""Bounded LichtFeld/CuMetal evidence; all writes confined to this directory."""
import datetime, hashlib, json, os, pathlib, subprocess, sys, time

ROOT = pathlib.Path(__file__).resolve().parent
LF = pathlib.Path('/Users/ben/dev/arachnid-lichtfeld')
CM = ROOT.parent / 'cumetal'
CLANG = '/opt/homebrew/opt/llvm/bin/clang++'
INCLUDES = [LF/'src', LF/'src/core/include', LF/'src/training/include',
            LF/'src/training/kernels', LF/'src/training/rasterization/fastgs/optimizer/include',
            LF/'src/training/rasterization/fastgs/rasterization/include',
            LF/'src/training/rasterization/fastgs/utils']
SCOPED = {'CUMETAL_TRACE_GPU':'1','CUMETAL_ENABLE_LLMC_CPU_EMULATION':'0',
          'CUMETAL_DISABLE_LLMC_EMULATION':'1','CUMETAL_MSL_MATH_MODE':'safe',
          'CUMETAL_CACHE_DIR':str(ROOT/'artifacts/cache'),
          'CLANG_MODULE_CACHE_PATH':str(ROOT/'artifacts/module-cache'),
          'TMPDIR':str(ROOT/'artifacts/tmp'), 'PYTHONDONTWRITEBYTECODE':'1',
          'CMAKE_BUILD_PARALLEL_LEVEL':'2'}
for name in ('cache','module-cache','tmp'): (ROOT/'artifacts'/name).mkdir(parents=True,exist_ok=True)
ENV = {k:v for k,v in os.environ.items() if not k.startswith('CUMETAL_')}
ENV.update(SCOPED)

def sha(p): return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()

def run(name,cmd,timeout=180):
    log=ROOT/'logs'/(name+'.log')
    if log.exists(): raise RuntimeError('Refuse overwrite: '+str(log))
    start=time.monotonic()
    print('+ '+name,flush=True)
    with log.open('w') as f:
        try:
            r=subprocess.run([str(x) for x in cmd],cwd=ROOT,env=ENV,stdout=f,stderr=subprocess.STDOUT,timeout=timeout)
            rc=r.returncode
        except subprocess.TimeoutExpired:
            f.write('\nTIMEOUT\n'); rc=124
    record={'name':name,'argv':[str(x) for x in cmd],'cwd':str(ROOT),'environment_overrides':SCOPED,
            'removed_environment_prefixes':['CUMETAL_'],'exit_code':rc,
            'wall_seconds':time.monotonic()-start,'log':str(log),
            'utc':datetime.datetime.now(datetime.timezone.utc).isoformat()}
    with (ROOT/'logs/commands.jsonl').open('a') as f: f.write(json.dumps(record)+'\n')
    print(json.dumps(record),flush=True)
    print(log.read_text()[-5000:],flush=True)
    return rc

def compile_cmd(source,output):
    return [CM/'build/cumetalc',source,'--save-temps','--fmad=false',
            '--cuda-clang',CLANG,*[v for p in INCLUDES for v in ('-I',p)],'-o',output]

def snapshot():
    if (ROOT/'artifacts/provenance.json').exists():
        raise RuntimeError('Original snapshot exists; use reproduce.py for a new replay')
    entries={}
    selected=['AGENTS.md','src/training/kernels/pruning_kernels.cu',
              'src/training/kernels/pruning_kernels.hpp','src/training/kernels/kernel_stream.hpp',
              'src/training/rasterization/fastgs/optimizer/src/adam_api.cu',
              'src/training/rasterization/fastgs/optimizer/include/adam_api.h',
              'src/training/rasterization/fastgs/optimizer/include/adam_kernels.cuh',
              'src/training/rasterization/fastgs/optimizer/include/optimizer_config.h',
              'src/training/rasterization/fastgs/utils/utils.h',
              'src/training/include/lfs/training/joint_adam_codec.cuh',
              'src/training/include/lfs/core/warp_reduce.cuh',
              'src/core/include/core/cuda_error.hpp','src/core/include/core/cuda_safe_format.hpp',
              'src/core/include/core/source_site.hpp','src/core/include/core/export.hpp',
              'src/core/include/core/tensor_fwd.hpp','src/core/tensor/internal/cuda_stream_context.hpp']
    for name in selected:
        p=LF/name; out=ROOT/'snapshot'/name
        out.parent.mkdir(parents=True,exist_ok=True);out.write_bytes(p.read_bytes())
        entries[name]=sha(p)
    query=lambda p,*args:subprocess.check_output(['git','-C',str(p),*args],text=True).strip()
    provenance={'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
                'lichtfeld_root':str(LF),'lichtfeld_commit':query(LF,'rev-parse','HEAD'),
                'lichtfeld_dirty_before':query(LF,'status','--short'),
                'cumetal_commit':query(CM/'source','rev-parse','HEAD'),
                'cumetal_status':query(CM/'source','status','--short'),
                'cumetalc_sha256':sha(CM/'build/cumetalc'), 'source_sha256':entries,
                'read_only_lichtfeld_source':True,'max_parallel_jobs':2}
    (ROOT/'artifacts/provenance.json').write_text(json.dumps(provenance,indent=2)+'\n')

if __name__ == '__main__':
    if sys.argv[1:] == ['stock']:
        snapshot()
        run('environment',['/bin/sh','-c','uname -a; /opt/homebrew/opt/llvm/bin/clang++ --version; xcrun --find metal; sysctl -n machdep.cpu.brand_string'])
        run('stock-adam-device',compile_cmd(LF/'src/training/rasterization/fastgs/optimizer/src/adam_api.cu',ROOT/'artifacts/stock-adam.metallib'))
        run('stock-pruning-device',compile_cmd(LF/'src/training/kernels/pruning_kernels.cu',ROOT/'artifacts/stock-pruning.metallib'))
