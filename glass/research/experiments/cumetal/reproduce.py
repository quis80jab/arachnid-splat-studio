#!/usr/bin/env python3
"""Run only in this isolated experiment; no global installs or settings changes.
Full: python3 reproduce.py
Quick review (~1s with existing binaries): python3 reproduce.py --run-only --quick
"""
import argparse,datetime,hashlib,json,os,subprocess,sys,time
from pathlib import Path
from collect_results import collect
ROOT=Path(__file__).resolve().parent
PIN='a67d5d31f517e6d41558baf09a5ca23ff593eeb3'
p=argparse.ArgumentParser();p.add_argument('--run-only',action='store_true');p.add_argument('--quick',action='store_true');p.add_argument('--reexport-tank',action='store_true');a=p.parse_args()
stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
logs=ROOT/'logs'/('repro-'+stamp);logs.mkdir(parents=True,exist_ok=False)
env=dict(os.environ)
for k in list(env):
    if k.startswith('CUMETAL_'):del env[k]
scoped={'CUMETAL_TRACE_GPU':'1','CUMETAL_ENABLE_LLMC_CPU_EMULATION':'0','CUMETAL_DISABLE_LLMC_EMULATION':'1','CUMETAL_MSL_MATH_MODE':'safe','CUMETAL_CACHE_DIR':str(ROOT/'artifacts/cache'),'CLANG_MODULE_CACHE_PATH':str(ROOT/'artifacts/module-cache'),'TMPDIR':str(ROOT/'artifacts/repro-tmp')}
env.update(scoped)
for name in ['cache','module-cache','repro-tmp']: (ROOT/'artifacts'/name).mkdir(parents=True,exist_ok=True)
def run(name,cmd,timeout=300):
    start=time.monotonic(); log=logs/(name+'.log')
    print('+',name,flush=True)
    with log.open('w') as f:r=subprocess.run(cmd,cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT,timeout=timeout)
    with (logs/'commands.jsonl').open('a') as f:f.write(json.dumps({'command':cmd,'cwd':str(ROOT),'environment_overrides':scoped,'exit_code':r.returncode,'wall_seconds':time.monotonic()-start,'log':str(log),'utc':datetime.datetime.now(datetime.timezone.utc).isoformat()})+'\n')
    if r.returncode:raise RuntimeError(f'{name} failed ({r.returncode}): {log}')
if not a.run_only:
    if not (ROOT/'source/.git').exists():
        run('clone',['git','clone','--depth','1','https://github.com/Lulzx/cuda-metal','source'])
        run('fetch-pin',['git','-C','source','fetch','--depth','1','origin',PIN])
        run('pin',['git','-C','source','checkout','--detach',PIN])
    actual=subprocess.check_output(['git','-C','source','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    if actual!=PIN:raise RuntimeError('Source pin changed; refusing to reset an existing clone')
    if subprocess.check_output(['git','-C','source','diff','--stat'],cwd=ROOT,text=True).strip():raise RuntimeError('Source clone has a diff; review it before reproduction')
    run('submodule',['git','-C','source','submodule','update','--init','--depth','1'])
    run('configure',['cmake','-S','source','-B','build','-DCMAKE_BUILD_TYPE=Release','-DCUMETAL_BUILD_TESTS=OFF','-DCUMETAL_ENABLE_BINARY_SHIM=OFF','-DLLVM_DIR=/opt/homebrew/opt/llvm/lib/cmake/llvm'])
    run('build',['cmake','--build','build','--target','cumetalc','cumetal_runtime','-j2'],timeout=600)
    for name,src in [('vector','source/samples/vectorAdd/vectorAdd.cu'),('deproject','src/deproject.cu'),('reduction','src/row_sum.cu')]:
        out={'vector':'vectorAdd','deproject':'deproject','reduction':'row_sum'}[name]
        run(name+'-compile',['build/cumetalc',src,'--save-temps','--fmad=false','--cuda-clang','/opt/homebrew/opt/llvm/bin/clang++','-o','artifacts/'+out])
    run('direct-metal-compile',['xcrun','metal','-std=metal3.1','-fno-fast-math','-ffp-contract=off','-c','src/deproject.metal','-o','artifacts/direct.air'])
    run('direct-metallib',['xcrun','metallib','artifacts/direct.air','-o','artifacts/direct.metallib'])
    run('direct-host-compile',['/usr/bin/clang++','-std=c++17','-O2','-ffp-contract=off','-fno-vectorize','-fno-slp-vectorize','-fobjc-arc','src/direct_metal.mm','-framework','Foundation','-framework','Metal','-o','artifacts/direct_metal'])
if a.reexport_tank or not (ROOT/'artifacts/tank/metadata.json').exists():run('tank-export',['node','src/export_tank.mjs'])
meta=json.loads((ROOT/'artifacts/tank/metadata.json').read_text())
for name,key in [('depth.u16le','raw_depth_sha256'),('depth.f32','float_depth_sha256'),('depth.params','params_sha256')]:
    if hashlib.sha256((ROOT/'artifacts/tank'/name).read_bytes()).hexdigest()!=meta[key]:raise RuntimeError('Real fixture hash mismatch: '+name)
run('load-before',['sysctl','-n','vm.loadavg'])
run('vector-run',['artifacts/vectorAdd'])
if not a.quick:
    run('deproject-run',['artifacts/deproject'])
    run('direct-run',['artifacts/direct_metal',str(ROOT/'artifacts/direct.metallib')])
run('tank-cumetal-run',['artifacts/deproject','artifacts/tank/depth'])
run('tank-direct-run',['artifacts/direct_metal',str(ROOT/'artifacts/direct.metallib'),'artifacts/tank/depth'])
if not a.quick:run('reduction-run',['artifacts/row_sum'])
run('load-after',['sysctl','-n','vm.loadavg'])
result=collect(logs,ROOT,a.quick)
result['reproduction_commands']=str(logs/'commands.jsonl')
result['wall_time_concurrent_load']=True
(logs/'results.json').write_text(json.dumps(result,indent=2)+'\n')
print('PASS: numerical and per-kernel GPU provenance gates. Results:',logs/'results.json')
