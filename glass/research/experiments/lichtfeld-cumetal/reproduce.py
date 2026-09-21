#!/usr/bin/env python3
"""Replay with existing local dependencies; default checks retained binaries.
Use --compile to also rebuild and reconfirm the expected compatibility failures.
Every replay gets new artifacts/logs; original evidence is retained. No downloads.
"""
import argparse,datetime,hashlib,json,os,pathlib,subprocess,time
from collect import collect
ROOT=pathlib.Path(__file__).resolve().parent
parser=argparse.ArgumentParser();parser.add_argument('--compile',action='store_true');args=parser.parse_args()
pin=json.loads((ROOT/'artifacts/provenance.json').read_text())
lf=pathlib.Path(pin['lichtfeld_root'])
digest=lambda p:hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
assert subprocess.check_output(['git','-C',str(lf),'rev-parse','HEAD'],text=True).strip()==pin['lichtfeld_commit']
for name,expected in pin['source_sha256'].items():assert digest(lf/name)==expected,name
assert digest(ROOT.parent/'cumetal/build/cumetalc')==pin['cumetalc_sha256']
if 'cumetal_runtime_sha256' in pin:
    assert digest(ROOT.parent/'cumetal/build/libcumetal.dylib')==pin['cumetal_runtime_sha256']
stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
base=ROOT/'replays'/stamp;logs=base/'logs';artifacts=base/'artifacts'
logs.mkdir(parents=True);artifacts.mkdir()
records=[json.loads(x) for x in (ROOT/'logs/commands.jsonl').read_text().splitlines()]
names=['stock-adam-device','stock-pruning-device','adam-min-port-device','stock-pruning-host',
       'exact-pruning-cuda-compile','stock-metallib-host-compile','stock-pruning-host-cxx20-opt'] if args.compile else []
names+=['exact-pruning-cuda-run','stock-metallib-run']
output_map={}
for name in names:
    record=next(x for x in records if x['name']==name)
    cmd=list(record['argv'])
    if '-o' in cmd:
        old=cmd[cmd.index('-o')+1];new=str(artifacts/pathlib.Path(old).name)
        output_map[old]=new
    cmd=[output_map.get(x,x) for x in cmd]
    env={k:v for k,v in os.environ.items() if not k.startswith('CUMETAL_')}
    scoped=dict(record['environment_overrides'])
    for key,folder in [('CUMETAL_CACHE_DIR','cache'),('CLANG_MODULE_CACHE_PATH','modules'),('TMPDIR','tmp')]:
        (artifacts/folder).mkdir(exist_ok=True);scoped[key]=str(artifacts/folder)
    scoped['LICHTFELD_CXX20_LOG']=str(logs/'clang-cxx20-invocations.jsonl');env.update(scoped)
    start=time.monotonic();print('+ '+name,flush=True)
    with (logs/(name+'.log')).open('w') as f:
        done=subprocess.run(cmd,cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT,timeout=180)
    saved={'name':name,'argv':cmd,'cwd':str(ROOT),'environment_overrides':scoped,
           'exit_code':done.returncode,'expected_exit_code':record['exit_code'],
           'wall_seconds':time.monotonic()-start,'log':str(logs/(name+'.log'))}
    with (logs/'commands.jsonl').open('a') as f:f.write(json.dumps(saved)+'\n')
    assert done.returncode==record['exit_code'],f'Outcome changed; inspect {name} in {logs}'
    text=(logs/(name+'.log')).read_text()
    expected_error={'stock-adam-device':'__nv_min','adam-min-port-device':'__nv_fast_logf',
                    'stock-pruning-host':"unknown type name 'consteval'",
                    'stock-pruning-host-cxx20-opt':'lfs::core::getCurrentCUDAStream()'}.get(name)
    if expected_error:assert expected_error in text,f'Failure changed: {name}'
result=collect(logs)
(logs/'gpu-results.json').write_text(json.dumps(result,indent=2)+'\n')
print('PASS: bounded real production kernels on Apple GPU; full app and Adam remain unqualified.')
print(logs/'gpu-results.json')
