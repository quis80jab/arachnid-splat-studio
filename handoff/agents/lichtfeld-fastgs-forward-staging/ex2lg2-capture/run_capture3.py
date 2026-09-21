#!/usr/bin/env python3
"""Local runner: read-only RTX2080 admission preflight, one SSH transport of the probe (cache-only NVRTC), result + table retention. No retry."""
import datetime,hashlib,importlib.util,json,subprocess,sys,base64,zlib
from pathlib import Path
H=Path(__file__).resolve().parent
SSH=['-o','BatchMode=yes','-o','StrictHostKeyChecking=yes','-o','ConnectTimeout=5','-o','ConnectionAttempts=1','-o','UpdateHostKeys=no','-o','ControlMaster=no','-o','ControlPath=none','-o','ForwardAgent=no','-o','ClearAllForwardings=yes','-o','PermitLocalCommand=no']
cmd=['ssh',*SSH,'scanstation2','python -c "import sys;exec(sys.stdin.read())"']
out=H/'attempt3';out.mkdir(exist_ok=False)
spec=importlib.util.spec_from_file_location('adm',H/'windows_ui_admission.py');adm=importlib.util.module_from_spec(spec);spec.loader.exec_module(adm)
pre=subprocess.run(cmd,input=(H/'windows_ui_admission.py').read_text(),capture_output=True,text=True,timeout=12)
(out/'preflight.txt').write_text(pre.stdout);pf=json.loads(pre.stdout);allowed,reasons=adm.decision(pf)
if not allowed:print('BLOCKED',reasons);sys.exit(2)
req=json.loads((H/'request3.json').read_text())
stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
payload='WORKER='+ascii((H/'worker3.py').read_text())+'\nREQUEST='+ascii(req)+'\nSCRATCH_NAME='+ascii('lfs-cuda-ex2lg2-probe3-'+stamp)+'\n'+(H/'bootstrap.py').read_text()
(H/'GRANTS.jsonl').open('a').write(json.dumps(dict(granted_by='C05 FastGS forward oracle worker (Claude Code session)',granted_at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),request_sha256=hashlib.sha256((H/'request3.json').read_bytes()).hexdigest(),preflight=pf['gpu']))+'\n')
print('CAPTURE: one cache-only NVRTC ex2/lg2 probe on scanstation2, bounded 120 s',flush=True)
r=subprocess.run(cmd,input=payload,capture_output=True,text=True,timeout=140)
(out/'remote-stdout.json').write_text(r.stdout);(out/'remote-stderr.txt').write_text(r.stderr)
if r.returncode:print('SSH failed',r.returncode,r.stderr[-500:]);sys.exit(2)
res=json.loads(r.stdout);summary={k:v for k,v in res.items() if k not in ('tables','build')}
summary['build']={k:v for k,v in res.get('build',{}).items() if k!='artifacts'}
if 'tables' in res:
    for key,row in res['tables'].items():
        if 'zlib_base64' not in row: continue
        raw=zlib.decompress(base64.b64decode(row['zlib_base64']));assert hashlib.sha256(raw).hexdigest()==row['sha256'] and len(raw)==res['table_entries']*4
        (out/(key+'_sm75.f32')).write_bytes(raw)
    summary['tables']={k:{x:v[x] for x in ('sha256','zlib_bytes')} for k,v in res['tables'].items()}
    for ext,row in res.get('build',{}).get('artifacts',{}).items():(out/('probe.'+ext)).write_bytes(base64.b64decode(row['base64']))
(out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary,indent=2)[:3000])
