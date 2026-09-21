import hashlib,json,pathlib,shutil,subprocess,sys,tempfile
scratch=pathlib.Path(tempfile.gettempdir())/SCRATCH_NAME
scratch.mkdir(exist_ok=False)
cache=pathlib.Path(tempfile.gettempdir())/'lfs-cuda-runtime-oracle-12.8.93-02f40876803a'
result={}
try:
 for p in REQUEST['packages']:
  archive=cache/p['filename']
  if not archive.is_file() or archive.stat().st_size!=p['size'] or hashlib.sha256(archive.read_bytes()).hexdigest()!=p['sha256']:
   raise RuntimeError('Verified cached wheel missing or changed; no downloads permitted')
  shutil.copyfile(archive,scratch/p['filename'])
 (scratch/'worker.py').write_text(WORKER)
 (scratch/'request.json').write_text(json.dumps(REQUEST,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n')
 proc=subprocess.run([sys.executable,'-B',str(scratch/'worker.py'),str(scratch/'request.json')],capture_output=True,text=True,timeout=90)
 (scratch/'worker.stdout').write_text(proc.stdout)
 (scratch/'worker.stderr').write_text(proc.stderr)
 if proc.returncode:
  result={'status':'remote_worker_failed','exit_code':proc.returncode,'stderr_tail':proc.stderr[-6000:],'stdout_tail':proc.stdout[-2000:]}
 else:result=json.loads(proc.stdout)
except subprocess.TimeoutExpired:
 result={'status':'remote_worker_timeout','timeout_seconds':90}
except Exception as e:
 result={'status':'blocked_or_failed','error_type':type(e).__name__,'error':str(e)}
if 'runs' not in result and (scratch/'partial-observations.json').is_file():
 result['partial_observations']=json.loads((scratch/'partial-observations.json').read_text())
result['scratch']=str(scratch)
result['supervisor_child_completed']=result.get('status') not in ('remote_worker_timeout',)
result['supervisor_child_timeout_killed']=result.get('status')=='remote_worker_timeout'
(scratch/'supervisor-result.json').write_text(json.dumps(result,allow_nan=False))
print(json.dumps(result,allow_nan=False))
