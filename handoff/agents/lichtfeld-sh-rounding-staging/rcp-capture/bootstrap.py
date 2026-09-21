import hashlib,json,pathlib,shutil,subprocess,sys,tempfile
scratch=pathlib.Path(tempfile.gettempdir())/SCRATCH_NAME
scratch.mkdir(exist_ok=False)
cache=pathlib.Path(tempfile.gettempdir())/'lfs-cuda-runtime-oracle-12.8.93-02f40876803a'
for p in REQUEST['packages']:
 archive=cache/p['filename']
 if not archive.is_file() or archive.stat().st_size!=p['size'] or hashlib.sha256(archive.read_bytes()).hexdigest()!=p['sha256']:
  print(json.dumps({'status':'blocked_verified_cached_wheel_missing','scratch':str(scratch)}));sys.exit(0)
 shutil.copyfile(archive,scratch/p['filename'])
(scratch/'worker.py').write_text(WORKER)
(scratch/'request.json').write_text(json.dumps(REQUEST))
try:
 proc=subprocess.run([sys.executable,'-B',str(scratch/'worker.py'),str(scratch/'request.json')],capture_output=True,text=True,timeout=120)
 if proc.returncode:
  result={'status':'remote_worker_failed','exit_code':proc.returncode,'scratch':str(scratch),'stderr_tail':proc.stderr[-6000:],'stdout_tail':proc.stdout[-2000:]}
 else: result=json.loads(proc.stdout)
except subprocess.TimeoutExpired:
 result={'status':'remote_worker_timeout','scratch':str(scratch),'timeout_seconds':90}
(scratch/'supervisor-result.json').write_text(json.dumps(result,allow_nan=False))
print(json.dumps(result,allow_nan=False))
