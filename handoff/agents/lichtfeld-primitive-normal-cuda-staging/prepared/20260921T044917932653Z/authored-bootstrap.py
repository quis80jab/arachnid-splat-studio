"""Bounded byte transport, no shell; kills/reaps only its own direct process."""
def bounded_run(argv,input_data=b'',timeout=90,stdout_limit=32000000,stderr_limit=65536):
    import subprocess,threading,time
    if not isinstance(input_data,bytes) or len(input_data)>16*1024*1024:raise ValueError('stdin limit')
    if not 0<timeout<=105 or not 0<stdout_limit<=32000000 or not 0<stderr_limit<=65536:raise ValueError('Transport limits')
    p=subprocess.Popen(argv,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,shell=False)
    buffers=[bytearray(),bytearray()];faults=[];stop=threading.Event()
    def read(stream,index,limit):
        try:
            while True:
                b=stream.read1(16384)
                if not b:break
                available=limit-len(buffers[index]);buffers[index].extend(b[:available])
                if len(b)>available:faults.append('stdout_limit' if index==0 else 'stderr_limit');stop.set();break
        except Exception as e:faults.append(type(e).__name__);stop.set()
        finally:stream.close()
    def write():
        try:p.stdin.write(input_data);p.stdin.close()
        except (BrokenPipeError,OSError,ValueError):pass
    threads=[threading.Thread(target=read,args=(p.stdout,0,stdout_limit),daemon=True),threading.Thread(target=read,args=(p.stderr,1,stderr_limit),daemon=True),threading.Thread(target=write,daemon=True)]
    deadline=time.monotonic()+timeout;reason=None
    try:
        for t in threads:t.start()
        while p.poll() is None:
            if stop.wait(min(.02,max(0,deadline-time.monotonic()))):reason='output_or_pipe_fault';break
            if time.monotonic()>=deadline:reason='timeout';break
        if p.poll() is None:p.kill()
        p.wait(timeout=2)
        for t in threads:t.join(timeout=1)
        if any(t.is_alive() for t in threads):reason='unclosed_pipe';faults.append('Unclosed pipe after direct child reaped')
        if faults and reason is None:reason='output_or_pipe_fault'
        return dict(returncode=p.returncode,stdout=bytes(buffers[0]),stderr=bytes(buffers[1]),failure=reason,faults=faults,child_reaped=True)
    finally:
        if p.poll() is None:p.kill();p.wait(timeout=2)

import hashlib,json,pathlib,shutil,subprocess,sys,tempfile
scratch=pathlib.Path(tempfile.gettempdir())/SCRATCH_NAME
scratch.mkdir(exist_ok=False)
cache=pathlib.Path(tempfile.gettempdir())/'lfs-cuda-runtime-oracle-12.8.93-02f40876803a'
result={};child_started=False;child_completed=False;child_timeout=False
try:
 for p in REQUEST['packages']:
  archive=cache/p['filename']
  if not archive.is_file() or archive.stat().st_size!=p['size'] or hashlib.sha256(archive.read_bytes()).hexdigest()!=p['sha256']:
   raise RuntimeError('Verified cached wheel missing or changed; no downloads permitted')
  shutil.copyfile(archive,scratch/p['filename'])
 (scratch/'worker.py').write_bytes(WORKER.encode('utf-8'))
 (scratch/'request.json').write_bytes((json.dumps(REQUEST,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode('utf-8'))
 child_started=True
 proc=bounded_run([sys.executable,'-E','-X','utf8','-B',str(scratch/'worker.py'),str(scratch/'request.json')],timeout=90)
 child_completed=proc['child_reaped'];child_timeout=proc['failure']=='timeout'
 (scratch/'worker.stdout').write_bytes(proc['stdout']);(scratch/'worker.stderr').write_bytes(proc['stderr'])
 if proc['failure'] or proc['returncode']:
  result={'status':'remote_worker_failed','exit_code':proc['returncode'],'transport_failure':proc['failure'],'stderr_tail':proc['stderr'][-6000:].decode(errors='replace')}
 else:result=json.loads(proc['stdout'])
except subprocess.TimeoutExpired:
 child_timeout=True
 result={'status':'remote_worker_timeout','timeout_seconds':90}
except Exception as e:
 result={'status':'blocked_or_failed','error_type':type(e).__name__,'error':str(e)}
if 'runs' not in result and (scratch/'partial-observations.json').is_file():
 result['partial_observations']=json.loads((scratch/'partial-observations.json').read_text(encoding='utf-8'))
result['scratch']=str(scratch)
result['supervisor_child_started']=child_started
result['supervisor_child_completed']=child_completed
result['supervisor_child_timeout_killed']=child_timeout
(scratch/'supervisor-result.json').write_bytes(json.dumps(result,allow_nan=False).encode('utf-8'))
print(json.dumps(result,allow_nan=False))
