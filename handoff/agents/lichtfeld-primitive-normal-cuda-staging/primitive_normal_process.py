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
