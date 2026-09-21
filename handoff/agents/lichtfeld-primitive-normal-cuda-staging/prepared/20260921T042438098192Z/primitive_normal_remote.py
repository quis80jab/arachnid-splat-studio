"""Authored bounded Driver API control. Returned words only come from device reads."""
def remote_cases(request,C,cu,upload,download,launch,free_all,scratch):
    import hashlib,json,struct,time
    def canonical(v):return json.dumps(v,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
    def digest(v):return hashlib.sha256(struct.pack('<'+'I'*len(v),*v)).hexdigest()
    guard=request['guards'];runs=[];timings=[];peak=0
    if len(request['inputs'])>192 or request['bounds']['repeats']!=2:raise ValueError('Workload bound')
    for repeat in range(2):
        results=[]
        for original in request['inputs']:
            start=time.perf_counter();c=dict(original);n=c['n'];owned=0;buffers={}
            if not 1<=n<=2048 or c['mode'] not in (0,1) or c['applications'] not in (1,2):raise ValueError('Case bound')
            def alloc(name,words):
                nonlocal owned,peak
                owned+=4*(len(words)+2*len(guard));peak=max(peak,owned)
                if owned>request['bounds']['maximum_owned_device_bytes']:raise ValueError('Owned device bound')
                base=upload(guard+words+guard,C.c_uint32);ptr=C.c_uint64(base.value+4*len(guard))
                if ptr.value%16:raise ValueError('float4 alignment')
                buffers[name]=(base,ptr,len(words));return ptr
            def read(name):
                _,ptr,count=buffers[name];return download(ptr,count,C.c_uint32)
            def execute(name,args):
                launch(name,c['groups'],args);c['launches'].append(dict(kernel=name,groups=c['groups'],threads=256))
            c.update(groups=(n+255)//256,forward_authority=0,backward_authority=0,accumulation_authority=0,launches=[])
            for key in request['input_fields']:alloc(key,c[key])
            normal=alloc('normal_bits',c['seed_normal_bits'])
            raw=alloc('raw_quaternion_bits',[0]*(4*n));clamped=alloc('clamped_quaternion_bits',[0]*(4*n))
            accumulator=alloc('accumulation_bits',c['seed_quaternion_bits'])
            fw=alloc('forward_written',[0]*n);bw=alloc('backward_written',[0]*n)
            ft=alloc('forward_trace_words',[request['canary']]*(14*n));bt=alloc('backward_trace_words',[request['canary']]*(14*n))
            common=[buffers[key][1] for key in ('scales_bits','quaternion_bits','means_bits','tiles_words','camera_bits','center_bits')]
            execute('forward',common+[normal,fw,ft,C.c_uint(n)]);c['forward_authority']=1
            for application in range(c['applications']):
                execute('backward',common+[buffers['grad_normal_bits'][1],buffers['matrix_bits'][1],raw,clamped,bw,bt,C.c_uint(n),C.c_uint(c['mode'])]);c['backward_authority']=1
                execute('accumulate',[raw,clamped,buffers['tiles_words'][1],accumulator,C.c_uint(n),C.c_uint(c['mode'])]);c['accumulation_authority']=1
                if application==0:c['first_accumulation_bits']=read('accumulation_bits')
            for key in request['output_fields']:
                if key!='first_accumulation_bits':c[key]=read(key)
            c['readonly_after']={key:read(key) for key in request['input_fields']}
            c['guards']={key:dict(prefix=download(base,len(guard),C.c_uint32),suffix=download(C.c_uint64(ptr.value+count*4),len(guard),C.c_uint32)) for key,(base,ptr,count) in buffers.items()}
            c['device_payload_sha256']={key:digest(read(key)) for key in buffers}
            c['output_sha256']={key:digest(c[key]) for key in request['array_fields']}
            c['authority_notes']=['Original scalar device excerpts executed; final counts and other dR are authored seam inputs, not rasterizer-produced buffers.',
                'Written flags and 14-word traces are authored observations; unwritten traces retain canary and raw/clamped outputs retain initialized zeros.',
                'Seed accumulation executes an authored separate CUDA kernel, not original fused Adam. No host math computes device outputs.']
            results.append(c);timings.append(dict(repeat=repeat+1,case=c['name'],synchronized_host_seconds=time.perf_counter()-start));free_all()
            (scratch/'partial-observations.json').write_bytes(canonical(dict(completed_runs=runs,current_repeat=repeat+1,current_cases=results)))
        runs.append(results)
    hashes=[hashlib.sha256(canonical(r)).hexdigest() for r in runs]
    return dict(runs=runs,repeat_sha256=hashes,repeat_equal=hashes[0]==hashes[1],cases=len(request['inputs']),peak_owned_device_payload_bytes=peak,timings=timings,
        repeat_authority='Two actual independent launch sequences with fresh allocation and original seeds; equality observed, never required.',
        timing_scope='Synchronized host timing includes copies; not CUDA events.')
