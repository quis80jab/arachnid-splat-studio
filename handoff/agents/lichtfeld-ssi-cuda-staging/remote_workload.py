# SPDX-License-Identifier: GPL-3.0-or-later
# Authored CUDA Driver API control. This file performs no CPU loss/statistics
# math. All word arrays returned are copied from device memory. Host initialization,
# clamps, dispatch choices and frozen-final copies have explicit authority labels.
def remote_cases(request,C,cu,upload,download,launch,free_all,scratch):
    import hashlib,json,math,struct,time
    def canonical(x):return json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
    def words_bytes(x):return struct.pack('<'+'I'*len(x),*x)
    def digest(x):return hashlib.sha256(words_bytes(x)).hexdigest()
    def fv(x):return struct.unpack('<f',struct.pack('<I',x))[0]
    def fb(x):return struct.unpack('<I',struct.pack('<f',C.c_float(x).value))[0]
    guard=request['guards'];canary=request['canary'];tail=request['tail_words'];runs=[];timings=[];peak=0
    if len(request['inputs'])>256 or request['bounds']['repeats']!=2:raise ValueError('Workload bound')
    for repeat in range(2):
        results=[]
        for case_index,inp in enumerate(request['inputs']):
            begin=time.perf_counter();c=dict(inp);n=c['height']*c['width'];buffers={};owned=0
            if n>4096 or any(len(c[k])!=n for k in ('depth_bits','alpha_bits','target_bits','pixel_weight_bits')):
                raise ValueError('Input shape/bound')
            def alloc(name,words):
                nonlocal owned,peak
                owned+=4*(len(words)+2*len(guard));peak=max(peak,owned)
                if owned>request['bounds']['maximum_owned_device_bytes']:raise ValueError('Device payload budget')
                base=upload(guard+words+guard,C.c_uint32);ptr=C.c_uint64(base.value+4*len(guard))
                buffers[name]=(base,ptr,len(words),list(words));return ptr
            def read(name):
                _,ptr,size,_=buffers[name];return download(ptr,size,C.c_uint32) if size else []
            def execute(name,groups,args):
                launch(name,groups,args)
                c['launches'].append({'kernel':name,'groups':groups,'threads':256})
            g=min((n+255)//256,1024);c['groups']=g
            x=alloc('depth',c['depth_bits']);a=alloc('alpha',c['alpha_bits']);t=alloc('target',c['target_bits'])
            w=alloc('pixel_weight',c['pixel_weight_bits']);gd=alloc('grad_depth',[canary]*n);ga=alloc('grad_alpha',[canary]*n)
            loss=alloc('loss',[canary]);workspace=alloc('workspace',[canary]*(10+6*g+tail))
            finals=workspace;partials=C.c_uint64(workspace.value+40)
            assert partials.value%8==0
            c.update(launches=[],host_actions=[],kernel_executed=0,wrapper_refusal=0,stats_authority=0,
                     finals_authority=0,gradient_authority=0,loss_authority=0,
                     primary_partial_words=[canary]*(6*g),primary_finals_bits=[canary]*10,
                     inverse_partial_words=[canary]*(6*g),aligned_finals_bits=[canary]*10)
            valid=n>0 and c['dtype']==0 and c['route'] in (0,1)
            # fmaxf(qstep,0) from pinned HOST launch wrapper, not a CUDA kernel.
            q=fv(c['qstep_bits']);q=0.0 if math.isnan(q) or q<=0 else q
            c['clamped_qstep_bits']=fb(q)
            c['host_actions'].append('Authored source-wrapper fmaxf(qstep,0) and nullable-anchor argument selection')
            use_anchor=bool(c['anchor_present'] and c['anchor_valid'])
            model=c['model'] if use_anchor else 0
            scale=fv(c['scale_bits']) if use_anchor else 0.0
            shift=fv(c['shift_bits']) if use_anchor else 0.0
            floor=fv(c['floor_bits']) if use_anchor else 0.0
            wp=w if c['weighted'] else C.c_uint64(0)
            suffix='_weighted' if c['weighted'] else '_unweighted'
            if not valid:
                c['wrapper_refusal']=1
                c['host_actions'].append('Authored metadata skip; original host wrapper and native refusal NOT executed. Device canaries are untouched initializations, not kernel outputs.')
            else:
                if c['route']==0:
                    execute('primary'+suffix,g,[x,a,t,wp,partials,C.c_size_t(n),C.c_int(g)])
                    c['primary_partial_words']=read('workspace')[10:10+6*g]
                    execute('primary_reduce',1,[partials,finals,C.c_int(g)])
                    c['primary_finals_bits']=read('workspace')[:10]
                    execute('inverse'+suffix,g,[x,a,t,wp,finals,partials,C.c_size_t(n),C.c_int(g),C.c_float(floor)])
                    c['inverse_partial_words']=read('workspace')[10:10+6*g]
                    execute('alignment',1,[partials,finals,C.c_int(g),C.c_int(model),C.c_float(scale),C.c_float(shift),C.c_float(floor)])
                    c['aligned_finals_bits']=read('workspace')[:10]
                    c['stats_authority']=1;c['finals_authority']=1
                else:
                    baseline=c['frozen_from_index']
                    if not baseline<len(results) or results[baseline]['finals_authority']!=1:
                        raise ValueError('Frozen state must come from earlier actual CUDA alignment in THIS repeat')
                    words=results[baseline]['aligned_finals_bits']
                    host=(C.c_uint32*10)(*words)
                    cu('cuMemcpyHtoD_v2',[C.c_uint64,C.c_void_p,C.c_size_t],finals,host,40)
                    c['aligned_finals_bits']=read('workspace')[:10];c['finals_authority']=2
                    c['host_actions'].append('Authored re-upload of exact CUDA baseline finals. No primary/inverse/alignment kernels here; frozen experiment is NOT original wrapper execution.')
                execute('gradient'+suffix,g,[x,a,t,wp,gd,ga,finals,partials,C.c_int(c['width']),C.c_int(c['height']),
                         C.c_float(fv(c['weight_bits'])),C.c_float(fv(c['lambda_bits'])),C.c_float(q),C.c_int(g)])
                execute('loss_reduce',1,[partials,finals,loss,C.c_int(g),C.c_float(fv(c['weight_bits'])),C.c_float(fv(c['lambda_bits']))])
                c['gradient_authority']=1;c['loss_authority']=1
            c['grad_depth_bits']=read('grad_depth');c['grad_alpha_bits']=read('grad_alpha');c['loss_bits']=read('loss')
            c['workspace_after_words']=read('workspace');c['loss_partial_words']=c['workspace_after_words'][10:10+6*g]
            c['padding_words']=c['workspace_after_words'][10+6*g:]
            c['guards']={name:{'prefix':download(base,len(guard),C.c_uint32),
                'suffix':download(C.c_uint64(ptr.value+count*4),len(guard),C.c_uint32)}
                for name,(base,ptr,count,_) in buffers.items()}
            c['readonly_after']={name:read(name) for name in ('depth','alpha','target','pixel_weight')}
            c['device_payload_sha256']={name:digest(read(name)) for name in buffers}
            c['kernel_executed']=int(bool(c['launches']))
            c['output_sha256']={field:digest(c[field]) for field in request['array_fields']}
            results.append(c);free_all()
            timings.append({'repeat':repeat+1,'case':c['name'],'synchronized_host_seconds':time.perf_counter()-begin})
            # Small append checkpoint, replaced atomically inside this NEW scratch.
            temp=scratch/'partial-observations.tmp'
            temp.write_bytes(canonical({'completed_runs':runs,'current_repeat':repeat+1,'completed_cases':results}))
            temp.replace(scratch/'partial-observations.json')
        runs.append(results)
    encoded=[canonical(x) for x in runs]
    return dict(runs=runs,repeat_sha256=[hashlib.sha256(x).hexdigest() for x in encoded],
        repeat_equal=encoded[0]==encoded[1],timings=timings,peak_owned_device_payload_bytes=peak,
        timing_scope='Synchronized host allocation/transfers/dispatch plus snapshots; not kernel timing')
