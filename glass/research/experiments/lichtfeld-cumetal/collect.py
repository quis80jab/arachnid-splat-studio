#!/usr/bin/env python3
"""Strictly validate actual GPU execution before reporting numeric success."""
import collections,hashlib,json,pathlib,re,sys
ROOT=pathlib.Path(__file__).resolve().parent
NAMES=['_ZN3lfs8training7pruning24compute_dead_mask_kernelEPKfS3_Phmf',
       '_ZN3lfs8training7pruning38compute_near_zero_rotation_mask_kernelEPKfPhm']
SIZES=[0,1,37,255,256,257,1031,65537]

def collect(logs):
    logs=pathlib.Path(logs)
    def read(name):return (logs/(name+'.log')).read_text()
    executions={}
    for kind,name,prefix,marker in [
        ('cumetal_cuda_runtime','exact-pruning-cuda-run','CUMETAL_PROVENANCE','LICHTFELD_EXACT_PRUNING'),
        ('stock_translation_unit_metallib','stock-metallib-run','METAL_GPU_PROVENANCE','LICHTFELD_STOCK_METALLIB')]:
        content=read(name)
        assert 'FAIL' not in content,name
        traces=[x for x in content.splitlines() if x.startswith(prefix)]
        assert len(traces)==16,(name,'missing dispatch evidence')
        counts=collections.Counter()
        durations=[]
        for line in traces:
            assert 'Apple M1 Pro' in line
            if prefix=='CUMETAL_PROVENANCE':
                for field in ['device=apple_gpu','provenance=generic_nvvm_lowering','launch_success=true',
                              'semantic_quality=exact','unsupported_reason=""']:
                    assert field in line,(name,field,line)
            else:assert 'completed=true' in line
            kernel=re.search(r'kernel="?([^" ]+)',line).group(1)
            assert kernel in NAMES
            counts[kernel]+=1
            duration=int(re.search(r'duration_ns=(\d+)',line).group(1))
            assert duration>0;durations.append(duration)
        assert all(counts[k]==8 for k in NAMES)
        cases=re.findall(r'CASE_PASS n=(\d+) outputs=(\d+) guard_bytes=(\d+)',content)
        assert [(int(n),int(o),int(g)) for n,o,g in cases]==[(n,2*n,256) for n in SIZES]
        assert f'PASS {marker} outputs=134748 cases=8 dispatches=16' in content
        executions[kind]={'verified':True,'device':'Apple M1 Pro','dispatches':16,'mask_outputs':134748,
                          'cases':SIZES,'guard_bytes_checked':2048,'input_bytes_unchanged':True,
                          'gpu_duration_ns':durations,'log':str(logs/(name+'.log'))}
    command_records=[json.loads(x) for x in (logs/'commands.jsonl').read_text().splitlines()]
    for record in command_records:
        if record['name'] in ('exact-pruning-cuda-run','stock-metallib-run'):
            assert record['exit_code']==0
            env=record['environment_overrides']
            assert env['CUMETAL_ENABLE_LLMC_CPU_EMULATION']=='0'
            assert env['CUMETAL_DISABLE_LLMC_EMULATION']=='1'
    return {'status':'PASS_BOUNDED_PRODUCTION_PRUNING_KERNELS',
            'full_lichtfeld_app_or_trainer_qualified':False,
            'adam_qualified':False,'executions':executions,
            'commands':str(logs/'commands.jsonl')}

if __name__=='__main__':
    logs=pathlib.Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'logs'
    result=collect(logs)
    (logs/'gpu-results.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
