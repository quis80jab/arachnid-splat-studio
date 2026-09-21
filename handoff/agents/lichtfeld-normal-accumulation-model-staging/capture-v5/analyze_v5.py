#!/usr/bin/env python3
"""Offline analysis of the complete-term capture v5 (all chunks). Builds the
same per-receiver recombination rows as cuda-contributions-v4/analyze_capture_v2
(actual isolated CUDA terms, fresh baseline word, original CUDA repeats, Apple
inline-atomic word) for EVERY failing depth receiver, plus the alpha field, and
records structural/audit status per chunk. No device access."""
import collections,hashlib,itertools,json,struct,sys
from pathlib import Path
sys.dont_write_bytecode=True
H=Path(__file__).resolve().parent;STAGE=H.parent
V4=Path('/Users/ben/work/lichtfeld-normal-consistency-rounding-staging/cuda-contributions-v4')
OLD=Path('/Users/ben/work/lichtfeld-normal-consistency-cuda-staging/evidence/20260921T014159930094Z')
APPLE=V4.parent/'inline-atomic-v3/prepared-v1/attempt/inline_atomic-repeat-1.json'
import numpy as np
def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def f32(w):return np.array([w],dtype=np.uint32).view(np.float32)[0]
def word(x):return int(np.array([x],dtype=np.float32).view(np.uint32)[0])
def add(a,b):
    with np.errstate(all='ignore'):return word(np.float32(f32(a))+np.float32(f32(b)))
def fold(seed,terms):
    for t in terms:seed=add(seed,t)
    return seed
def run():
    out=STAGE/'evidence-v2';out.mkdir(exist_ok=False)
    old=[{c['name']:c for c in read(OLD/f'run-{i}.json')}for i in (1,2)]
    apple={c['name']:c for c in read(APPLE)['cases']}
    chunks=sorted((H/'prepared-v5').glob('chunk-*'));rows=[];status=[]
    for P in chunks:
        A=P/'attempt';req=read(P/'request.json');summary=read(A/'summary.json');release=read(A/'gpu-slot-release.json');raw=read(A/'raw-remote-result.json')
        status.append(dict(chunk=P.name,cases=req['chunk_cases'],request_sha256=sha(P/'request.json'),slot_released=release['slot_released'],supervisor_child_completed=raw.get('supervisor_child_completed'),
            structural_passed=summary['structural_passed'],structural_errors=summary['structural_errors'],raw_local_model_differences=summary['raw_local_model_differences'],
            normalization_changes=summary['normalization_changes'],new_baseline_outside_original_bound=summary['new_baseline_outside_original_bound'],repeat_raw_differences=summary['repeat_raw_differences']))
        if not(release['slot_released']and raw.get('supervisor_child_completed')and summary['structural_passed']):continue
        policy=req['analysis_policy']['primary_policy']['primary']['tolerances']
        prediction={c['case']:c for c in read(P/'cpu-predictions-NOT-CUDA.json')}
        for repeat in (1,2):
            by={c['name']:c for c in read(A/f'run-{repeat}.json')}
            for selection in req['selection']:
                name=selection['case'];base=by[name];w,h=base['width'],base['height'];n=w*h
                for receiver in selection['receivers']:
                    centers=[i for i in (receiver-1,receiver+1,receiver-w,receiver+w)if 0<=i<n]
                    assert set(centers)<=set(selection['centers'])
                    for field in ('depth','alpha'):
                        terms=[by[name+'__isolated_'+str(i)]['grad_'+field+'_bits'][receiver]for i in centers]
                        seed=base['seed_'+field+'_bits'][receiver];got=base['grad_'+field+'_bits'][receiver]
                        possible=collections.defaultdict(list)
                        for perm in itertools.permutations(range(len(centers))):possible[fold(seed,[terms[i]for i in perm])].append([centers[i]for i in perm])
                        apple_word=apple[name]['outputs'][0][field+'Bits'][receiver]
                        cpu_terms=[prediction[name+'__isolated_'+str(i)]['predicted_isolated_'+field][str(receiver)]for i in centers]
                        at,rt=policy[field];orig=[c[name]['first_grad_'+field+'_bits'][receiver]for c in old]
                        rows.append(dict(repeat=repeat,case=name,field=field,receiver=receiver,width=w,height=h,seed_bits=seed,centers=centers,
                            actual_isolated_term_bits=terms,cpu_model_term_bits=cpu_terms,all_local_terms_bit_equal=terms==cpu_terms,
                            actual_cuda_full_bits=got,apple_full_bits=apple_word,original_cuda_bits=orig,
                            possible_sums=[dict(bits=k,orders=v)for k,v in sorted(possible.items())],
                            fresh_cuda_exactly_obtainable=got in possible,original_cuda_exactly_obtainable=[v in possible for v in orig],
                            apple_exactly_obtainable=apple_word in possible,source_direction_sum_bits=fold(seed,terms),
                            apple_outside_fresh_cuda_bound=bool(abs(float(f32(apple_word))-float(f32(got)))>at+rt*abs(float(f32(got)))),scheduler_proof=False))
    (out/'chunk-status.json').write_text(json.dumps(status,indent=2)+'\n')
    (out/'actual-term-recombinations-complete.json').write_text(json.dumps(rows,indent=1)+'\n')
    depth=[r for r in rows if r['field']=='depth']
    summary=dict(chunks=len(status),chunks_complete=sum(s['structural_passed']and s['slot_released']for s in status),rows=len(rows),depth_rows=len(depth),
        depth_rows_apple_outside_bound=sum(r['apple_outside_fresh_cuda_bound']for r in depth),
        fresh_cuda_reachable_all=all(r['fresh_cuda_exactly_obtainable']for r in rows),fresh_cuda_unreachable=sum(not r['fresh_cuda_exactly_obtainable']for r in rows),
        original_cuda_unreachable=sum(not all(r['original_cuda_exactly_obtainable'])for r in rows),
        local_terms_all_bit_equal=all(r['all_local_terms_bit_equal']for r in rows),local_terms_not_bit_equal=sum(not r['all_local_terms_bit_equal']for r in rows),
        apple_reachable=sum(r['apple_exactly_obtainable']for r in rows),
        fresh_equals_original_both=sum(r['actual_cuda_full_bits']==r['original_cuda_bits'][0]==r['original_cuda_bits'][1]for r in rows),
        raw_local_model_differences=sum(s['raw_local_model_differences']for s in status),baseline_outside_bound=sum(s['new_baseline_outside_original_bound']for s in status),repeat_raw_differences=sum(s['repeat_raw_differences']for s in status),
        authority='Actual isolated CUDA words from 16 separately admitted chunks; CPU fold in binary32; no scheduler proof',scheduler_proof=False)
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    (out/'manifest.json').write_text(json.dumps(dict(inputs={str(p):sha(p)for p in [Path(__file__),APPLE,OLD/'run-1.json',OLD/'run-2.json']+[P/'request.json'for P in chunks]},files={p.name:sha(p)for p in out.iterdir()if p.is_file()and p.name!='manifest.json'}),indent=2)+'\n')
    print(json.dumps(summary,indent=2))
if __name__=='__main__':run()
