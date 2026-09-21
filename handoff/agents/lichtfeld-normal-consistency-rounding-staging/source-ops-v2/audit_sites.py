#!/usr/bin/env python3
"""Offline source-role ablation against the actual full-Foundation Apple words."""
import argparse
import collections
import hashlib
import json
import math
from pathlib import Path
import sys
sys.dont_write_bytecode=True
from site_model import SiteOps, ROLES, model, bits, value, CAPTURE
from audit_rounding_v2 import eligibility, actual_words
from analyze_capture import POLICY

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
APPLE=ROOT/'full-foundation-v1/prepared/attempt/apple-full-repeat-1.json'
def write(p,v):p.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def outputs(c,op):
    working=dict(c);values=[];all_terms=[]
    for application in range(c['applications']):
        got,terms,samples=model(working,op)
        values.append(got);all_terms.append(terms)
        for field in ('normal','depth','alpha'):working['seed_'+field+'_bits']=got[field]
    return values,all_terms

def run(out):
    out=Path(out).resolve()
    if not out.is_relative_to(HERE) or out==HERE:raise ValueError('New local child required')
    out.mkdir(exist_ok=False)
    cuda=[{c['name']:c for c in json.loads((CAPTURE/f'run-{i}.json').read_text())} for i in (1,2)]
    apple={c['name']:c for c in json.loads(APPLE.read_text())['cases']}
    configs=[('actual_apple_model',(),0)]
    configs += [(role,(role,),0) for role in ROLES]
    configs += [('all_division_sites',ROLES,0),('dot_fma_only',(),1),('all_division_and_dot_fma',ROLES,1)]
    result=[]
    fields={'normal':'normalBits','depth':'depthBits','alpha':'alphaBits','loss':'lossBits','diagnostic':'diagnosticsBits'}
    for name,sites,dot in configs:
        total=collections.Counter();by_case=[]
        for c in cuda[0].values():
            if eligibility(c):continue
            got,terms=outputs(c,SiteOps(sites,dot));differences=[]
            for application,arrays in enumerate(got,1):
                observed=apple[c['name']]['outputs'][application-1]
                for field,key in fields.items():
                    for a,b in zip(arrays[field],observed[key]):
                        total['actual_apple_words_compared']+=1;total['different_from_actual_apple']+=a!=b
                for repeat,source in enumerate(cuda,1):
                    for field,words in arrays.items():
                        expected=actual_words(source[c['name']],field,application)
                        if len(words)!=len(expected):raise ValueError('Extents')
                        for i,(a,b) in enumerate(zip(words,expected)):
                            x,y=value(a),value(b);at,rt=POLICY[field]
                            passes=math.isfinite(x) and math.isfinite(y) and abs(x-y)<=at+rt*abs(y)
                            total['compared']+=1;total['raw_differences']+=a!=b
                            if not passes:
                                total['failed']+=1;total['failed_'+field]+=1
                                differences.append(dict(field=field,index=i,application=application,cuda_repeat=repeat,
                                                        model_bits=a,cuda_bits=b))
            by_case.append(dict(name=c['name'],failed=len(differences),differences=differences))
        row=dict(name=name,reciprocal_sites=list(sites),dot_mode=dot,counts=dict(total),cases=by_case)
        write(out/(name+'.json'),row);result.append({k:v for k,v in row.items() if k!='cases'})
        print(name,dict(total),flush=True)
        if name=='actual_apple_model' and (total['different_from_actual_apple'] or total['failed']!=1668):
            raise ValueError('Control no longer reproduces actual Apple words')
    write(out/'summary.json',dict(authority='CPU source-site hypotheses against immutable actual CUDA and measured Apple; no new GPU',configs=result))
    write(out/'manifest.json',dict(inputs={str(p):sha(p) for p in [Path(__file__),HERE/'site_model.py',APPLE,*[CAPTURE/f'run-{i}.json' for i in (1,2)]]},
                                  files={p.name:sha(p) for p in sorted(out.iterdir()) if p.is_file()}))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);run(p.parse_args().out)
