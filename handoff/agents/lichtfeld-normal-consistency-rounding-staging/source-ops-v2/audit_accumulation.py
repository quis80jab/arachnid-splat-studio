#!/usr/bin/env python3
"""CPU-only source atomic-order diagnostics. No scheduling patch is proposed.

Orders below are authored serial hypotheses, not CUDA scheduling guarantees.
Every permutation is retained when checking compatibility with both captures.
"""
import argparse
import collections
import hashlib
import itertools
import json
from pathlib import Path
import sys
sys.dont_write_bytecode=True
from site_model import SiteOps, ROLES, model, add, bits, value, CAPTURE
from audit_rounding_v2 import eligibility, actual_words
from analyze_capture import POLICY

HERE=Path(__file__).resolve().parent
def write(p,v):p.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n')
def within(a,b,field):
    a,b=value(a),value(b);at,rt=POLICY[field]
    return abs(a-b)<=at+rt*abs(b)
def plus(seed,parts):
    x=value(seed)
    for _,_,term in parts:x=add(x,term)
    return bits(x)

def run(out):
    out=Path(out).resolve()
    if not out.is_relative_to(HERE) or out==HERE:raise ValueError('New local child required')
    out.mkdir(exist_ok=False)
    cuda=[{c['name']:c for c in json.loads((CAPTURE/f'run-{i}.json').read_text())}for i in (1,2)]
    orders={'native_direction':lambda t:(t[0],t[1]),
            'source_center_ascending':lambda t:(t[1],t[0]),
            'source_center_descending':lambda t:(-t[1],t[0]),
            'warp_ascending_then_direction':lambda t:(t[1]//32,t[0],t[1]%32),
            'warp_descending_then_direction':lambda t:(-t[1]//32,t[0],t[1]%32)}
    # Correct grouping for descending warp: negate the quotient, not the index.
    orders['warp_descending_then_direction']=lambda t:(-(t[1]//32),t[0],t[1]%32)
    totals={name:collections.Counter()for name in orders};enumeration=collections.Counter();residuals=[];witnesses=[]
    for c in cuda[0].values():
        if eligibility(c):continue
        _,parts,_=model(c,SiteOps(ROLES))
        for field in ('depth','alpha'):
            possible=[{v}for v in c['seed_'+field+'_bits']]
            current={name:list(c['seed_'+field+'_bits'])for name in orders}
            for application in range(1,c['applications']+1):
                expected=[actual_words(source[c['name']],field,application)for source in cuda]
                for i,terms in enumerate(parts[field]):
                    for name,key in orders.items():
                        word=plus(current[name][i],sorted(terms,key=key));current[name][i]=word
                        for repeat in (0,1):
                            totals[name]['compared']+=1;totals[name]['raw_differences']+=word!=expected[repeat][i]
                            totals[name]['failed']+=not within(word,expected[repeat][i],field)
                    if not terms:continue
                    possibilities={plus(seed,perm)for seed in possible[i]for perm in itertools.permutations(terms)}
                    possible[i]=possibilities
                    fits=[v for v in possibilities if all(within(v,expected[r][i],field)for r in (0,1))]
                    enumeration['active_receivers_applications']+=1
                    enumeration['no_order_fits_both_fixed_repeats']+=not fits
                    native=current['native_direction'][i]
                    if not all(within(native,expected[r][i],field)for r in (0,1)):
                        residuals.append(dict(case=c['name'],field=field,index=i,application=application,
                            native_model_bits=native,cuda_bits=[v[i]for v in expected],
                            source_term_center_and_direction=[{'center':t[1],'direction':t[0],'term_bits':bits(t[2])}for t in terms],
                            possible_bits=sorted(possibilities),both_repeat_compatible_bits=sorted(fits),
                            multiple_warps=len({t[1]//32 for t in terms})>1))
                        if len(witnesses)<8:witnesses.append(residuals[-1])
    summary=dict(authority='CPU contributions and serial-order enumeration; no actual CUDA scheduler measurement and no generic accumulation correction established',
        operation_hypothesis='tangent FMA plus RN reciprocal multiplication, all float-division sites; ordinary dot remains separate',
        fixed_order_hypotheses={k:dict(v)for k,v in totals.items()},enumeration=dict(enumeration),
        native_residual_receivers=len(residuals),multi_warp_residual_receivers=sum(r['multiple_warps']for r in residuals),
        production_gather_changed=False,witnesses=witnesses)
    write(out/'summary.json',summary);write(out/'residual-orders.json',residuals)
    files=[Path(__file__),HERE/'site_model.py',*[CAPTURE/f'run-{i}.json'for i in (1,2)]]
    write(out/'manifest.json',dict(inputs={str(p):hashlib.sha256(p.read_bytes()).hexdigest()for p in files},
        files={p.name:hashlib.sha256(p.read_bytes()).hexdigest()for p in sorted(out.iterdir())if p.is_file()}))
    print(json.dumps({k:v for k,v in summary.items()if k!='witnesses'},indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);run(p.parse_args().out)
