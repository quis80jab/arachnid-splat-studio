#!/usr/bin/env python3
"""Offline: model the pinned fast-math ENCODE with the captured sm_75 reciprocal
table: q = clamp(roundf(fmul_rn(fmul_rn(65535,(v-lo)), rcp_table(range)))).
Tested against BOTH actual CUDA fixtures (ordinary + near-half-bin)."""
import json,struct,sys
from pathlib import Path
import numpy as np
T=np.fromfile('/Users/ben/work/lichtfeld-sh-rounding-staging/rcp-capture/attempt/rcp_table_sm75.f32',dtype=np.uint32)
assert T.size==1<<23
FIX={'rounding':'/Users/ben/dev/arachnid-lichtfeld/tools/training_parity/evidence/cuda-sh-value-20260920T230810579902Z/fixtures.json',
     'ordinary':'/Users/ben/dev/arachnid-lichtfeld/tools/training_parity/evidence/cuda-sh-value-20260920T214526708104Z/fixtures.json'}
f32=lambda w:np.array([w],dtype=np.uint32).view(np.float32)[0]
def bits(x):return int(np.array([x],dtype=np.float32).view(np.uint32)[0])
def ftz(x):
    b=bits(x);return f32(b&0x80000000) if (b&0x7f800000)==0 else np.float32(x)
def rcp_table(b):
    ub=bits(b);sign=ub&0x80000000;e=(ub>>23)&255;m=ub&0x7fffff
    if e==0:return np.float32(np.inf) if sign==0 else np.float32(-np.inf)   # ftz input -> inf (rcp.approx.ftz)
    if e==255:return f32(sign) if m==0 else b
    r=int(T[m]);re=((r>>23)&255)-(e-127)
    if re<=0:return f32(sign)            # underflow flushes to zero
    if re>=255:return f32(sign|0x7f800000)
    return f32(sign|(re<<23)|(r&0x7fffff))
def slots(k):return (3*k+3)//4
def at4(p,c,s):return ((p//32)*(s*32)+(c//4)*32+p%32)*4+c%4
def at16(p,c,cells):return (p//32)*(cells*32)+c*32+p%32
def encode(v,lo,hi,model):
    with np.errstate(all='ignore'):
        v,lo,hi=ftz(v),ftz(lo),ftz(hi)
        rng=np.maximum(ftz(hi-lo),np.float32(1e-20))
        num=ftz(np.float32(65535.0)*ftz(v-lo))
        if model=='ieee':q=num/rng
        elif model=='rcpmul':q=num*(np.float32(1.0)/rng)
        elif model=='table':q=ftz(num*rcp_table(rng))
        if np.isnan(q):return 0
        r=np.floor(q);q=r+np.float32(1.0) if q-r>=np.float32(0.5) else r
        return int(min(max(q,np.float32(0)),np.float32(65535)))
for label,path in FIX.items():
    d=json.load(open(path));cases=[c for c in d['cases'] if c['operation']==0 and c['n'] and c['k'] and c.get('kernel_executed')]
    totals={m:0 for m in ('ieee','rcpmul','table')};checked=0;examples=[]
    for c in cases:
        n,k=c['n'],c['k'];cells=3*k;s=slots(k);src=c['source_float4_bits'];codes=c['codes_words'];bounds=c['bounds_bits']
        for blk in range((n+255)//256):
            lo,hi=f32(bounds[2*blk]),f32(bounds[2*blk+1])
            if not(np.isfinite(lo) and np.isfinite(hi)):continue
            for p in range(blk*256,min(n,blk*256+256)):
                for cc in range(cells):
                    v=f32(src[at4(p,cc,s)])
                    if not np.isfinite(v):continue
                    i=at16(p,cc,cells);cuda=(codes[i//2]>>(16*(i%2)))&65535;checked+=1
                    for m in totals:
                        got=encode(v,lo,hi,m)
                        if got!=cuda:
                            totals[m]+=1
                            if m=='table' and len(examples)<5:examples.append(dict(case=c['name'],p=p,c=cc,v=bits(v),lo=bits(lo),hi=bits(hi),cuda=cuda,table=got))
    print(label,'cases',len(cases),'checked',checked,'mismatches',totals)
    for e in examples:print('  table mismatch',e)
