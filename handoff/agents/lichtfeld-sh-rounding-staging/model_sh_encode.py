#!/usr/bin/env python3
"""Offline arithmetic-model test for the pinned SH-rest q16 ENCODE against the
actual CUDA rounding fixture (near-half-bin inputs). Models:
  ieee   : q = round_away(65535*(v-lo) / range)   (IEEE division, what Metal precise does)
  rcpmul : q = round_away((65535*(v-lo)) * (1/range)) with IEEE reciprocal
Each in binary32 with FTZ inputs. Reports per-case mismatches versus the CUDA
codes so the exact mechanism can be isolated. CPU only."""
import json,struct,sys
from pathlib import Path
import numpy as np
E=Path('/Users/ben/dev/arachnid-lichtfeld/tools/training_parity/evidence/cuda-sh-value-20260920T230810579902Z')
f32=lambda w:np.array([w],dtype=np.uint32).view(np.float32)[0]
def slots(k):return (3*k+3)//4
def at4(p,c,s):return ((p//32)*(s*32)+(c//4)*32+p%32)*4+c%4
def at16(p,c,cells):return (p//32)*(cells*32)+c*32+p%32
def encode(v,lo,hi,model):
    with np.errstate(all='ignore'):
        v,lo,hi=np.float32(v),np.float32(lo),np.float32(hi)
        rng=np.maximum(hi-lo,np.float32(1e-20))
        num=np.float32(65535.0)*(v-lo)
        if model=='ieee':q=num/rng
        elif model=='rcpmul':q=num*(np.float32(1.0)/rng)
        if np.isnan(q):return 0
        q=np.float32(np.rint(q)) if False else q
        # roundf: half away from zero
        r=np.floor(q);frac=q-r
        q=r+np.float32(1.0) if frac>=np.float32(0.5) else r
        q=min(max(q,np.float32(0)),np.float32(65535))
        return int(q)
d=json.load(open(E/'fixtures.json'))
cases=[c for c in d['cases'] if c['pattern']=='seeded_near_half_bins_v1' and c['operation']==0]
print('rounding encode cases',len(cases))
totals={m:0 for m in ('ieee','rcpmul')};checked=0;sample=[]
for c in cases:
    n,k=c['n'],c['k'];cells=3*k;s=slots(k);src=c['source_float4_bits'];codes=c['codes_words'];bounds=c['bounds_bits']
    for blk in range((n+255)//256):
        lo,hi=f32(bounds[2*blk]),f32(bounds[2*blk+1])
        for p in range(blk*256,min(n,blk*256+256)):
            for cc in range(cells):
                v=f32(src[at4(p,cc,s)]);i=at16(p,cc,cells);cuda=(codes[i//2]>>(16*(i%2)))&65535
                checked+=1
                for m in totals:
                    got=encode(v,lo,hi,m)
                    if got!=cuda:
                        totals[m]+=1
                        if m=='ieee' and len(sample)<6:sample.append(dict(case=c['name'],p=p,c=cc,v=float(v),lo=float(lo),hi=float(hi),cuda=cuda,ieee=got,rcpmul=encode(v,lo,hi,'rcpmul')))
print('checked',checked,'mismatches',totals)
for s_ in sample:print(s_)
