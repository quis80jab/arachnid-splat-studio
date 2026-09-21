#!/usr/bin/env python3
"""CPU model of the ported preprocess conic chain with switchable ptxas-contraction hypotheses,
fitted against the actual CUDA conic words of every active primitive in the capture."""
import json, math, mmap, struct, sys, itertools
E='/Users/ben/work/lichtfeld-wt-fastgs/tools/training_parity/evidence/cuda-fastgs-forward-20260921T164549689486Z'
T='/Users/ben/work/lichtfeld-local-build/training-evidence/sm75-fast-math/'
def table(name):
    f=open(T+name,'rb'); return mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ)
RCP=table('rcp_table_sm75.f32'); EX2=table('ex2_sm75.f32'); EX2N=table('ex2_neg_sm75.f32')
def tw(t,i): return struct.unpack_from('<I',t,4*i)[0]
def f2b(x): return struct.unpack('<I',struct.pack('<f',x))[0]
def b2f(w): return struct.unpack('<f',struct.pack('<I',w))[0]
def rn(x):  # round python double to binary32 (RN)
    try: return struct.unpack('<f',struct.pack('<f',x))[0]
    except OverflowError: return math.inf if x>0 else -math.inf
def ftz(x):
    w=f2b(x)
    return b2f(w&0x80000000) if (w&0x7f800000)==0 else x
def mul(a,b): return ftz(rn(ftz(a)*ftz(b)))
def add(a,b): return ftz(rn(ftz(a)+ftz(b)))
def sub(a,b): return ftz(rn(ftz(a)-ftz(b)))
def fma(a,b,c):
    # exact product in double (48 bits), sum rounded once to double then to float: rare double rounding accepted
    return ftz(rn(ftz(a)*ftz(b)+ftz(c)))
def rcp(b):
    ub=f2b(ftz(b)); sign=ub&0x80000000; e=(ub>>23)&255; m=ub&0x7fffff
    if e==0: return b2f(sign|0x7f800000)
    if e==255: return b2f(sign) if m==0 else b
    r=tw(RCP,m); re=((r>>23)&255)-(e-127)
    if re<=0: return b2f(sign)
    if re>=255: return b2f(sign|0x7f800000)
    return b2f(sign|(re<<23)|(r&0x7fffff))
def div(a,b): return mul(a,rcp(b))
def ex2(x):
    x=ftz(x)
    if x>=128: return math.inf
    if x<=-160: return 0.0
    i=math.trunc(x); g=x-i; k=int(abs(g)*8388608.0)
    r=tw(EX2,k) if g>=0 else tw(EX2N,k); re=((r>>23)&255)+i
    if re<=0: return 0.0
    if re>=255: return math.inf
    return b2f((re<<23)|(r&0x7fffff))
LOG2E=b2f(0x3FB8AA3B); NLOG2E=b2f(0xBFB8AA3B)
def conic_model(inp, g, H):
    w=[b2f(x) for x in inp['w2c_bits']]; r1=w[0:4]; r2=w[4:8]; r3=w[8:12]
    m=[b2f(inp['means_bits'][3*g+k]) for k in range(3)]
    depth=add(r3[3], fma(m[2],r3[2],fma(m[0],r3[0],mul(m[1],r3[1]))))
    raw=b2f(inp['opacities_bits'][g]); op=rcp(add(ex2(mul(raw,NLOG2E)),1.0))
    s=[min(b2f(inp['scales_bits'][3*g+k]),20.0) for k in range(3)]
    v=[ex2(mul(add(x,x),LOG2E)) for x in s]
    q=[b2f(inp['rotations_bits'][4*g+k]) for k in range(4)]; qr,qx,qy,qz=q
    qxx_raw=mul(qx,qx); qyy_raw=mul(qy,qy); qzz_raw=mul(qz,qz)
    nm=H['norm']
    if nm=='fma': qn=fma(qz,qz,fma(qy,qy,fma(qr,qr,qxx_raw)))
    elif nm=='fma_last': qn=fma(qz,qz,add(qyy_raw,fma(qr,qr,qxx_raw)))
    elif nm=='fma_first': qn=add(qzz_raw,fma(qy,qy,fma(qr,qr,qxx_raw)))
    else: qn=add(qzz_raw,add(qyy_raw,fma(qr,qr,qxx_raw)))
    safe=max(qn,rn(1e-8)); rc=rcp(safe)
    nxx=add(qxx_raw,qxx_raw); nyy=add(qyy_raw,qyy_raw); nzz=add(qzz_raw,qzz_raw)
    qx2=add(qx,qx); qy2=add(qy,qy); qr2=add(qr,qr)
    nxy=mul(qy,qx2); nxz=mul(qz,qx2); nyz=mul(qz,qy2); nrx=mul(qx,qr2); nry=mul(qy,qr2); nrz=mul(qz,qr2)
    P={k:mul(vv,rc) for k,vv in (('xx',nxx),('yy',nyy),('zz',nzz),('xy',nxy),('xz',nxz),('yz',nyz),('rx',nrx),('ry',nry),('rz',nrz))}
    N={'xx':nxx,'yy':nyy,'zz':nzz,'xy':nxy,'xz':nxz,'yz':nyz,'rx':nrx,'ry':nry,'rz':nrz}
    def comb(a,b,sign):  # a (first in PTX) +/- b, both products num*rc
        mode=H['rot'][a+b]
        if mode=='first': return fma(N[a],rc,P[b] if sign>0 else -P[b])
        if mode=='second': return fma(N[b] if sign>0 else -N[b],rc,P[a]) if True else None
        return add(P[a],P[b]) if sign>0 else sub(P[a],P[b])
    m11=sub(1.0,comb('yy','zz',1)); m12=comb('xy','rz',-1); m13=comb('xz','ry',1)
    m21=comb('xy','rz',1); m22=sub(1.0,comb('xx','zz',1)); m23=comb('yz','rx',-1)
    m31=comb('xz','ry',-1); m32=comb('yz','rx',1); m33=sub(1.0,comb('xx','yy',1))
    rs11=mul(v[0],m11); rs12=mul(v[1],m12); rs13=mul(v[2],m13); rs21=mul(v[0],m21); rs22=mul(v[1],m22); rs23=mul(v[2],m23); rs31=mul(v[0],m31); rs32=mul(v[1],m32); rs33=mul(v[2],m33)
    def tri(key,p,q,r_):  # three products; mode selects which one is rounded first (PTX order = 'p1' for c11 etc.)
        mode=H['tri'][key]
        if mode=='a': return fma(*r_,fma(*q,mul(*p)))
        if mode=='b': return fma(*r_,fma(*p,mul(*q)))
        return fma(*q,fma(*p,mul(*r_)))
    c11=tri('c11',(m12,rs12),(m11,rs11),(m13,rs13)); c12=tri('c12',(m22,rs12),(rs11,m21),(m23,rs13)); c13=tri('c13',(m32,rs12),(rs11,m31),(m33,rs13))
    c22=tri('c22',(m21,rs21),(m22,rs22),(m23,rs23)); c23=tri('c23',(m31,rs21),(rs22,m32),(m33,rs23)); c33=tri('c33',(m31,rs31),(m32,rs32),(m33,rs33))
    x=div(add(r1[3],fma(m[2],r1[2],fma(m[0],r1[0],mul(m[1],r1[1])))),depth)
    y=div(add(r2[3],fma(m[2],r2[2],fma(m[0],r2[0],mul(m[1],r2[1])))),depth)
    W=float(inp['width']); Hh=float(inp['height']); fx=b2f(inp['fx_bits']); fy=b2f(inp['fy_bits']); cx=b2f(inp['cx_bits']); cy=b2f(inp['cy_bits'])
    cl=div(sub(mul(W,b2f(0xBE19999A)),cx),fx); cr=div(sub(mul(W,b2f(0x3F933333)),cx),fx); ct=div(sub(mul(Hh,b2f(0xBE19999A)),cy),fy); cb=div(sub(mul(Hh,b2f(0x3F933333)),cy),fy)
    tx=max(cl,min(x,cr)); ty=max(ct,min(y,cb)); j11=div(fx,depth); j22=div(fy,depth); txj=mul(tx,j11); tyj=mul(ty,j22)
    def jw(r,j,tj,k):
        mode=H['jw'][k]
        if mode=='first': return fma(r[k],j,-mul(r3[k],tj))
        if mode=='second': return fma(-r3[k],tj,mul(r[k],j))
        return sub(mul(r[k],j),mul(r3[k],tj))
    jw1=[jw(r1,j11,txj,k) for k in range(3)]; jw2=[jw(r2,j22,tyj,k) for k in range(3)]
    def jwc(jwv,tag): return [tri(tag+'x',(c12,jwv[1]),(c11,jwv[0]),(c13,jwv[2])), tri(tag+'y',(c22,jwv[1]),(c12,jwv[0]),(c23,jwv[2])), tri(tag+'z',(c23,jwv[1]),(c13,jwv[0]),(c33,jwv[2]))]
    jwc1=jwc(jw1,'jwc1'); jwc2=jwc(jw2,'jwc2')
    covx=tri('covx',(jw1[1],jwc1[1]),(jw1[0],jwc1[0]),(jw1[2],jwc1[2])); covy=tri('covy',(jw2[1],jwc1[1]),(jw2[0],jwc1[0]),(jw2[2],jwc1[2])); covz=tri('covz',(jw2[1],jwc2[1]),(jw2[0],jwc2[0]),(jw2[2],jwc2[2]))
    y2=mul(covy,covy); cx2=add(rn(0.3),covx); cz2=add(rn(0.3),covz)
    mode=H['det']
    det = fma(cx2,cz2,-y2) if mode=='first' else fma(-covy,covy,mul(cx2,cz2)) if mode=='second' else sub(mul(cx2,cz2),y2)
    dr=rcp(det); conic=(mul(cz2,dr), -mul(covy,dr), mul(cx2,dr))
    return [f2b(v) for v in conic], f2b(op)
fx=json.load(open(E+'/fixtures.json')); req=json.load(open(E+'/request.json'))
cases={c['name']:c for c in req['inputs']}
work=[]
for out in fx['cases']:
    inp=cases[out['name']]
    for g in range(inp['n']):
        if out['n_touched_tiles'][2*g]: work.append((inp,g,out['conic_opacity_bits'][4*g:4*g+3]))
print('active primitives', len(work))

ENTRIES=['yyzz','xyrz','xzry','xyrz','xxzz','yzrx','xzry','yzrx','xxyy']
ENTRIES=sorted(set(ENTRIES))
def evaluate(H):
    bad=0
    for inp,g,cuda in work:
        got,_=conic_model(inp,g,H); bad+=sum(1 for a,b in zip(got,cuda) if a!=b)
    return bad
import copy
TRI=['c11','c12','c13','c22','c23','c33','jwc1x','jwc1y','jwc1z','jwc2x','jwc2y','jwc2z','covx','covy','covz']
H={'norm':'add','rot':{e:'first' for e in ENTRIES},'jw':['first','first','first'],'det':'first','tri':{k:'a' for k in TRI}}
best=evaluate(H); print('start',best,flush=True)
improved=True; rounds=0
while improved and rounds<3:
    improved=False; rounds+=1
    for k in range(3):
        for mode in ('second','none','first'):
            if H['jw'][k]==mode: continue
            H2=copy.deepcopy(H); H2['jw'][k]=mode; b=evaluate(H2); print('jw',k,mode,b,flush=True)
            if b<best: best,H=b,H2; improved=True
    for key in TRI:
        for mode in ('b','c','a'):
            if H['tri'][key]==mode: continue
            H2=copy.deepcopy(H); H2['tri'][key]=mode; b=evaluate(H2); print('tri',key,mode,b,flush=True)
            if b<best: best,H=b,H2; improved=True
    for key,modes in (('det',['first','second','none']),('norm',['add','fma','fma_last','fma_first'])):
        for mode in modes:
            if H[key]==mode: continue
            H2=copy.deepcopy(H); H2[key]=mode; b=evaluate(H2); print(key,mode,b,flush=True)
            if b<best: best,H=b,H2; improved=True
    print('ROUND',rounds,'best',best,H,flush=True)
print('BEST',best,H)
