"""Independent CPU arithmetic experiments, never GPU/CUDA execution evidence."""
import ctypes,itertools,json,math,struct
from pathlib import Path
ROOT=Path(__file__).resolve().parent
CAPTURE=Path('/Users/ben/work/lichtfeld-normal-consistency-cuda-staging/evidence/20260921T014159930094Z')
lib=ctypes.CDLL(None);cfma=lib.fmaf;cfma.argtypes=[ctypes.c_float]*3;cfma.restype=ctypes.c_float

def bits(x):
    try:return struct.unpack('<I',struct.pack('<f',x))[0]
    except OverflowError:return 0xff800000 if x<0 else 0x7f800000

def value(x):return struct.unpack('<f',struct.pack('<I',x))[0]
def ftz(x):
    b=bits(x)
    return value(b&0x80000000) if b&0x7f800000==0 else value(b)
def add(a,b):return ftz(ftz(a)+ftz(b))
def mul(a,b):return ftz(ftz(a)*ftz(b))
def fma(a,b,c):return ftz(cfma(ftz(a),ftz(b),ftz(c)))
def divide(a,b):
    if b==0:return math.nan if a==0 else math.copysign(math.inf,a*math.copysign(1,b))
    return a/b
class Ops:
    def __init__(self,tangent=0,cross=0,dot=0,div=0,sqrt=0):self.cfg=(tangent,cross,dot,div,sqrt)
    def div(self,a,b):return ftz(divide(ftz(a),ftz(b))) if not self.cfg[3] else mul(a,ftz(divide(1,ftz(b))))
    def root(self,x):return ftz(math.sqrt(ftz(x))) if x>=0 else math.nan
    def ps(self,a,b,c,d,mode):
        if mode==0:return add(mul(a,b),-mul(c,d))
        if mode==1:return fma(a,b,-mul(c,d))
        return fma(-c,d,mul(a,b))
    def tangent(self,e1,r1,e2,r2):return tuple(self.ps(e1,r1[k],e2,r2[k],self.cfg[0]) for k in range(3))
    def cross(self,a,b):return tuple(self.ps(a[j],b[k],a[k],b[j],self.cfg[1]) for j,k in ((1,2),(2,0),(0,1)))
    def dot(self,a,b):
        if self.cfg[2]==0:return add(add(mul(a[0],b[0]),mul(a[1],b[1])),mul(a[2],b[2]))
        if self.cfg[2]==1:return fma(a[2],b[2],fma(a[0],b[0],mul(a[1],b[1])))
        return fma(a[0],b[0],fma(a[1],b[1],mul(a[2],b[2])))
    def scale(self,a,s):return tuple(mul(x,s) for x in a)

def sample(c,i,op):
    n=c['height']*c['width'];w=c['width'];x,y=i%w,i//w
    if x<=0 or y<=0 or x>=w-1 or y>=c['height']-1:return None
    def ray(x,y):return (op.div(add(add(x,.5),-value(c['cx_bits'])),value(c['fx_bits'])),op.div(add(add(y,.5),-value(c['cy_bits'])),value(c['fy_bits'])),1.)
    def depth(j):
        a,d=ftz(value(c['alpha_bits'][j])),ftz(value(c['depth_bits'][j]))
        if not math.isfinite(a) or not math.isfinite(d) or a<.5:return None
        e=op.div(max(d,0),a)
        return (e,a) if e>=value(bits(1e-6)) and math.isfinite(e) else None
    center=depth(i)
    if center is None:return None
    ec,ac=center;nb=[i+1,i-1,i+w,i-w];ea=[depth(j) for j in nb]
    if any(v is None or abs(add(v[0],-ec))>mul(value(bits(.05)),ec) for v in ea):return None
    e,a=zip(*ea);r=[ray(x+1,y),ray(x-1,y),ray(x,y+1),ray(x,y-1)]
    tx,ty=op.tangent(e[0],r[0],e[1],r[1]),op.tangent(e[2],r[2],e[3],r[3]);raw=op.cross(tx,ty);ns=op.dot(raw,raw)
    if ns<value(bits(1e-24)) or not math.isfinite(ns):return None
    sign=-1 if op.dot(raw,ray(x,y))>0 else 1;norm=op.root(ns);nd=op.scale(raw,op.div(sign,norm))
    nr=tuple(ftz(value(c['normal_bits'][k*n+i])) for k in range(3))
    if not all(map(math.isfinite,nr)):return None
    nn=op.root(op.dot(nr,nr))
    if nn<value(bits(.1)) or not math.isfinite(nn):return None
    nh=op.scale(nr,op.div(1,nn));co=op.dot(nd,nh);aw=ac
    if c['weighted']:
        weight=ftz(value(c['roi_bits'][i]));aw=mul(ac,weight) if math.isfinite(weight) and weight>0 else 0
    if aw==0:return None
    return dict(i=i,tx=tx,ty=ty,raw=raw,normsq=ns,norm=norm,nd=nd,nh=nh,cos=co,sign=sign,nn=nn,aw=aw,rays=r,nb=nb,e=e,a=a)

def gradients(s,inv,op):
    gw=mul(inv,s['aw']);scale=op.div(mul(-gw,s['sign']),s['norm'])
    gr=tuple(mul(scale,add(s['nh'][j],-mul(s['cos'],s['nd'][j]))) for j in range(3))
    gx,gy=op.cross(s['ty'],gr),op.cross(gr,s['tx'])
    ge=[op.dot(gx if j<2 else gy,s['rays'][j])*(-1 if j%2 else 1) for j in range(4)]
    gd=[mul(ge[j],op.div(1,s['a'][j])) for j in range(4)]
    ga=[mul(mul(-ge[j],s['e'][j]),op.div(1,s['a'][j])) for j in range(4)]
    return dict(gr=gr,gx=gx,gy=gy,ge=ge,gd=gd,ga=ga)

def isolated_sweep():
    cases=json.loads((CAPTURE/'run-1.json').read_text());isolated=[c for c in cases if c['route']==1 and c['isolate_center']!=2]
    rows=[]
    for cfg in itertools.product(range(3),range(3),range(3),range(2)):
        op=Ops(*cfg);records=[];exact=0;compared=0
        for c in isolated:
            s=sample(c,c['isolate_center'],op);g=gradients(s,value(c['finals_bits'][4]),op)
            for j,nb in enumerate(s['nb']):
                for field in ('gd','ga'):
                    want=c['grad_depth_bits' if field=='gd' else 'grad_alpha_bits'][nb];got=bits(g[field][j]);compared+=1;exact+=got==want
                    records.append(dict(case=c['name'],receiver=nb,field=field,got=got,want=want))
        rows.append(dict(config=cfg,exact=exact,compared=compared,records=records))
    rows.sort(key=lambda r:-r['exact'])
    (ROOT/'validation/isolated-fusion-sweep.json').write_text(json.dumps(dict(authority='CPU hypothesis sweep against immutable isolated CUDA outputs, no new CUDA execution',config_fields=['tangent','cross','dot','division'],mode_legend={'0':'separate/RN','1':'left product fused/PTX dot/rcp-multiply','2':'right negative product fused/reordered dot'},rows=rows),indent=2)+'\n')
    for r in rows[:8]:print(r['config'],r['exact'],'/',r['compared'])
    for r in rows[:1]:print(json.dumps(r,indent=2))
if __name__=='__main__':isolated_sweep()
