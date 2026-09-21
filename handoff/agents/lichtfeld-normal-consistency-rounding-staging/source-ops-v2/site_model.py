"""Source-site binary32 CPU hypotheses, not GPU evidence or ideal-math references.
Derived from the preserved arithmetic model validated against all full Apple
candidate output words. New toggles change generic arithmetic sites only.
RN reciprocal is an explicit approximation hypothesis for CUDA div.approx;
it is not claimed to implement NVIDIA hardware rcp.approx exactly.
"""
import sys
from pathlib import Path
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from arithmetic_model import *

ROLES=('expected_depth','ray','depth_normalization','normal_normalization',
       'depth_adjoint_scale','normal_adjoint_scale','neighbor_inverse')
class SiteOps(Ops):
    def __init__(self,reciprocal_sites=(),dot_mode=0):
        super().__init__(1,0,dot_mode,0)
        self.reciprocal_sites=frozenset(reciprocal_sites)
        if self.reciprocal_sites-set(ROLES):raise ValueError('Unknown source role')
    def div_at(self,site,a,b):
        if site in self.reciprocal_sites:return mul(a,ftz(divide(1,ftz(b))))
        return self.div(a,b)

def sample(c,i,op):
    n=c['height']*c['width'];w=c['width'];x,y=i%w,i//w
    if x<=0 or y<=0 or x>=w-1 or y>=c['height']-1:return None
    def ray(x,y):return (op.div_at('ray',add(add(x,.5),-value(c['cx_bits'])),value(c['fx_bits'])),op.div_at('ray',add(add(y,.5),-value(c['cy_bits'])),value(c['fy_bits'])),1.)
    def depth(j):
        a,d=ftz(value(c['alpha_bits'][j])),ftz(value(c['depth_bits'][j]))
        if not math.isfinite(a) or not math.isfinite(d) or a<.5:return None
        e=op.div_at('expected_depth',max(d,0),a)
        return (e,a) if e>=value(bits(1e-6)) and math.isfinite(e) else None
    center=depth(i)
    if center is None:return None
    ec,ac=center;nb=[i+1,i-1,i+w,i-w];ea=[depth(j) for j in nb]
    if any(v is None or abs(add(v[0],-ec))>mul(value(bits(.05)),ec) for v in ea):return None
    e,a=zip(*ea);r=[ray(x+1,y),ray(x-1,y),ray(x,y+1),ray(x,y-1)]
    tx,ty=op.tangent(e[0],r[0],e[1],r[1]),op.tangent(e[2],r[2],e[3],r[3]);raw=op.cross(tx,ty);ns=op.dot(raw,raw)
    if ns<value(bits(1e-24)) or not math.isfinite(ns):return None
    sign=-1 if op.dot(raw,ray(x,y))>0 else 1;norm=op.root(ns);nd=op.scale(raw,op.div_at('depth_normalization',sign,norm))
    nr=tuple(ftz(value(c['normal_bits'][k*n+i])) for k in range(3))
    if not all(map(math.isfinite,nr)):return None
    nn=op.root(op.dot(nr,nr))
    if nn<value(bits(.1)) or not math.isfinite(nn):return None
    nh=op.scale(nr,op.div_at('normal_normalization',1,nn));co=op.dot(nd,nh);aw=ac
    if c['weighted']:
        weight=ftz(value(c['roi_bits'][i]));aw=mul(ac,weight) if math.isfinite(weight) and weight>0 else 0
    if aw==0:return None
    return dict(i=i,tx=tx,ty=ty,raw=raw,normsq=ns,norm=norm,nd=nd,nh=nh,cos=co,sign=sign,nn=nn,aw=aw,rays=r,nb=nb,e=e,a=a)

def gradients(s,inv,op):
    gw=mul(inv,s['aw']);scale=op.div_at('depth_adjoint_scale',mul(-gw,s['sign']),s['norm'])
    gr=tuple(mul(scale,add(s['nh'][j],-mul(s['cos'],s['nd'][j]))) for j in range(3))
    gx,gy=op.cross(s['ty'],gr),op.cross(gr,s['tx'])
    ge=[op.dot(gx if j<2 else gy,s['rays'][j])*(-1 if j%2 else 1) for j in range(4)]
    gd=[mul(ge[j],op.div_at('neighbor_inverse',1,s['a'][j])) for j in range(4)]
    ga=[mul(mul(-ge[j],s['e'][j]),op.div_at('neighbor_inverse',1,s['a'][j])) for j in range(4)]
    return dict(gr=gr,gx=gx,gy=gy,ge=ge,gd=gd,ga=ga)

def model(c,op):
    n=c['height']*c['width'];ss=[s for i in range(n) if (s:=sample(c,i,op))]
    count=len(ss);aw=sum(s['aw'] for s in ss);cos=sum(s['aw']*s['cos'] for s in ss)
    valid=count>=64 and aw>=16
    final=[float(valid),aw,float(count),cos/aw if aw>0 else 0.,divide(value(c['weight_bits']),max(aw,1)) if valid else 0.]
    final=list(map(lambda x:value(bits(x)),final));inv=final[4]
    if c['route']==1:final=list(map(value,c['finals_bits'][:5]));inv=final[4];ss=[s for s in ss if s['i']==c['isolate_center']]
    terms={'depth':[[] for _ in range(n)],'alpha':[[] for _ in range(n)]}
    gn=[value(x) for x in c['seed_normal_bits']];loss=0
    if inv!=0:
        for s in ss:
            g=gradients(s,inv,op);loss+=s['aw']*(1.-s['cos'])
            scale=op.div_at('normal_adjoint_scale',-mul(inv,s['aw']),s['nn'])
            for j in range(3):
                at=j*n+s['i'];gn[at]=add(gn[at],mul(scale,add(s['nd'][j],-mul(s['cos'],s['nh'][j]))))
            for j,nb in enumerate(s['nb']):
                terms['depth'][nb].append((j,s['i'],g['gd'][j]));terms['alpha'][nb].append((j,s['i'],g['ga'][j]))
    result={'normal':list(map(bits,gn)),'diagnostic':list(map(bits,final)),'loss':[bits(mul(inv,value(bits(loss))))]}
    for field in terms:
        out=[]
        for i,parts in enumerate(terms[field]):
            v=value(c['seed_'+field+'_bits'][i])
            for _,_,term in sorted(parts):v=add(v,term)
            out.append(bits(v))
        result[field]=out
    return result,terms,ss

