import sys; sys.path.insert(0,'/Users/ben/work/wag5a3-depth/scripts'); from common import *
import cv2
from scipy.optimize import minimize
t,p,q=load_odom('cuvslam17_vio'); vis=json.load(open(D+'visible.json'))['cuvslam17_vio']
ir=json.load(open(D+'ir.json')); it=np.array([int(x['logTimeNs']) for x in ir]); T0=it[0]
col=json.load(open(D+'color.json')); ct=np.array([int(x['logTimeNs']) for x in col])
sel=[v for v in vis if T0+8e9<int(v['logTimeNs'])<T0+66e9 and v['n']>50][::25]
def resp(path):
  g=cv2.imread(path,0).astype(np.float32)/255; r=cv2.cornerMinEigenVal(g,5,3); r=cv2.GaussianBlur(r,(0,0),1.0); return r/r.mean()
def build(dirn,times,tol):
  data=[]
  for v in sel:
    tv=int(v['logTimeNs']); k=np.abs(times-tv).argmin()
    if abs(times[k]-tv)>tol: continue
    R,P=odom_interp(t,p,q,[times[k]]); X=np.array(v['pts']).reshape(-1,3); Xc=(X-P[0])@R[0]@M_OPT_IN_FLU
    data.append((Xc[Xc[:,2]>.2],resp(f'{D}{dirn}/{k:05d}.jpg')))
  return data
def score(data,f,cx,cy,k1=0):
  s=[]
  for Xc,r in data:
    x=Xc[:,0]/Xc[:,2]; y=Xc[:,1]/Xc[:,2]; rr=x*x+y*y; d=1+k1*rr
    u=f*x*d+cx; w=f*y*d+cy; ok=(u>2)&(u<637)&(w>2)&(w<477)
    s.append(cv2.remap(r,u[ok].astype(np.float32)[None],w[ok].astype(np.float32)[None],cv2.INTER_LINEAR)[0])
  return np.mean(np.concatenate(s))
for name,d,tt,tol in [('IR','ir',it,1e6),('colour','color',ct,8e6)]:
  data=build(d,tt,tol); print(name,'frames',len(data))
  g=[(score(data,f,cx,cy),f,cx,cy) for f in range(340,441,10) for cx in range(300,341,10) for cy in range(220,261,10)]
  g.sort(reverse=True); print(' top', [tuple(round(float(a),2) for a in x) for x in g[:4]], ' baseline f=390 c=320,240:', round(score(data,390,320,240),2))
  if name=='IR':
    res=minimize(lambda z:-score(data,*z),[g[0][1],g[0][2],g[0][3],0.0],method='Nelder-Mead',options=dict(xatol=.2,fatol=1e-3,maxiter=400))
    print(' refined f,cx,cy,k1',res.x.round(2),-res.fun)
