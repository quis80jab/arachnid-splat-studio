import sys; sys.path.insert(0,'/Users/ben/work/wag5a3-depth/scripts'); from common import *
import cv2
t,p,q=load_odom('cuvslam17_vio'); vis=json.load(open(D+'visible.json'))['cuvslam17_vio']
ir=json.load(open(D+'ir.json')); it=np.array([int(x['logTimeNs']) for x in ir]); T0=it[0]
f=float(sys.argv[1]) if len(sys.argv)>1 else 390
tiles=[]
for sec in [12,25,38,50]:
  v=min(vis,key=lambda v:abs(int(v['logTimeNs'])-T0-sec*1e9)); tv=int(v['logTimeNs']); k=np.abs(it-tv).argmin()
  R,P=odom_interp(t,p,q,[tv]); X=np.array(v['pts']).reshape(-1,3); Xc=(X-P[0])@R[0]@M_OPT_IN_FLU; Xc=Xc[Xc[:,2]>.2]
  im=cv2.cvtColor(cv2.imread(f'{D}ir/{k:05d}.jpg',0),cv2.COLOR_GRAY2BGR)
  for flip,col in [((1,1),(0,255,0)),((-1,1),(0,0,255)),((1,-1),(255,0,0))]:
    u=flip[0]*f*Xc[:,0]/Xc[:,2]+320; w=flip[1]*f*Xc[:,1]/Xc[:,2]+240
    if flip!=(1,1): continue
    for a,b in zip(u,w): cv2.circle(im,(int(a),int(b)),3,col,1)
  tiles.append(im)
cv2.imwrite('overlay.jpg',np.vstack([np.hstack(tiles[:2]),np.hstack(tiles[2:])]))
