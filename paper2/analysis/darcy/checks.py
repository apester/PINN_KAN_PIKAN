from pathlib import Path
HERE = Path(__file__).resolve().parent
import sys; sys.path.insert(0, str(HERE)); from darcy import *
import json
out={}
sol={}
for f,kf in FIELDS.items():
    for e in (1,2):
        for N in (80,160,320,640):
            sol[(f,e,N)]=solve(kf,N,e)
# 1. grid convergence at sensors and of Q
print('== grid convergence (relative L2 difference of the 100 sensor values; relative Q difference)')
for f in FIELDS:
    for e in (1,2):
        s={N:at(sol[(f,e,N)][0],sol[(f,e,N)][1],SX,SY) for N in (80,160,320,640)}
        q={N:sol[(f,e,N)][2] for N in (80,160,320,640)}
        r=lambda a,b: np.linalg.norm(s[a]-s[b])/np.linalg.norm(s[b])
        print(f,'exp',e,'sensors 160vs320 %.1e  320vs640 %.1e  80vs640 %.1e | Q 160vs320 %.1e 320vs640 %.1e 80vs640 %.1e | Q320=%.5f'%(
            r(160,320),r(320,640),r(80,640),abs(q[160]/q[320]-1),abs(q[320]/q[640]-1),abs(q[80]/q[640]-1),q[320]))
        out[f'{f}_e{e}']=dict(s160_320=r(160,320),s320_640=r(320,640),s80_640=r(80,640),q320_640=abs(q[320]/q[640]-1),q80_640=abs(q[80]/q[640]-1),Q=q[320])
# 2. gradient directions
print('== angle between grad p1 and grad p2 (N=320)')
for f in FIELDS:
    xc,P1,_,_=sol[(f,1,320)]; _,P2,_,_=sol[(f,2,320)]
    g1x,g1y=grad(xc,P1); g2x,g2y=grad(xc,P2)
    cr=np.abs(g1x*g2y-g1y*g2x); n1=np.hypot(g1x,g1y); n2=np.hypot(g2x,g2y)
    s=cr/(n1*n2); ang=np.degrees(np.arcsin(np.clip(s,0,1)))
    det_rel=cr  # |det| of [grad p1; grad p2]
    inner=(xc>0.05)&(xc<1.95); I=np.ix_(inner,inner)
    print(f,'min angle %.1f deg (interior %.1f), 1%% quantile %.1f, median %.1f | min |grad p| exp1 %.3f exp2 %.3f (uniform k: 0.5) | min det %.3f'%(
        ang.min(),ang[I].min(),np.percentile(ang,1),np.median(ang),n1.min(),n2.min(),det_rel.min()))
    out[f'{f}_angle']=dict(min=float(ang.min()),min_inner=float(ang[I].min()),p1=float(np.percentile(ang,1)),median=float(np.median(ang)),gmin1=float(n1.min()),gmin2=float(n2.min()),detmin=float(det_rel.min()))
json.dump(out,open(HERE/'checks.json','w'),indent=1)
