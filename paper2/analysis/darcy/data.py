from pathlib import Path
HERE = Path(__file__).resolve().parent
import sys; sys.path.insert(0, str(HERE)); from darcy import *
import json
FN=['F1','F2','F3','F4']
def observations(f, eta, seed, ref):
    """Noisy pressures (100 sensors x 2 experiments) and flow rates. Pressure noise eta*rms(p_j) per experiment, flow-rate noise 1 %."""
    rng=np.random.default_rng([seed, FN.index(f), int(round(eta*1e4)), 100, 7])   # extra stream id 7: Darcy
    d=[];sp_=[];Qt=[];sq=[]
    for e in (1,2):
        xc,P,Q,_=ref[(f,e)]; c=at(xc,P,SX,SY); s=eta*np.sqrt(np.mean(c**2))
        d.append(c+s*rng.standard_normal(c.size)); sp_.append(s)
        Qt.append(Q*(1+0.01*rng.standard_normal())); sq.append(0.01*abs(Q))
    return d,sp_,Qt,sq
def Phi(model,d,sp_,Qt,sq):
    t=0.0
    for j,e in enumerate((1,2)):
        xc,P,Q,_=model[e]; t+=np.sum((at(xc,P,SX,SY)-d[j])**2)/sp_[j]**2 + (Q-Qt[j])**2/sq[j]**2
    return t
ref={(f,e):solve(FIELDS[f],320,e) for f in FIELDS for e in (1,2)}
res={}
for f in FIELDS:
    m320={e:ref[(f,e)] for e in (1,2)}; m80={e:solve(FIELDS[f],80,e) for e in (1,2)}
    for eta in (0.01,0.05,0.10):
        a=[];b=[]
        for s in range(7):
            obs=observations(f,eta,s,ref); a.append(Phi(m320,*obs)); b.append(Phi(m80,*obs))
        # pure model error of the 80x80 classical grid, in units of the noise
        c=[]
        for e in (1,2):
            xc,P,Q,_=ref[(f,e)]; cl=at(xc,P,SX,SY); s=eta*np.sqrt(np.mean(cl**2)); x8,P8,Q8,_=m80[e]
            c.append(np.sum((at(x8,P8,SX,SY)-cl)**2)/s**2+(Q8-Q)**2/(0.01*Q)**2)
        print(f'{f} eta={eta}: Phi(true k, ref grid) mean {np.mean(a):6.1f} [{min(a):.0f}-{max(a):.0f}] | Phi(true k, 80x80) mean {np.mean(b):6.1f} | model-error part on 80x80: {sum(c):.2e}')
        res[f'{f}_{eta}']=dict(phi_ref=a,phi80=b,model=sum(c))
# pressure rms and flow rates
for f in FIELDS:
    for e in (1,2):
        xc,P,Q,_=ref[(f,e)]; c=at(xc,P,SX,SY); print(f,e,'rms p %.3f  Q %.4f'%(np.sqrt(np.mean(c**2)),Q))
json.dump(res,open(HERE/'data_check.json','w'),indent=1)
