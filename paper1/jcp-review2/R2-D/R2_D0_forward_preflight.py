"""Fixed-coefficient mesh/time control, independent NumPy/SciPy CPU solver."""
import csv,json,hashlib
from pathlib import Path
import numpy as np
from scipy.interpolate import RegularGridInterpolator
from reference_solver import *
ROOT=Path(__file__).resolve().parent
IN=ROOT/'inputs'
with np.load(IN/'observations.npz',allow_pickle=False) as z:clean={f:z['clean_'+f].copy() for f in ('F2','F3')}
lo,hi=np.log(.01),np.log(10.)
def load_anchor(f,reg):
 p=next(IN.glob(f'{f}_seed1_{reg}_*.npz'))
 with np.load(p,allow_pickle=False) as z:
  m=z['m'].copy();D=z['D'].copy();rec=json.loads(str(z['record']))
 assert m.shape==D.shape==(81,81) and np.isfinite(m).all()
 np.testing.assert_allclose(D,np.exp(np.clip(m,lo,hi)),rtol=1e-12,atol=1e-12)
 assert (rec['row']['field'],rec['row']['seed'],rec['row']['reg'])==(f,1,reg)
 return m,rec['row'],hashlib.sha256(p.read_bytes()).hexdigest()
def resample(m,N):
 x=np.linspace(0,L,N+1);X,Y=np.meshgrid(x,x,indexing='xy')
 return RegularGridInterpolator((xe,xe),m)(np.stack([Y,X],axis=-1))
def prediction(N,dt,D):
 x,states=solve_var(N,D,CX,CY,OBS_T,dt_override=dt)
 return np.stack([RegularGridInterpolator((x,x),states[t])(np.stack([SY,SX],axis=-1)) for t in OBS_T])
def penalty(m,h,reg):
 gx=np.diff(m,axis=1)/h;gy=np.diff(m,axis=0)/h
 return float((gx**2).mean()+(gy**2).mean()) if reg=='H1' else float(np.sqrt(gx[:-1,:]**2+gy[:,:-1]**2+.01**2).mean())
def main():
 rows=[]
 for f in ('F2','F3'):
  sigma=.01*np.sqrt(np.mean(clean[f]**2))
  target=clean[f]+sigma*np.random.default_rng([1,FIELD_NAMES.index(f),100,100]).standard_normal(clean[f].shape)
  for kind in ('truth','H1','TV2'):
   if kind=='truth':m80=None;old={};sha=''
   else:m80,old,sha=load_anchor(f,kind)
   vals={}
   for N in (40,80,160):
    m=None if m80 is None else resample(m80,N)
    fn=FIELDS[f] if m is None else (lambda X,Y:np.exp(np.clip(m,lo,hi)))
    for dt in (.002,.001):
     pr=prediction(N,dt,fn)
     assert np.isfinite(pr).all()
     vals[N,dt]=pr
     chi=float(np.mean(((pr-target)/sigma)**2))
     R=None if m is None else penalty(m,L/N,kind)
     J=None if R is None else chi+old['alpha']*R
     if N==80 and dt==.002 and m is not None:
      for a,b in [(chi,old['chi2']),(R,old['R']),(J,old['J'])]:assert np.isclose(a,b,rtol=1e-10,atol=1e-11),(f,kind,a,b)
     rows.append(dict(field=f,kind=kind,N=N,dt=dt,alpha=old.get('alpha',''),chi2=chi,R=R,J=J,clean_normalized_RMS=float(np.sqrt(np.mean(((pr-clean[f])/sigma)**2))),source_sha256=sha))
   for r in rows[-6:]:
    pr=vals[r['N'],r['dt']]
    r['mesh_vs_N160_normalized_RMS']=float(np.sqrt(np.mean(((pr-vals[160,r['dt']])/sigma)**2)))
    r['time_step_change_normalized_RMS']=float(np.sqrt(np.mean(((vals[r['N'],.002]-vals[r['N'],.001])/sigma)**2)))
   print(f,kind,'PASS',flush=True)
 with (ROOT/'forward_preflight.csv').open('w',newline='') as fp:
  w=csv.DictWriter(fp,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 print('PASS',len(rows),'forward evaluations; 4 N80 legacy anchors recomputed')
if __name__=='__main__':main()
