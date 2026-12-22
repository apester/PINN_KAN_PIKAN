import json, hashlib, zipfile
from pathlib import Path
import numpy as np
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent if (HERE.parent/"inputs").exists() else HERE.parent/"github_d_preparation"))
from R2_D0_forward_preflight import load_anchor,resample,prediction,penalty,clean,lo,hi
from reference_solver import *
from scipy.interpolate import RegularGridInterpolator
m80,anchor,source=load_anchor('F2','H1')
assert source=='af339947ff42c678cc662f2317d4617fed2c2eb25d143624ee1f5d53b42c1d3e'
N=160; dt=.002; alpha=float(anchor['alpha'])
sigma=.01*np.sqrt(np.mean(clean['F2']**2))
data=clean['F2']+sigma*np.random.default_rng([1,FIELD_NAMES.index('F2'),100,100]).standard_normal(clean['F2'].shape)
data_hash=hashlib.sha256(data.tobytes()).hexdigest()
key=dict(protocol='r2d1-v1-fixed-alpha-common-dt002',field='F2',seed=1,reg='H1',N=N,dt=dt,alpha=alpha,source_sha256=source,data_sha256=data_hash)
x=np.linspace(0,L,N+1)
truth=FIELDS['F2'](XE,YE)
def common(m):
 return RegularGridInterpolator((x,x),np.exp(np.clip(m,lo,hi)))(np.stack([YE,XE],axis=-1))
def metrics(m):
 p=prediction(N,dt,lambda X,Y:np.exp(np.clip(m,lo,hi)))
 c=float(np.mean(((p-data)/sigma)**2)); r=penalty(m,L/N,'H1')
 return c+alpha*r,c,r
prev=resample(m80,N)
v0=metrics(prev)
for i,budget in enumerate((40,120),1):
 p=HERE/f'F2_seed1_H1_N160_stage{i}.npz'
 assert zipfile.ZipFile(p).testzip() is None
 with np.load(p,allow_pickle=False) as z:
  m=z['m']; D=z['D_common']; r=json.loads(str(z['record']))
  assert m.shape==(161,161) and D.shape==(81,81) and np.isfinite(m).all() and np.isfinite(D).all()
  assert r['key']==key and r['stage']==i and r['budget']==budget
  assert r['previous_sha256']==hashlib.sha256(np.ascontiguousarray(prev).tobytes()).hexdigest()
  np.testing.assert_allclose(D,common(m),rtol=1e-12,atol=1e-12)
  v=metrics(m); np.testing.assert_allclose(v,[r[k] for k in ('J','chi2','R')],rtol=1e-8,atol=1e-10)
  np.testing.assert_allclose(v0[:2],[r['initial_J'],r['initial_chi2']],rtol=1e-8,atol=1e-10)
  D0=common(prev); err=rel(D,truth); inner=rel(D[INNER],truth[INNER]); jchange=(v0[0]-v[0])/abs(v0[0]); echange=err-rel(D0,truth); gchange=rel(D,D0)
  np.testing.assert_allclose([err,inner,jchange,echange,gchange],[r[k] for k in ('D_err','D_err_inner','relative_J_improvement','D_err_change','D_grid_relative_change')],rtol=1e-8,atol=1e-10)
  assert r['flag']==bool(abs(jchange)>.01 or abs(echange)>.01 or gchange>.02)
  assert r['discrepancy_feasible']==bool(v[1]<=1)
  assert r['clamp_fraction']==float(np.mean((m<=lo)|(m>=hi)))
  tr=np.array(r['trace']); assert tr.shape==(r['closure_evals'],3) and np.isfinite(tr).all() and 0<r['iterations']<=budget
  np.testing.assert_allclose(tr[:,0],tr[:,1]+alpha*tr[:,2],rtol=1e-12,atol=1e-12)
  assert v[0]<=v0[0]+1e-8
  print('PASS stage',i,'CPU',v,'max objective component delta',max(abs(np.array(v)-np.array([r[k] for k in ('J','chi2','R')]))),'flag',r['flag'], 'hash', hashlib.sha256(p.read_bytes()).hexdigest())
  prev=m;v0=v
print('ALL PASS')


# Compare all final estimates after verifying common protocol metadata.
fields={}; records={}
for n in (40,80,160):
 folder=HERE if n==160 else HERE.parent/f'N{n}-pilot'
 if not folder.exists(): folder=HERE.parent/f'R2_D1_N{n}_archive'
 with np.load(folder/f'F2_seed1_H1_N{n}_stage2.npz',allow_pickle=False) as z:
  fields[n]=z['D_common'].copy(); records[n]=json.loads(str(z['record']))
 assert {k:v for k,v in records[n]['key'].items() if k!='N'}=={k:v for k,v in key.items() if k!='N'}
for a,b in ((40,80),(80,160),(40,160)):
 print(f'{a}->{b}: full={rel(fields[a],fields[b]):.12g}, inner={rel(fields[a][INNER],fields[b][INNER]):.12g}, truth-normalized={np.linalg.norm(fields[a]-fields[b])/np.linalg.norm(truth):.12g}')
print('Fields difference contraction (80-160)/(40-80), truth norm common:',np.linalg.norm(fields[80]-fields[160])/np.linalg.norm(fields[40]-fields[80]))
for n,r in records.items(): print(n,'J',r['J'],'chi2',r['chi2'],'R',r['R'],'full_error',r['D_err'],'inner_error',r['D_err_inner'],'final sensitivity flag',r['flag'])
