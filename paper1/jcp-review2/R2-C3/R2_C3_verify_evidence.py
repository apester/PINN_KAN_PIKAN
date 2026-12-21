"""Independent CPU audit of R2-C3. Run with evidence dir; requires original_reference.py and C3 notebook."""
import base64, io, json, hashlib, re, csv, sys
from pathlib import Path
import numpy as np
from scipy.interpolate import RegularGridInterpolator
from original_reference import *
d=Path(sys.argv[1]); nb=json.loads(Path('PIKAN_Paper1_JCP_R2_C3_Confirmation.ipynb').read_text())
s=''.join(nb['cells'][3]['source']); b=re.search(r"base64\.b64decode\('([^']+)'\)",s).group(1)
setup=dict(np.load(io.BytesIO(base64.b64decode(b)),allow_pickle=False))
def read(p):
 with np.load(p,allow_pickle=False) as z: return z['m'].copy(),z['D'].copy(),json.loads(str(z['record']))
def close(a,b,rtol=1e-10,atol=1e-11):
 assert np.isclose(a,b,rtol=rtol,atol=atol),(a,b)
def cpu_metrics(m,D,field):
 clean=setup['clean_'+field]; sigma=.01*np.sqrt(np.mean(clean**2)); target=clean+sigma*np.random.default_rng([0,FIELD_NAMES.index(field),100,100]).standard_normal(clean.shape)
 x,us=solve_var(80,lambda X,Y:D,CX,CY,OBS_T)
 pred=np.stack([RegularGridInterpolator((x,x),us[t])(np.stack([SY,SX],axis=-1)) for t in OBS_T])
 chi=np.mean(((pred-target)/sigma)**2)
 gx=(m[:-1,1:]-m[:-1,:-1])/.025;gy=(m[1:,:-1]-m[:-1,:-1])/.025
 R=np.sqrt(gx*gx+gy*gy+.01**2).mean()
 return chi+R,chi,R
rows=list(csv.DictReader((d/'confirmation_endpoints.csv').open()))
assert len(rows)==2 and {r['field'] for r in rows}=={'F2','F3'}
hashes={'F2':'d69ef54dc34d12c9ce3aa3bfbb196193fd4152ca466ad9a71b1b934655834a96','F3':'a0c9d052bbffe757d29d1910f8d34e2e050785fd8e92ab0093b30c1a05f0c750'}
for field in ('F2','F3'):
 p=d/f'{field}_seed0_TV2_ordinary_extra240_alpha02.npz'
 dest=d/f'{field}_seed0_TV2_ordinary_C3_extra240_alpha02.npz'
 pm,pD,prec=read(p); pr=prec['row']
 m,D,rec=read(dest); r=rec['row']; trace=rec['trace']
 assert hashlib.sha256(p.read_bytes()).hexdigest()==rec['source_sha256']==hashes[field]
 assert prec['protocol']=='r2c2-conditioning-v1-N80-TV2-extra240'
 assert rec['protocol']=='r2c3-confirmation-v1-N80-TV2-extra240'
 for a,b,q in [(pm,pD,pr),(m,D,r)]:
  assert (q['field'],q['seed'],q['reg'],q['alpha'],q['method'])==(field,0,'TV2',1.,'ordinary')
  assert a.shape==b.shape==(81,81) and np.isfinite(a).all() and np.isfinite(b).all()
  np.testing.assert_allclose(b,np.exp(np.clip(a,np.log(.01),np.log(10.))),rtol=1e-12,atol=1e-12)
  t=FIELDS[field](XE,YE)
  for k,v in zip(('J','chi2','R'),cpu_metrics(a,b,field)):close(v,q[k])
  for k,v in [('D_err',rel(b,t)),('D_err_inner',rel(b[INNER],t[INNER])),('clamp_fraction',np.mean((a<=np.log(.01))|(a>=np.log(10.))))]:close(q[k],v)
 for k,v in [('D_grid_relative_change',rel(D,pD)),('D_err_change',rel(D,t)-pr['D_err']),('relative_J_improvement',(pr['J']-r['J'])/pr['J'])]:close(r[k],v)
 for a,b in [('initial_J','J'),('chi2_initial','chi2'),('D_err_initial','D_err'),('gradient_inf_initial','gradient_inf')]:close(r[a],pr[b])
 assert r['iterations']==240 and r['J']<=r['initial_J']
 assert len(trace)==r['closure_evals'] and [x['closure'] for x in trace]==list(range(1,len(trace)+1))
 assert np.isfinite([[x[k] for k in ('J','chi2','R')] for x in trace]).all()
 for x in trace: close(x['J'],x['chi2']+x['R'])
 close(trace[0]['J'],r['initial_J']); close(trace[-1]['J'],r['J'])
 assert r['flag']==(abs(r['relative_J_improvement'])>.01 or abs(r['D_err_change'])>.01 or r['D_grid_relative_change']>.02)
 assert r['discrepancy_feasibility_changed']==((r['chi2_initial']<=1)!=(r['chi2']<=1))
 c=next(x for x in rows if x['field']==field)
 for k,v in r.items():
  if isinstance(v,bool):assert c[k]==str(v)
  elif isinstance(v,(int,float)):close(float(c[k]),v)
  else:assert c[k]==v
 print(field,'PASS','source sha256',rec['source_sha256'],'endpoint sha256',hashlib.sha256(dest.read_bytes()).hexdigest(),'CPU metrics',cpu_metrics(m,D,field),'grid change',rel(D,pD),'closures',len(trace),'flag',r['flag'])
print('PASS: both checkpoint pairs verified independently; raw gradients not independently recomputed.')
