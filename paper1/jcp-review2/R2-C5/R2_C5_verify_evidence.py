"""Independent CPU endpoint audit of C5 (NumPy/SciPy, no GPU)."""
import ast,base64,csv,hashlib,io,json,re,sys
from pathlib import Path
import numpy as np
from scipy.interpolate import RegularGridInterpolator
from original_reference import *
d=Path(sys.argv[1])
nb=json.loads(Path(__file__).with_name('PIKAN_Paper1_JCP_R2_C5_Seed_Replication.ipynb').read_text())
s=''.join(nb['cells'][3]['source'])
setup=dict(np.load(io.BytesIO(base64.b64decode(re.search(r"base64\.b64decode\('([^']+)'\)",s).group(1))),allow_pickle=False))
baseline=next(ast.literal_eval(x.value) for x in ast.parse(''.join(nb['cells'][1]['source'])).body if isinstance(x,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='BASELINES' for t in x.targets))
def close(a,b): assert np.isclose(a,b,rtol=1e-10,atol=1e-11),(a,b)
def read(p):
 with np.load(p,allow_pickle=False) as z:return z['m'].copy(),z['D'].copy(),json.loads(str(z['record']))
def cpu(m,D,f,seed,a):
 clean=setup['clean_'+f];sigma=.01*np.sqrt(np.mean(clean**2))
 target=clean+sigma*np.random.default_rng([seed,FIELD_NAMES.index(f),100,100]).standard_normal(clean.shape)
 x,us=solve_var(80,lambda X,Y:D,CX,CY,OBS_T)
 pred=np.stack([RegularGridInterpolator((x,x),us[t])(np.stack([SY,SX],axis=-1)) for t in OBS_T])
 chi=np.mean(((pred-target)/sigma)**2)
 gx=(m[:-1,1:]-m[:-1,:-1])/.025;gy=(m[1:,:-1]-m[:-1,:-1])/.025
 R=np.sqrt(gx*gx+gy*gy+.01**2).mean()
 return chi+a*R,chi,R
def csvmatch(c,r):
 assert set(c)==set(r)
 for k,v in r.items():
  if isinstance(v,bool):assert c[k]==str(v)
  elif isinstance(v,(int,float)):close(float(c[k]),v)
  else:assert c[k]==v
rows=list(csv.DictReader((d/'replication_endpoints.csv').open()))
pairs=list(csv.DictReader((d/'replication_pair_selection.csv').open()))
assert len(rows)==8 and len(pairs)==4
assert len(list(d.glob('*restart240*.npz')))==8 and len(list(d.glob('*budget120*.npz')))==8
for f in ('F2','F3'):
 for seed in (1,2):
  results=[]
  for i in (2,1):
   a=np.geomspace(10,1e-4,11)[i]
   src=d/f'{f}_seed{seed}_TV2_budget120_alpha{i:02d}.npz'
   dst=d/f'{f}_seed{seed}_TV2_restart240_alpha{i:02d}.npz'
   pm,pD,old=read(src);m,D,rec=read(dst);p=old['row'];r=rec['row'];tr=rec['trace']
   assert old['protocol']=='r2c-full-v1-N80-alpha11-float64' and rec['protocol']=='r2c5-seed-replication-v1-N80-TV2-extra240'
   assert hashlib.sha256(src.read_bytes()).hexdigest()==rec['source_sha256']
   assert p['N']==80 and p['budget']==p['iterations']==120
   for k,v in baseline[(f,seed,i)].items():close(p[k],v)
   truth=FIELDS[f](XE,YE)
   for u,v,q in [(pm,pD,p),(m,D,r)]:
    assert (q['field'],q['seed'],q['reg'],q['alpha'])==(f,seed,'TV2',a)
    assert u.shape==v.shape==(81,81) and np.isfinite(u).all() and np.isfinite(v).all()
    np.testing.assert_allclose(v,np.exp(np.clip(u,np.log(.01),np.log(10.))),rtol=1e-12,atol=1e-12)
    for k,val in zip(('J','chi2','R'),cpu(u,v,f,seed,a)):close(q[k],val)
    for k,val in [('D_err',rel(v,truth)),('D_err_inner',rel(v[INNER],truth[INNER])),('clamp_fraction',np.mean((u<=np.log(.01))|(u>=np.log(10.))))]:close(q[k],val)
   for k,v in [('initial_J',p['J']),('chi2_initial',p['chi2']),('D_err_initial',p['D_err']),('gradient_inf_initial',p['gradient_inf']),('D_grid_relative_change',rel(D,pD)),('D_err_change',rel(D,truth)-p['D_err']),('relative_J_improvement',(p['J']-r['J'])/p['J'])]:close(r[k],v)
   assert r['iterations']==240 and r['J']<=r['initial_J']
   assert len(tr)==r['closure_evals'] and [x['closure'] for x in tr]==list(range(1,len(tr)+1))
   assert np.isfinite([[x[k] for k in ('J','chi2','R')] for x in tr]).all()
   for x in tr:close(x['J'],x['chi2']+a*x['R'])
   close(tr[0]['J'],r['initial_J']);close(tr[-1]['J'],r['J'])
   assert r['flag']==(abs(r['relative_J_improvement'])>.01 or abs(r['D_err_change'])>.01 or r['D_grid_relative_change']>.02)
   assert r['discrepancy_feasibility_changed']==((r['chi2_initial']<=1)!=(r['chi2']<=1))
   match=[x for x in rows if (x['field'],int(x['seed']),float(x['alpha']))==(f,seed,a)];assert len(match)==1
   csvmatch(match[0],r);results.append(r)
   print(f,seed,a,'PASS', 'J',r['J'],'chi2',r['chi2'],'D_err',r['D_err'],'flag',r['flag'],flush=True)
  feasible=[q['alpha'] for q in results if q['chi2']<=1]
  assert feasible
  largest=max(feasible)
  c=next(x for x in pairs if (x['field'],int(x['seed']))==(f,seed))
  csvmatch(c,dict(field=f,seed=seed,original_alpha=1.,largest_feasible_among_extended_pair=largest,selection_changed=largest!=1.,both_pass_sensitivity=all(not q['flag'] for q in results)))
print('PASS: all eight source/endpoint pairs and four selection rows independently verified. Gradients and optimizer history not recomputed.')
