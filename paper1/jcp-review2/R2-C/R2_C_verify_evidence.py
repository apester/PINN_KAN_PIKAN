import pandas as pd,numpy as np,zipfile,io,json,itertools
from pathlib import Path
import argparse
parser=argparse.ArgumentParser(description='Verify R2-C exported evidence against all raw checkpoints.')
parser.add_argument('folder',nargs='?',default='.',type=Path)
p=parser.parse_args().folder
e=pd.read_csv(p/'optimizer_endpoints.csv')
t=pd.read_csv(p/'closure_trials.csv')
s=pd.read_csv(p/'paired_budget_sensitivity.csv')
d=pd.read_csv(p/'discrepancy_selection.csv')
keys=['field','seed','reg','budget','alpha']
expected={(f,i,r,b,a) for f,i,r,b,a in itertools.product(['F2','F3'],range(3),['H1','TV2'],[40,120],np.geomspace(10,1e-4,11))}
records=[];trace=[];grids={};checks=[]
archive=p/'JCP_R2_C_full_checkpoints_v1.zip'
if archive.exists():
 z=zipfile.ZipFile(archive)
else:
 parts=sorted((p/'checkpoints').glob('JCP_R2_C_full_checkpoints_v1.zip.part*'))
 assert len(parts)==7, 'Expected seven archive parts'
 z=zipfile.ZipFile(io.BytesIO(b''.join(f.read_bytes() for f in parts)))
files={n:z.read(n) for n in z.namelist() if n.endswith('.npz')}
supplement=list(p.glob('*.npz'))+list((p/'checkpoints'/'supplemental').glob('*.npz'))
assert len({f.name for f in supplement})==len(supplement)
assert not (set(files)&{f.name for f in supplement})
files.update({f.name:f.read_bytes() for f in supplement})
for n,raw in files.items():
 with np.load(io.BytesIO(raw),allow_pickle=False) as a:
  rec=json.loads(str(a['record']));row=rec['row'];k=tuple(row[x] for x in keys)
  assert rec['protocol']=='r2c-full-v1-N80-alpha11-float64'
  assert a['m'].shape==a['D'].shape==(81,81) and np.isfinite(a['m']).all() and np.isfinite(a['D']).all()
  assert np.allclose(a['D'],np.exp(np.clip(a['m'],np.log(.01),np.log(10.))),rtol=1e-12,atol=1e-12)
  records.append(row);trace.extend(rec['trace']);grids[k]=a['D'].copy()
assert set(grids)==expected and len(records)==264
def cmp(a,b,k):
 a=a.sort_values(k).reset_index(drop=True);b=b.sort_values(k).reset_index(drop=True)
 assert a.shape==b.shape,(a.shape,b.shape)
 for c in a:
  if pd.api.types.is_numeric_dtype(a[c]): assert np.allclose(a[c],b[c],rtol=1e-12,atol=1e-12),c
  else: assert (a[c]==b[c]).all(),c
cmp(pd.DataFrame(records),e,keys);cmp(pd.DataFrame(trace),t,keys+['closure'])
re=[];ds=[]
for (f,i,r),g in e.groupby(['field','seed','reg']):
 lo=g[g.budget==40].sort_values('alpha',ascending=False);hi=g[g.budget==120].sort_values('alpha',ascending=False)
 for a,b in zip(lo.itertuples(),hi.itertuples()):
  A=min(expected,key=lambda k: abs(k[-1]-a.alpha) if k[:-1]==(f,i,r,40) else np.inf)
  B=(*A[:-2],120,A[-1])
  change=(a.J-b.J)/abs(a.J);err=b.D_err-a.D_err;grid=np.linalg.norm(grids[B]-grids[A])/np.linalg.norm(grids[A])
  re.append(dict(field=f,seed=i,reg=r,alpha=a.alpha,J_low=a.J,J_high=b.J,relative_J_improvement=change,D_err_low=a.D_err,D_err_high=b.D_err,D_err_change=err,D_grid_relative_change=grid,grad_inf_low=a.gradient_inf,grad_inf_high=b.gradient_inf,flag=abs(change)>.01 or abs(err)>.01 or grid>.02))
 def pick(g):
  h=g[g.chi2<=1];return (h.iloc[0],True) if len(h) else (g.loc[g.chi2.idxmin()],False)
 a,x=pick(lo);b,y=pick(hi)
 ds.append(dict(field=f,seed=i,reg=r,alpha_low=a.alpha,alpha_high=b.alpha,dp_met_low=x,dp_met_high=y,chi2_low=a.chi2,chi2_high=b.chi2,D_err_low=a.D_err,D_err_high=b.D_err,selection_changed=a.alpha!=b.alpha or x!=y))
cmp(pd.DataFrame(re),s,['field','seed','reg','alpha']);cmp(pd.DataFrame(ds),d,['field','seed','reg'])
print('CHECKPOINT/CSV AUDIT PASSED',len(records),len(trace),len(s),len(d))
print('GPU',e.groupby(['gpu','budget']).size().to_dict())
print('nonfinite endpoint',np.isfinite(e.select_dtypes('number')).all().all(),'clamp max',e.clamp_fraction.max(),'J final > init',sum(e.J>e.initial_J),'trace count mismatch',sum(e.closure_evals!=t.groupby(keys).size().reindex(pd.MultiIndex.from_frame(e[keys])).to_numpy()))
s['Jflag']=s.relative_J_improvement.abs()>.01;s['Dflag']=s.D_err_change.abs()>.01;s['gridflag']=s.D_grid_relative_change>.02
s['worse']=s.relative_J_improvement<0;s['worse_material']=s.relative_J_improvement<-.01
print('FLAGS TOTAL',s[['flag','Jflag','Dflag','gridflag','worse','worse_material']].sum().to_dict())
print('FLAGS GROUP\n',s.groupby(['field','reg'])[['flag','Jflag','Dflag','gridflag','worse','worse_material']].sum().to_string())
print('GROUP MEDIANS\n',s.groupby(['field','reg'])[['relative_J_improvement','D_err_change','D_grid_relative_change','grad_inf_low','grad_inf_high']].median().to_string())
print('RANGES\n',s[['relative_J_improvement','D_err_change','D_grid_relative_change']].agg(['min','median','max']).to_string())
print('STATIONARITY\n',e.groupby('budget').agg(n=('J','size'),grad_min=('gradient_inf','min'),grad_median=('gradient_inf','median'),grad_max=('gradient_inf','max'),grad_tol=('gradient_inf',lambda x:sum(x<=1e-10))).to_string())
print('budget hits',e.assign(hit=e.iterations==e.budget).groupby('budget').hit.sum().to_dict())
print('DP GROUP\n',d.groupby(['field','reg']).agg(dp40=('dp_met_low','sum'),dp120=('dp_met_high','sum'),change=('selection_changed','sum'),err40=('D_err_low','median'),err120=('D_err_high','median')).to_string())
print('DP FULL\n',d.to_string(index=False))
print('DP SELECTED FLAGS (120 selections, paired same alpha)\n',s.merge(d[['field','seed','reg','alpha_high']],left_on=['field','seed','reg','alpha'],right_on=['field','seed','reg','alpha_high'])[['field','seed','reg','alpha','flag','relative_J_improvement','D_err_change','D_grid_relative_change','grad_inf_high']].to_string(index=False))
print('LARGEST FIELD CHANGES\n',s.nlargest(5,'D_grid_relative_change').to_string(index=False))
print('total compute sec',e.seconds.sum(),'by budget',e.groupby('budget').seconds.agg(['sum','median','max']).to_dict())
