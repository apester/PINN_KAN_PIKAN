import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); from pikan_paths import pikan_root, results_dir
sys.path.insert(0, str(HERE))
from rho import *
rows=[]
for f in ('F3','F4'):
  for n in (0.01,0.05,0.1):
    for s in range(7):
      key=f'KANu16-MLPD_{f}_n{n}_s100_seed{s}'
      Dg=np.load(R+key+'_grids.npz')['D_grid']; r=json.load(open(R+key+'.json'))
      derr=V.rel(Dg,V.SETUP[f'Dtrue_{f}'])
      rn=r['hist'][-1]['l_data']/n**2
      rf=rho_fwd(Dg,f,n,s)
      h=json.load(open(f'{R}H1_{f}_n{n}_s100_seed{s}.json')) if n>0.01 else None
      rh=None
      if h:
          p=h['path']; ok=[i for i,x in enumerate(p) if x['chi2']<=1.0]; rh=p[ok[0] if ok else int(np.argmin([x['chi2'] for x in p]))]['chi2']
      rows.append(dict(field=f,noise=n,seed=s,D_err=derr,D_err_json=r['D_err'],rho_net=rn,rho_fwd=rf,rho_h1=rh))
json.dump(rows,open(HERE/'rho_rows.json','w'),indent=1)
import collections
for f in ('F3','F4'):
  for n in (0.01,0.05,0.1):
    g=[x for x in rows if x['field']==f and x['noise']==n]
    a=lambda k: np.array([x[k] for x in g if x[k] is not None])
    print(f,n,'Derr chk %.3f/%.3f'%(a('D_err').mean(),a('D_err_json').mean()),
      '| rho_net %.2f (%.2f-%.2f)'%(a('rho_net').mean(),a('rho_net').min(),a('rho_net').max()),
      '| rho_fwd %.2f (%.2f-%.2f)'%(a('rho_fwd').mean(),a('rho_fwd').min(),a('rho_fwd').max()),
      '| H1 %s'%('%.2f'%a('rho_h1').mean() if len(a('rho_h1')) else '-'))
