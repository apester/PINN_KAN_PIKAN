import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); from pikan_paths import pikan_root, results_dir
import json, numpy as np
from scipy import stats
R=str(results_dir())+'/'
def load(m,f,n,s): return json.load(open(f'{R}{m}_{f}_n{n}_s100_seed{s}.json'))
def net_stop(r, tau=1.0, k=3):
    h=r['hist']; ld=np.array([x['l_data'] for x in h])
    sm=np.array([np.median(ld[max(0,i-k+1):i+1]) for i in range(len(ld))])
    ok=np.where(sm<=tau*r['noise']**2)[0]; i=int(ok[0]) if len(ok) else len(h)-1
    return dict(stop=h[i]['D_err'], frac=h[i]['step']/h[-1]['step'], hit=bool(len(ok)), final=r['D_err'], best=min(x['D_err'] for x in h),
                rho_final=h[-1]['l_data']/r['noise']**2, rho_min=min(x['l_data'] for x in h)/r['noise']**2)
if __name__ == '__main__':
 seeds=eval(sys.argv[1]) if len(sys.argv)>1 else range(3)   # e.g. python stop2.py "range(7)"
 for tau in (1.0,1.1):
   print('tau',tau)
   for f in ('F3','F4'):
     for n in ('0.01','0.05','0.1'):
       rs=[net_stop(load('KANu16-MLPD',f,n,s),tau) for s in seeds]
       m=lambda k: np.mean([r[k] for r in rs])
       print(f'  {f} {n}: final {m("final"):.3f} stop {m("stop"):.3f} best {m("best"):.3f} | hit {sum(r["hit"] for r in rs)}/{len(rs)} stopfrac {m("frac"):.2f} rho_final {m("rho_final"):.2f} rho_min {m("rho_min"):.2f}')
