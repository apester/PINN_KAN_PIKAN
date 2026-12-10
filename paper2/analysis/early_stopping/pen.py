import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); from pikan_paths import pikan_root, results_dir
import json, numpy as np
R=str(results_dir())+'/'
def load(m,f,n,s): return json.load(open(f'{R}{m}_{f}_n{n}_s100_seed{s}.json'))
for f in ('F3','F4'):
  for n,S in (('0.01',range(3)),('0.05',range(7)),('0.1',range(7))):
    rs=[load('KANu16-MLPD+R',f,n,s) for s in S]; base=[load('KANu16-MLPD',f,n,s)['D_err'] for s in S]
    bfin=[r['hist'][-1]['beta'] for r in rs]; bmax=[max(x['beta'] for x in r['hist']) for r in rs]
    rho=[r['hist'][-1]['l_data']/r['noise']**2 for r in rs]
    capped=sum(b>=999 for b in bmax)
    print(f'{f} {n} ({len(rs)} seeds): D_err +R {np.mean([r["D_err"] for r in rs]):.3f} vs base {np.mean(base):.3f} | beta final median {np.median(bfin):.2g} max {max(bmax):.3g} capped {capped}/{len(rs)} | rho_final mean {np.mean(rho):.2f} range {min(rho):.2f}-{max(rho):.2f}')
r=load('KANu16-MLPD+R','F4','0.1',0); print([ (x['step'], round(x['beta'],3), round(x['l_data']/0.01,2)) for x in r['hist'][::3]])
print({k:v for k,v in r.items() if k not in ('hist',)})
