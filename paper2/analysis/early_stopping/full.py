import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); from pikan_paths import pikan_root, results_dir
import json, numpy as np
from scipy import stats
sys.path.insert(0, str(HERE)); from stop2 import load, net_stop
def cls_dp(r, tau=1.0):
    p=r['path']; ok=[i for i,x in enumerate(p) if x['chi2']<=tau]
    return p[ok[0] if ok else int(np.argmin([x['chi2'] for x in p]))]['D_err']
def gm(a,b):
    lr=np.log(np.array(a)/np.array(b)); t=stats.ttest_1samp(lr,0)
    return np.exp(lr.mean()), int((lr<0).sum()), t.pvalue
S=range(7)
print('H1 keys', list(load('H1','F3','0.1',0).keys())[:12], load('H1','F3','0.1',0)['path'][0].keys())
for f in ('F3','F4'):
  for n in ('0.05','0.1'):
    k=[net_stop(load('KANu16-MLPD',f,n,s)) for s in S]; h=[cls_dp(load('H1',f,n,s)) for s in S]
    h2=[load('H1',f,n,s).get('D_err') for s in S]
    st=[x['stop'] for x in k]; be=[x['best'] for x in k]; fi=[x['final'] for x in k]
    print(f'{f} {n}: H1 dp {np.mean(h):.3f} (D_err field {np.mean(h2):.3f}) | final {np.mean(fi):.4f} stop {np.mean(st):.4f} best {np.mean(be):.4f}')
    print('   stop vs H1  ratio %.3f wins %d p %.4f'%gm(st,h), '| best vs H1 ratio %.3f wins %d p %.4f'%gm(be,h), '| stop vs final ratio %.3f wins %d p %.4f'%gm(st,fi))
