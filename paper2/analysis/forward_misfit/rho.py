import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); from pikan_paths import pikan_root, results_dir
import sys, json, numpy as np
sys.path.insert(0, str(HERE)); import libnp as V
from scipy.interpolate import RegularGridInterpolator as RGI
V.load_setup(str(pikan_root() / 'v10' / 'setup.npz'))
R=str(results_dir())+'/'
xe=np.linspace(0,2,81)
def fwd_obs(Dg, N=160):
    f=RGI((xe,xe),Dg)          # Dg indexed [y,x] (meshgrid 'xy')
    x,out=V.solve_var(N, lambda X,Y: f(np.c_[Y.ravel(),X.ravel()]).reshape(X.shape), V.CX, V.CY, V.OBS_T)
    return np.concatenate([RGI((x,x),out[t],method='cubic')(np.c_[V.SY,V.SX]) for t in V.OBS_T])
def rho_fwd(Dg, field, noise, seed):
    d,rms,_=V.observations(field,noise,seed)
    return np.mean((fwd_obs(Dg)-d)**2)/(noise*rms)**2
if __name__=='__main__':
    # validation with the true field
    for f in ('F3','F4'):
        Dt=V.SETUP[f'Dtrue_{f}']; c=V.SETUP[f'clean_{f}'].ravel(); u=fwd_obs(Dt)
        rms=np.sqrt(np.mean(c**2)); print(f,'disc err rel to 1pct noise: rho_clean=%.4f'%(np.mean((u-c)**2)/(0.01*rms)**2),
              'rho with noise 10%% seeds: '+' '.join('%.2f'%rho_fwd(Dt,f,0.1,s) for s in range(3)))
    z=np.load(R+'KANu16-MLPD_F3_n0.1_s100_seed0_grids.npz'); print({k:z[k].shape for k in z.files})
