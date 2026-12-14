"""Figure fig:darcy-classical (paper 2, Section 6.4): true F3 and F4 next to the H1 and TV reconstructions
at 1 % and 10 % noise; each panel is the median-error seed of its configuration.
Run from paper2/analysis/darcy: python ../figures/make_fig_darcy_classical.py"""
import sys, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from pathlib import Path
from scipy.interpolate import RegularGridInterpolator as RGI
HERE = Path(__file__).resolve().parent; DAR = HERE.parent / 'darcy'
sys.path.insert(0, str(DAR)); from darcy import FIELDS
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['cmr10', 'DejaVu Serif'], 'mathtext.fontset': 'cm',
                     'axes.formatter.use_mathtext': True, 'font.size': 9, 'axes.titlesize': 9, 'axes.labelsize': 9,
                     'xtick.labelsize': 7, 'ytick.labelsize': 7, 'savefig.dpi': 400, 'savefig.bbox': 'tight', 'pdf.fonttype': 42})
df = pd.read_csv(DAR / 'darcy_classical_runs.csv'); RES = DAR / 'classical_results'
xc = (np.arange(40) + 0.5) * 2 / 40; xe = np.linspace(0, 2, 81); XE, YE = np.meshgrid(xe, xe, indexing='xy')
def k_on_grid(reg, f, nz, s):
    m = np.load(RES / f'{reg}_{f}_n{nz}_seed{s}_logk_dp.npy').reshape(40, 40)
    return np.exp(RGI((xc, xc), m)(np.c_[np.clip(YE.ravel(), xc[0], xc[-1]), np.clip(XE.ravel(), xc[0], xc[-1])]).reshape(81, 81))
def median_seed(reg, f, nz):
    d = df[(df.reg == reg) & (df.field == f) & np.isclose(df.noise, nz)].sort_values('k_err').reset_index(drop=True)
    r = d.iloc[len(d) // 2]; return int(r.seed), float(r.k_err)
cols = [('true', None, None), ('H1', 0.01, r'$H^1$, 1 %'), ('TV', 0.01, 'TV, 1 %'), ('H1', 0.1, r'$H^1$, 10 %'), ('TV', 0.1, 'TV, 10 %')]
fig, axs = plt.subplots(2, 5, figsize=(6.0, 2.75), gridspec_kw=dict(wspace=0.06, hspace=0.12))
for i, f in enumerate(('F3', 'F4')):
    for j, (reg, nz, lab) in enumerate(cols):
        ax = axs[i, j]
        if reg == 'true': K, txt = FIELDS[f](XE, YE), None
        else:
            s, e = median_seed(reg, f, nz); K = k_on_grid(reg, f, nz, s); txt = f'$e_k={e:.3f}$'
        im = ax.imshow(K, origin='lower', extent=(0, 2, 0, 2), cmap='viridis', vmin=0.3, vmax=0.7, interpolation='nearest')
        ax.set_xticks([]); ax.set_yticks([])
        if i == 0: ax.set_title('true $k$' if reg == 'true' else lab)
        if j == 0: ax.set_ylabel(f, rotation=0, labelpad=12, va='center')
        if txt: ax.text(0.04, 0.04, txt, transform=ax.transAxes, fontsize=7, color='white', va='bottom')
cb = fig.colorbar(im, ax=axs, fraction=0.025, pad=0.015, extend='both'); cb.set_label('$k$'); cb.set_ticks([0.3, 0.4, 0.5, 0.6, 0.7])
fig.savefig(HERE.parent.parent / 'manuscript' / 'fig_darcy_classical.pdf')
