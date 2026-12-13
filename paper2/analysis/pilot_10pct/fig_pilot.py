"""Figure fig:pilot (paper 2, Section 6.1): pilot errors and forward misfits, seeds 0-2, 10 % and 1 % noise.
Inputs: per_seed_10pct.csv (this folder) and ../pilot_1pct/per_seed_1pct.csv. Output: fig_pilot.pdf next to this script."""
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
here = Path(__file__).resolve().parent
plt.rcParams.update({'font.size': 9, 'axes.titlesize': 9, 'axes.labelsize': 9, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.titlelocation': 'left', 'pdf.fonttype': 42,
                     'savefig.bbox': 'tight', 'savefig.dpi': 400})
d10 = pd.read_csv(here / 'per_seed_10pct.csv'); d1 = pd.read_csv(here.parent / 'pilot_1pct' / 'per_seed_1pct.csv')
cats = ['KAN', 'H1', 'L', 'U', '2S']; labels = ['KAN', r'$H^1$', '+L', '+U', '+2S']
col = {'KAN': '#7A7A7A', 'H1': '#3A3A3A', 'L': '#C0392B', 'U': '#4A78B0', '2S': '#3E9A6B'}
mk = {'KAN': 'o', 'H1': 's', 'L': 'D', 'U': '^', '2S': 'v'}
def long(d):
    rows = []
    for f in ('F3', 'F4'):
        sub = d[d.field == f]; ref = sub.drop_duplicates('seed').sort_values('seed')
        for s, b, h in zip(ref.seed, ref.base, ref.H1):
            rows += [dict(field=f, m='KAN', seed=s, e=b, rf=np.nan), dict(field=f, m='H1', seed=s, e=h, rf=1.0)]
        for _, r in sub.iterrows(): rows.append(dict(field=f, m=r['method'], seed=r['seed'], e=r['D_err'], rf=r['rho_fwd']))
    return pd.DataFrame(rows)
L10, L1 = long(d10), long(d1)
gap = len(cats) + 1.2
xpos = {(f, m): i + k * gap for k, f in enumerate(('F3', 'F4')) for i, m in enumerate(cats)}
fig, axs = plt.subplots(2, 2, figsize=(7.2, 4.6), gridspec_kw=dict(height_ratios=[1.35, 1], hspace=0.12, wspace=0.36), sharex=True)
for j, (L, title) in enumerate([(L10, '10 % noise: +L cuts the error'), (L1, '1 % noise: every remedy loses accuracy')]):
    ax, axr = axs[0, j], axs[1, j]
    for (f, m), g in L.groupby(['field', 'm']):
        x = xpos[(f, m)]; jit = (np.arange(3) - 1) * 0.13
        ax.scatter(x + jit, g.e, s=16, marker=mk[m], facecolor='white', edgecolor=col[m], lw=1.0, zorder=3)
        ax.plot([x - 0.3, x + 0.3], [g.e.mean()] * 2, color=col[m], lw=2.0, zorder=2)
        if m not in ('KAN', 'H1'):
            axr.scatter(x + jit, g.rf, s=16, marker=mk[m], facecolor='white', edgecolor=col[m], lw=1.0, zorder=3)
            axr.plot([x - 0.3, x + 0.3], [g.rf.mean()] * 2, color=col[m], lw=2.0, zorder=2)
    for k, f in enumerate(('F3', 'F4')):
        ax.hlines(L[(L.field == f) & (L.m == 'KAN')].e.mean(), k * gap - 0.5, k * gap + len(cats) - 0.5, color=col['KAN'], lw=0.8, ls=(0, (3, 2)))
    axr.axhline(1.0, color='#6B6B6B', lw=0.8, ls=(0, (3, 2)))
    ax.set_title(title); ax.set_ylim(0, None); ax.margins(y=0.06); axr.set_ylim(0.8, 3.1)
    ax.set_ylabel(r'Error in $D$, $e_D$'); axr.set_ylabel(r'Forward misfit $\rho_{\mathrm{fwd}}$')
    axr.set_xticks([xpos[(f, m)] for f in ('F3', 'F4') for m in cats]); axr.set_xticklabels(labels * 2)
    for k, f in enumerate(('F3', 'F4')):
        axr.annotate({'F3': 'F3, sharp interface', 'F4': 'F4, thin ridge'}[f], xy=(k * gap + 2, 0), xycoords=('data', 'axes fraction'),
                     xytext=(0, -24), textcoords='offset points', ha='center', va='top', fontsize=8)
    ax.set_xlim(-0.7, gap + len(cats) - 0.3); ax.tick_params(labelbottom=False)
    for a, letter in ((ax, 'abcd'[j]), (axr, 'abcd'[j + 2])):
        a.text(-0.18, 1.02, letter, transform=a.transAxes, fontweight='bold', fontsize=10, va='bottom')
axs[0, 0].text(0.02, 0.97, '↓ lower = better', transform=axs[0, 0].transAxes, fontsize=8, color='#6B6B6B', va='top')
fig.savefig(here / 'fig_pilot.pdf')
