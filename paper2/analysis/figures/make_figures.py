"""Figures fig:fields and fig:rho of paper 2 as PDF (replaces the pgfplots versions, which strain Overleaf's free compile time)."""
import json, sys
from pathlib import Path
import numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'darcy'))
from darcy import F3, F4, SX, SY
try:
    plt.rcParams.update({'text.usetex': True, 'font.family': 'serif', 'font.size': 9})
    plt.figure(); plt.title(r'$\rho$'); plt.savefig('/tmp/_t.pdf'); plt.close()
except Exception:
    plt.rcParams.update({'text.usetex': False, 'mathtext.fontset': 'cm', 'font.family': 'serif', 'font.serif': ['cmr10'], 'axes.formatter.use_mathtext': True, 'axes.unicode_minus': False, 'font.size': 9})
pct = r'\,\%' if plt.rcParams['text.usetex'] else r'$\,$%'
W = 6.0                                     # inches, about \textwidth of elsarticle preprint
# ── fig:fields ───────────────────────────────────────────────────────────────
n = 400; x = (np.arange(n) + 0.5) * 2 / n; X, Y = np.meshgrid(x, x)
fig, axs = plt.subplots(1, 2, figsize=(W, 2.75), constrained_layout=True)
for ax, (name, f) in zip(axs, (('F3, sharp interface', F3), ('F4, thin ridge', F4))):
    im = ax.imshow(f(X, Y), origin='lower', extent=(0, 2, 0, 2), cmap='viridis', vmin=0.3, vmax=0.7, interpolation='bilinear')
    ax.scatter(SX[:50], SY[:50], s=9, c='white', edgecolors='black', linewidths=0.4, label='sensors 1--50 (sparse case)' if plt.rcParams['text.usetex'] else 'sensors 1-50 (sparse case)')
    ax.scatter(SX[50:], SY[50:], s=6, c='black', edgecolors='white', linewidths=0.4, label='sensors 51--100' if plt.rcParams['text.usetex'] else 'sensors 51-100')
    ax.set_title(name); ax.set_xlabel('$x$'); ax.set_xticks([0, 1, 2]); ax.set_yticks([0, 1, 2]); ax.set_aspect('equal')
axs[0].set_ylabel('$y$')
cb = fig.colorbar(im, ax=axs, shrink=0.9, pad=0.02); cb.set_ticks([0.3, 0.4, 0.5, 0.6, 0.7])
fig.savefig(HERE / 'fig_fields.pdf'); plt.close(fig)
# ── fig:rho ──────────────────────────────────────────────────────────────────
rows = json.load(open(HERE.parent / 'forward_misfit' / 'rho_rows.json'))
xpos = {0.01: 1, 0.05: 2, 0.1: 3}
fig, axs = plt.subplots(1, 2, figsize=(W, 2.6), sharey=True, constrained_layout=True)
for ax, f, title in zip(axs, ('F3', 'F4'), ('F3, sharp interface', 'F4, thin ridge')):
    g = [r for r in rows if r['field'] == f]
    ax.scatter([xpos[r['noise']] - 0.12 + (r['seed'] - 3) * 0.02 for r in g], [r['rho_net'] for r in g],
               s=14, facecolors='none', edgecolors='#1f3f8f', linewidths=0.8, label='state network')
    ax.scatter([xpos[r['noise']] + 0.12 + (r['seed'] - 3) * 0.02 for r in g], [r['rho_fwd'] for r in g],
               s=16, marker='^', facecolors='none', edgecolors='#a51c1c', linewidths=0.8, label='forward solution')
    h1 = [np.mean([r['rho_h1'] for r in g if r['noise'] == nz]) for nz in (0.05, 0.1)]
    ax.plot([2, 3], h1, 'ks-', ms=4, lw=1.0, label='$H^1$ inversion')
    ax.axhline(1.0, color='gray', ls='--', lw=0.8, label='noise level')
    ax.set_xticks([1, 2, 3]); ax.set_xticklabels([f'1{pct}', f'5{pct}', f'10{pct}']); ax.set_xlim(0.5, 3.5); ax.set_ylim(0.45, 2.0)
    ax.set_xlabel(r'Noise level $\eta$'); ax.set_title(title); ax.grid(axis='y', color='0.9', lw=0.6)
axs[0].set_ylabel(r'Misfit ratio $\rho$')
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, loc='outside lower center', ncol=4, frameon=False)
fig.savefig(HERE / 'fig_rho.pdf'); plt.close(fig)
print('usetex', plt.rcParams['text.usetex'])
