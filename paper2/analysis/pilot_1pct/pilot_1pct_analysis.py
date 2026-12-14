"""Paper 2 - pilot at 1 % noise (Section 5.7): per-seed errors, paired contrasts and pass rule (b).

Reads the v19 runs (seeds 0-2) and the companion-study baselines (unregularised KAN in v10; H1 seeds 0-2 in v9,
seeds 3-6 in v10). Uses final_stats.py (paper2/analysis/stats) for loading and the paired statistics.

Usage (from Colab/Pikan): python paper2/analysis/pilot_1pct/pilot_1pct_analysis.py
Writes per_seed_1pct.csv, contrasts_1pct.csv and pass_rule_1pct.csv next to this script.
"""
import json, shutil, sys, tempfile, importlib.util
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PIKAN = HERE.parents[2]                      # .../Colab/Pikan
STATS = HERE.parent / 'stats' / 'final_stats.py'
if len(sys.argv) > 1:
    STATS = Path(sys.argv[1])
spec = importlib.util.spec_from_file_location('fs', STATS)
fs = importlib.util.module_from_spec(spec); spec.loader.exec_module(fs)

# companion-study baselines in one folder: KAN from v10, H1 from v9 (seeds 0-2) and v10 (seeds 3-6)
comp = Path(tempfile.mkdtemp()) / 'companion'; comp.mkdir()
for f in list((PIKAN / 'v10/results').glob('*.json')) + list((PIKAN / 'v9/results').glob('H1_*.json')):
    shutil.copy(f, comp / f.name)

M, NZ = ['L', 'U', '2S'], 0.01
E = fs.load_errors(PIKAN / 'v19/results', comp, M)   # also checks that every run finished its planned steps

rows = []
for m in M:
    for f in fs.FIELDS:
        for s in sorted(E[(m, f, NZ)]):
            r = json.loads((PIKAN / 'v19/results' / f'{fs.BASE}+{m}_{fs.key(f, NZ, s)}.json').read_text())
            rows.append(dict(method=m, field=f, seed=s, D_err=r['D_err'], base=E[('base', f, NZ)][s], H1=E[('H1', f, NZ)][s],
                             rho_net=r['rho_net_final'], rho_fwd=r['rho_fwd_final'], lam=r['lam_final'],
                             alpha_u=r['alpha_u_final'], steps=r.get('steps'), planned=r.get('steps_planned')))
per = pd.DataFrame(rows)

# paired contrasts on seeds 0-2: exploratory (n = 3, smallest two-sided sign-flip p = 0.25)
con = pd.DataFrame([dict(method=m, field=f, vs=ref, **fs.paired(E[(m, f, NZ)], E[(ref, f, NZ)]))
                    for m in M for f in fs.FIELDS for ref in ('base', 'H1')])

# pass rule (b): mean D error <= 1.2 x mean of the unregularised KAN on the same seeds
rule = per.groupby(['method', 'field']).agg(D_err=('D_err', 'mean'), base=('base', 'mean'), H1=('H1', 'mean'),
                                            rho_fwd=('rho_fwd', 'mean'))
rule['ratio_mean'] = rule.D_err / rule.base
rule['within_20pct'] = rule.ratio_mean <= 1.2

per.to_csv(HERE / 'per_seed_1pct.csv', index=False)
con.to_csv(HERE / 'contrasts_1pct.csv', index=False)
rule.to_csv(HERE / 'pass_rule_1pct.csv')
print(rule.round(3).to_string())
