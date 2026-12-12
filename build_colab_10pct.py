"""Colab notebook for the four 10 % pilot runs that Kaggle version 6 was queued for (paper 2, Section 6.1)."""
import json, copy
src = json.load(open('/mnt/user-data/outputs/PINN_KAN_PIKAN_v19.ipynb'))
nb = copy.deepcopy(src)
S = lambda c: ''.join(c['source'])
def put(c, s): c['source'] = s.splitlines(True)

md = S(nb['cells'][0])
md = md.replace('# PIKAN v19 — regularising the u-fit (paper 2, Section 5)',
 '# PIKAN v19 — the four remaining 10 % pilot runs, on Colab (paper 2, Section 6.1)\n\n'
 '**This copy runs only the four 10 % pilot runs that were missing after Kaggle session 2** (the job of Kaggle version 6):\n'
 '`+2S` F3 seed 2, `+L` F4 seed 2, `+U` F4 seed 2, `+2S` F4 seed 2. They run from the start (the Kaggle checkpoints at\n'
 'step 5000 are not on Drive), with the same step counts as all other pilot runs (`v19/code/config.json`).\n'
 'Results go to `Colab/Pikan/v19/results` beside the 1 % runs. Runtime: A100, 3 workers, about 3.5–4 h (about 35–40 units).\n'
 '**Cancel Kaggle version 6 before you start**, or the same four runs are made twice.\n\n'
 '---\n\n(Original description of the v19 notebook:)')
put(nb['cells'][0], md)

c1 = S(nb['cells'][1])
o = "NOISES     = [0.01]             # noise levels this session runs (to split jobs between platforms)"
assert c1.count(o) == 1
c1 = c1.replace(o, "NOISES     = [0.10]           # noise levels this session runs (to split jobs between platforms)\n"
 "ONLY_JOBS  = ['KANu16-MLPD+2S_F3_n0.1_s100_seed2', 'KANu16-MLPD+L_F4_n0.1_s100_seed2',\n"
 "              'KANu16-MLPD+U_F4_n0.1_s100_seed2', 'KANu16-MLPD+2S_F4_n0.1_s100_seed2']\n"
 "                              # the 10 % runs missing after Kaggle session 2; None: all jobs of NOISES")
put(nb['cells'][1], c1)

c2 = S(nb['cells'][2])
o = "jobs = [j for j in all_jobs if any(abs(j['noise'] - nz) < 1e-12 for nz in NOISES)]   # this session's jobs\n"
assert c2.count(o) == 1
c2 = c2.replace(o, o +
 "if ONLY_JOBS is not None and not QUICK_TEST:\n"
 "    unknown = set(ONLY_JOBS) - {W.job_key(j) for j in jobs}\n"
 "    if unknown: raise ValueError(f'ONLY_JOBS not in the manifest: {sorted(unknown)}')\n"
 "    jobs = [j for j in jobs if W.job_key(j) in ONLY_JOBS]\n")
put(nb['cells'][2], c2)

c4 = S(nb['cells'][4])
o = "for j in all_jobs:\n"
assert c4.count(o) == 1
c4 = c4.replace(o, "for j in jobs:                                  # this session's runs only (Kaggle's 10 % runs are not on Drive)\n")
c4 = c4.replace("    (run / 'outputs' / 'pilot_decision.json').write_text(json.dumps(decision, indent=1))\n",
                "    # pilot_decision.json is not overwritten: this session holds only four runs\n")
c4 = c4.replace("    df.to_csv(run / 'outputs' / 'results_v19.csv', index=False)\n",
                "    df.to_csv(run / 'outputs' / 'results_v19_10pct_colab.csv', index=False)\n")
put(nb['cells'][4], c4)
for c in nb['cells']:
    if c['cell_type'] == 'code': c['outputs'] = []; c['execution_count'] = None
json.dump(nb, open('/home/claude/v19/PINN_KAN_PIKAN_v19_colab_10pct.ipynb', 'w'), indent=1)
print('written')
