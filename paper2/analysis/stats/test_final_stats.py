"""Checks of final_stats.py: building blocks, the companion study's KAN/H1 ratios, and a full run on synthetic v19 files.
Run: python test_final_stats.py <v10/results>"""
import sys, os, json, tempfile, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import final_stats as S
V10 = sys.argv[1]
assert S.sign_flip_p([.1, .2, .3, .1, .5, .2, .4]) == 2 / 128
assert np.allclose(S.holm([.01, .04, .03, np.nan])[:3], [.03, .06, .06])
E = S.load_errors('/nonexistent', V10, [])
for (f, nz), want in {('F3', .05): .437, ('F3', .1): 1.688, ('F4', .1): 2.464}.items():   # paper 2, Introduction
    got = S.paired(E[('base', f, nz)], E[('H1', f, nz)])['ratio']; assert abs(got - want) < 5e-4, (f, nz, got)
tmp = tempfile.mkdtemp()
for m, k in {'L': .6, 'U': 1.1, '2S': .95}.items():
    for (mm, f, nz), d in E.items():
        if mm == 'base':
            for s, e in d.items():
                json.dump(dict(D_err=e * k, steps=1, steps_planned=1), open(os.path.join(tmp, f'{S.BASE}+{m}_{S.key(f, nz, s)}.json'), 'w'))
sys.argv = ['x', '--v19', tmp, '--v10', V10, '--out', os.path.join(tmp, 'out')]; S.main()
print('ALL CHECKS PASSED')
