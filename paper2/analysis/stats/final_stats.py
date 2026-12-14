"""Paper 2 -- final statistics (Section 3.3 'Statistical design', Section 5.7 'Experimental design').

For two methods A and B on the same configuration (field, noise; seeds paired):
  * geometric mean of the per-seed error ratios e_A / e_B, with a 95 % t-interval on the log scale,
  * the number of seeds on which A is better,
  * a two-sided exact sign-flip test on the log ratios (all 2^n sign patterns; statistic |mean log ratio|).
Confirmatory families, Holm-adjusted within each family (Section 5.7):
  A  each method vs the unregularised KAN at 10 % noise, F3 and F4
  B  each method vs H1 inversion           at 10 % noise, F3 and F4
  C  each method vs the unregularised KAN at  1 % noise, F3 and F4
Only methods that pass the pilot rule (Section 5.7, decided on seeds 0-2) enter A-C: pass them with --methods.
With 7 seeds the smallest two-sided p is 2/128, so a family of m contrasts can reach 5 % after Holm only if m <= 3.
Failing methods and everything else (5 % noise, Darcy) are reported as exploratory, unadjusted.

Usage:
  python final_stats.py --v19 <v19/results> --v10 <v10/results> --out <folder> [--methods L U 2S LD]
Writes contrasts.csv (all contrasts), confirmatory.csv (families A-C with Holm p), errors.csv (per run) and
tab_confirmatory.tex (a LaTeX table body for the paper).
"""
import argparse, json, math, itertools
from pathlib import Path
import numpy as np
from scipy import stats

BASE = 'KANu16-MLPD'
FIELDS = ('F3', 'F4')
NOISES = (0.01, 0.05, 0.1)
SEEDS = tuple(range(7))
NSENS = 100

# ── loading ────────────────────────────────────────────────────────────────────────────────
def _load(p):
    p = Path(p)
    return json.loads(p.read_text()) if p.exists() else None

def h1_dp(r, tau=1.0):
    """H1 error at the weight chosen by the discrepancy principle (largest weight with chi2 <= tau), as in v14-v19."""
    p = r['path']; ok = [i for i, x in enumerate(p) if x['chi2'] <= tau]
    return p[ok[0] if ok else int(np.argmin([x['chi2'] for x in p]))]['D_err']

def key(field, noise, seed): return f'{field}_n{noise}_s{NSENS}_seed{seed}'

def load_errors(v19_dir, v10_dir, methods):
    """errors[(method, field, noise)] = {seed: D_err}; methods include 'base' and 'H1' from the companion study."""
    E = {}
    for f, nz, s in itertools.product(FIELDS, NOISES, SEEDS):
        b = _load(Path(v10_dir) / f'{BASE}_{key(f, nz, s)}.json')
        if b: E.setdefault(('base', f, nz), {})[s] = b['D_err']
        h = _load(Path(v10_dir) / f'H1_{key(f, nz, s)}.json')
        if h: E.setdefault(('H1', f, nz), {})[s] = h1_dp(h)
        for m in methods:
            r = _load(Path(v19_dir) / f'{BASE}+{m}_{key(f, nz, s)}.json')
            if r:
                if r.get('steps') is not None and r.get('steps_planned') is not None and r['steps'] != r['steps_planned']:
                    raise ValueError(f'{m} {key(f, nz, s)}: run stopped early ({r["steps"]}/{r["steps_planned"]})')
                E.setdefault((m, f, nz), {})[s] = r['D_err']
    return E

# ── statistics ─────────────────────────────────────────────────────────────────────────────
def sign_flip_p(d):
    """two-sided exact sign-flip test of mean(d) = 0 over all 2^n sign patterns."""
    d = np.asarray(d, float); n = d.size
    obs = abs(d.mean())
    signs = np.array(list(itertools.product((1, -1), repeat=n)))
    null = np.abs((signs * d).mean(1))
    return float(np.mean(null >= obs - 1e-12))

def paired(a, b):
    """a, b: {seed: error}. Uses the seeds present in both."""
    s = sorted(set(a) & set(b))
    if not s: return None
    d = np.log(np.array([a[i] for i in s]) / np.array([b[i] for i in s])); n = d.size
    gm = math.exp(d.mean())
    if n > 1:
        half = stats.t.ppf(0.975, n - 1) * d.std(ddof=1) / math.sqrt(n)
        lo, hi = math.exp(d.mean() - half), math.exp(d.mean() + half)
    else:
        lo = hi = float('nan')
    return dict(n=n, ratio=gm, ci_lo=lo, ci_hi=hi, a_better=int((d < 0).sum()), p=sign_flip_p(d) if n > 1 else float('nan'),
                a_mean=float(np.mean([a[i] for i in s])), b_mean=float(np.mean([b[i] for i in s])))

def holm(ps):
    """Holm-adjusted p-values, in the input order (NaN stays NaN)."""
    ps = np.asarray(ps, float); idx = [i for i in np.argsort(ps) if not math.isnan(ps[i])]
    m = len(idx); adj = np.full(ps.size, np.nan); run = 0.0
    for k, i in enumerate(idx):
        run = max(run, min(1.0, (m - k) * ps[i])); adj[i] = run
    return adj

FAMILIES = {'A': ('base', 0.1), 'B': ('H1', 0.1), 'C': ('base', 0.01)}

def contrasts(E, methods):
    rows = []
    for m, f, nz in itertools.product(methods, FIELDS, NOISES):
        for ref in ('base', 'H1'):
            if (m, f, nz) in E and (ref, f, nz) in E:
                r = paired(E[(m, f, nz)], E[(ref, f, nz)])
                if r:
                    fam = next((k for k, (rr, nn) in FAMILIES.items() if rr == ref and nn == nz), None)
                    rows.append(dict(method=m, vs=ref, field=f, noise=nz, family=fam or 'exploratory', **r))
    for fam in FAMILIES:
        sel = [r for r in rows if r['family'] == fam]
        for r, a in zip(sel, holm([r['p'] for r in sel])): r['p_holm'] = a
    return rows

def latex_table(rows):
    """Body of the confirmatory table: one line per contrast."""
    lines = []
    for fam in FAMILIES:
        for r in [x for x in rows if x['family'] == fam]:
            vs = 'KAN' if r['vs'] == 'base' else '$H^1$'
            lines.append(f"{fam} & +{r['method']} vs {vs} & {r['field']} & {int(round(100 * r['noise']))}\\,\\% & "
                         f"{r['ratio']:.3f} ({r['ci_lo']:.2f}--{r['ci_hi']:.2f}) & {r['a_better']}/{r['n']} & "
                         f"{r['p']:.3f} & {r['p_holm']:.3f} \\\\")
        lines.append('\\midrule')
    return '\n'.join(lines[:-1]) + '\n'

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--v19', required=True); ap.add_argument('--v10', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--methods', nargs='+', default=['L', 'U', '2S'])
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    E = load_errors(a.v19, a.v10, a.methods)
    import pandas as pd
    pd.DataFrame([dict(method=m, field=f, noise=nz, seed=s, D_err=e) for (m, f, nz), d in E.items() for s, e in d.items()]
                 ).to_csv(out / 'errors.csv', index=False)
    rows = contrasts(E, a.methods)
    df = pd.DataFrame(rows); df.to_csv(out / 'contrasts.csv', index=False)
    conf = df[df.family != 'exploratory']; conf.to_csv(out / 'confirmatory.csv', index=False)
    (out / 'tab_confirmatory.tex').write_text(latex_table(rows))
    pd.set_option('display.width', 200)
    print(conf[['family', 'method', 'vs', 'field', 'noise', 'n', 'ratio', 'ci_lo', 'ci_hi', 'a_better', 'p', 'p_holm']].round(3).to_string(index=False))

if __name__ == '__main__':
    main()
