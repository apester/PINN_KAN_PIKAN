import json, hashlib
V19_HASH = hashlib.sha256(open('code/pikan_v19_lib.py','rb').read()).hexdigest()
md0 = """# PIKAN v19 — regularising the u-fit (paper 2, Section 5)

Pilot of the three methods of paper 2, Section 5, on the advection–diffusion problem:

| Method | What the discrepancy controller steers |
|---|---|
| `KANu16-MLPD+L` | the data weight λ_d (replaces gradient-norm balancing) |
| `KANu16-MLPD+U` | an H¹ penalty on the state network u |
| `KANu16-MLPD+2S` | stage 1 as +U; stage 2: u frozen, log D refitted from the PDE residual, penalty weight chosen by the discrepancy principle on forward solves |
| `KANu16-MLPD+LD` | optional: +L plus a fixed penalty on log D (only if +L leaves rough coefficients) |

**Pilot (this run):** fields F3 and F4, noise 1/5/10 %, seeds 0–2, methods +L, +U, +2S → **54 runs**, 10 % noise first.
The unregularised KAN (`KANu16-MLPD`) and H¹ are **not rerun**: their seed 0–6 results are read from `Colab/Pikan/v10/results`.

**Budget:** every method gets the isolated GPU time of the baseline's 13,960 steps. The step counts of +U and +2S are set from per-step times measured once at the start of the first session (saved in `v19/code/timing.json` and kept fixed after a restart).

**Pass rule (fixed in advance, paper Section 5.7):** a method is extended to seeds 3–6 only if
(a) at 10 % noise its mean D error over seeds 0–2 is below that of the unregularised KAN on **both** F3 and F4, and
(b) at 1 % noise it exceeds that of the unregularised KAN by at most 20 % on both fields.
The last cell applies the rule. For the extension set `SEEDS = [3, 4, 5, 6]` and `METHODS` to the methods that passed, then Run all again.

**How to run:** Runtime → Change runtime type → GPU (A100 or better), then Run all. After a disconnect, reconnect a GPU and Run all again: finished runs are kept, interrupted runs resume from their last checkpoint (every 2,500 steps). The checkpoints do not store the random-number state, so a resumed run can differ slightly from an uninterrupted one.
"""
c1 = f'''import os, sys, json, time, shutil, subprocess, hashlib
from pathlib import Path
import numpy as np
import torch

QUICK_TEST = False           # True: tiny end-to-end check (CPU is fine), results in Colab/Pikan/v19_quicktest
METHODS    = ['L', 'U', '2S'] # pilot; 'LD' is the optional method of Section 5.5
SEEDS      = [0, 1, 2]        # pilot; afterwards [3, 4, 5, 6] for the methods that passed
NOISES     = [0.10, 0.01, 0.05] # noise levels this session runs (to split jobs between platforms)
K_WORKERS  = None             # None: from GPU memory (max 3)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
if device.type == 'cuda':
    GPU_NAME = torch.cuda.get_device_name(0); GPU_MEM_GB = torch.cuda.get_device_properties(0).total_memory / 1e9
elif QUICK_TEST:
    GPU_NAME, GPU_MEM_GB = 'cpu', 0.0
else:
    raise RuntimeError('No GPU. Colab: Runtime > Change runtime type > GPU, then Run all.')
print(f'Device: {{GPU_NAME}} ({{GPU_MEM_GB:.0f}} GB) | PyTorch {{torch.__version__}}')
try:
    IN_COLAB = 'google.colab' in str(get_ipython())
except NameError:
    IN_COLAB = False
if IN_COLAB:
    from google.colab import drive
    drive.mount('/content/drive')
    root = Path('/content/drive/MyDrive/Colab/Pikan')
else:
    root = Path('./Colab/Pikan').resolve()
src = root / 'v17a'
run = root / ('v19_quicktest' if QUICK_TEST else 'v19')
for d in ('code', 'checkpoints', 'results', 'logs', 'outputs'):
    (run / d).mkdir(parents=True, exist_ok=True)

def digest(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
SOURCE_HASHES = {{'setup.npz': 'f27daf38cc3c51f7650a0e00ca93bd8be9cdac2645a78a7d66ed69f4cdd36b5d',
                 'code/pikan_v10_lib.py': 'a80c5efb09ebfc2e1aed75814b9bb656544598cba7c4388a2f3cdbe7894cdb32'}}
for name, h in SOURCE_HASHES.items():          # validated v17 inputs, copied unchanged
    if digest(src / name) != h:
        raise ValueError(f'v17a source differs from the validated copy: {{src / name}}')
    if not (run / name).exists():
        shutil.copyfile(src / name, run / name)
    if digest(run / name) != h:
        raise ValueError(f'v19 copy differs from the validated v17a file: {{run / name}}')
V19_HASH = '{V19_HASH}'
lib19 = run / 'code' / 'pikan_v19_lib.py'
if QUICK_TEST and not lib19.exists():
    shutil.copyfile(root / 'v19' / 'code' / 'pikan_v19_lib.py', lib19)
if digest(lib19) != V19_HASH:
    raise ValueError(f'{{lib19}} differs from the tested v19 library (expected sha256 {{V19_HASH[:12]}}...)')
sys.path.insert(0, str(run / 'code'))
import pikan_v10_lib as V
import pikan_v19_lib as W
V.load_setup(str(run / 'setup.npz'))
print('Run folder:', run)
'''
c2 = '''# Configuration and equal-time step counts
cfg = json.loads((src / 'code' / 'config.json').read_text())
for k in ('steps', 'jobs', 'claim_dir'): cfg.pop(k, None)
BASE_STEPS = 13960                 # KANu16-MLPD in the companion study (= PIKAN's 20,000 steps in isolated GPU time)
if QUICK_TEST:
    cfg.update(coll_bs=256, warmup=10, ctrl_every=5, eval_every=10, print_every=20, ckpt_every=20, reg_bs=256)
    BASE_STEPS = 40
cfg['claim_dir'] = '/tmp/v19_quicktest_claims' if QUICK_TEST else '/tmp/v19_claims'

timing_path = run / 'code' / 'timing.json'
if timing_path.exists():
    T = json.loads(timing_path.read_text()); print('Step times loaded (fixed after the first session).')
else:
    kw = dict(warm=3, timed=6) if QUICK_TEST else dict(warm=30, timed=150)
    T = dict(base=V.measure_step_time(W.BASE, cfg, device, **kw)[0],
             L=W.measure_step_time(f'{W.BASE}+L', cfg, device, **kw),
             U=W.measure_step_time(f'{W.BASE}+U', cfg, device, **kw),
             S2=W.measure_step_time(f'{W.BASE}+2S', cfg, device, stage=2, **kw),
             gpu=GPU_NAME)
    timing_path.write_text(json.dumps(T, indent=1))
budget = BASE_STEPS * T['base']                        # seconds of isolated GPU time per run
s1 = round(0.5 * budget / T['U']); s2 = round(0.5 * budget / T['S2'])
steps = {f'{W.BASE}+L': BASE_STEPS, f'{W.BASE}+LD': BASE_STEPS,  # same cost per step as the baseline
         f'{W.BASE}+U': round(budget / T['U']), f'{W.BASE}+2S': s1 + s2}
for k in ('L', 'U', 'S2'):
    print(f'  {k:3s}: {T[k]*1e3:7.1f} ms/step = {T[k]/T["base"]:.2f} x baseline ({T["base"]*1e3:.1f} ms)')
for k, v in steps.items(): print(f'  {k:16s}: {v:6d} steps' + (f' (stage 1: {s1}, stage 2: {s2})' if k.endswith('2S') else ''))

jobs = W.make_jobs(modes=METHODS, seeds=SEEDS) if not QUICK_TEST else \\
       W.make_jobs(modes=METHODS + ['LD'], fields=('F3',), seeds=(0,), noises=(0.10, 0.01))
manifest = run / 'code' / 'config.json'
cfg.update(steps=steps, steps1={f'{W.BASE}+2S': s1})
if manifest.exists():                           # the settings may not change; new jobs may only be added
    old = json.loads(manifest.read_text())
    if {k: v for k, v in old.items() if k not in ('jobs', 'jobs_all')} != {k: v for k, v in json.loads(json.dumps(cfg)).items() if k not in ('jobs', 'jobs_all')}:
        raise ValueError(f'Existing v19 configuration differs: {manifest}')
    jobs = old.get('jobs_all', old['jobs']) + [j for j in jobs if j not in old.get('jobs_all', old['jobs'])]
all_jobs = jobs                                  # every job of this run folder (kept for the analysis)
jobs = [j for j in all_jobs if any(abs(j['noise'] - nz) < 1e-12 for nz in NOISES)]   # this session's jobs
cfg['jobs'] = jobs; cfg['jobs_all'] = all_jobs
manifest.write_text(json.dumps(cfg, indent=2) + '\\n')
(run / 'code' / 'worker19.py').write_text(W.WORKER_SRC)
todo = [j for j in jobs if not (run / 'results' / (W.job_key(j) + '.json')).exists()]
if K_WORKERS is None:
    K_WORKERS = 1 if device.type != 'cuda' else (3 if GPU_MEM_GB >= 40 else 2 if GPU_MEM_GB >= 20 else 1)
print(f'{len(jobs)} jobs in the manifest, {len(todo)} to run, {K_WORKERS} parallel workers; '
      f'{len(todo) * budget / 3600:.0f} GPU hours of isolated time in total')
'''
c3 = '''# Run (resumable: finished runs are kept, interrupted runs continue from their checkpoint)
shutil.rmtree(cfg['claim_dir'], ignore_errors=True); os.makedirs(cfg['claim_dir'])
for fn in os.listdir(run / 'results'):
    if fn.endswith('.err'): os.remove(run / 'results' / fn)
LOGS = [run / 'logs' / f'worker{w}_{time.strftime("%m%d_%H%M")}.log' for w in range(K_WORKERS)]
procs = []
for w in range(min(K_WORKERS, len(todo))):
    lf = open(LOGS[w], 'w')
    procs.append(subprocess.Popen([sys.executable, '-u', str(run / 'code' / 'worker19.py'), str(run), str(w)],
                                  stdout=lf, stderr=subprocess.STDOUT))
    time.sleep(2 if QUICK_TEST else 20)          # stagger the start-up
def tail(p, n=4):
    try: return ''.join(open(p).readlines()[-n:])
    except OSError: return ''
def n_done(): return sum((run / 'results' / (W.job_key(j) + '.json')).exists() for j in jobs)
t0, last, last_n = time.time(), 0, -1
while procs and any(p.poll() is None for p in procs):
    time.sleep(5 if QUICK_TEST else 30)
    n = n_done()
    if n != last_n or time.time() - last > 600:
        print(f'[{time.strftime("%H:%M")}] {n}/{len(jobs)} runs done | {(time.time()-t0)/60:.0f} min', flush=True)
        for lp in LOGS[:len(procs)]: print('   ' + tail(lp, 2).replace('\\n', '\\n   ').rstrip())
        last, last_n = time.time(), n
errs = [fn for fn in os.listdir(run / 'results') if fn.endswith('.err')]
missing = [W.job_key(j) for j in jobs if not (run / 'results' / (W.job_key(j) + '.json')).exists()]
if errs or missing:
    for lp in LOGS[:len(procs)]: print(f'--- {lp.name} (tail) ---\\n' + tail(lp, 30))
    raise RuntimeError(f'{len(missing)} runs missing, {len(errs)} failed: {errs[:5]}. Fix, then Run all again.')
print(f'All {len(jobs)} runs done.')
'''
c4 = '''# Pilot analysis and the pass rule of Section 5.7 (baseline and H1 read from the companion-study results)
base_dir = root / 'v10' / 'results'
def load(p):
    p = Path(p); return json.loads(p.read_text()) if p.exists() else None
def h1_dp(r, tau=1.0):
    p = r['path']; ok = [i for i, x in enumerate(p) if x['chi2'] <= tau]
    return p[ok[0] if ok else int(np.argmin([x['chi2'] for x in p]))]['D_err']
rows = []
for j in all_jobs:
    r = load(run / 'results' / (W.job_key(j) + '.json'))
    if r is None: continue
    key = f"{j['field']}_n{j['noise']}_s{j['nsens']}_seed{j['seed']}"
    b, h = load(base_dir / f'{W.BASE}_{key}.json'), load(base_dir / f'H1_{key}.json')
    rows.append(dict(method=j['method'].split('+')[1], field=j['field'], noise=j['noise'], seed=j['seed'],
                     D_err=r['D_err'], base=b['D_err'] if b else np.nan, h1=h1_dp(h) if h else np.nan,
                     rho_net=r['rho_net_final'], rho_fwd=r['rho_fwd_final'], lam=r['lam_final'], alpha_u=r['alpha_u_final']))
import pandas as pd
df = pd.DataFrame(rows)
ANALYSE = not df.empty
if not ANALYSE: print('No finished v19 runs yet: the analysis runs once results exist.')
if ANALYSE:
    df.to_csv(run / 'outputs' / 'results_v19.csv', index=False)
    g = df.groupby(['method', 'field', 'noise'])
    tab = g.agg(n=('D_err', 'size'), D_err=('D_err', 'mean'), baseline=('base', 'mean'), H1=('h1', 'mean'),
                rho_net=('rho_net', 'mean'), rho_fwd=('rho_fwd', 'mean'))
    tab['ratio_to_base'] = g.apply(lambda x: float(np.exp(np.mean(np.log(x['D_err'] / x['base'])))))
    tab['better_than_base'] = g.apply(lambda x: int((x['D_err'] < x['base']).sum()))
    pd.set_option('display.width', 200); pd.set_option('display.max_columns', None); print(tab.round(3))
    decision = {}
    for m in sorted(df['method'].unique()):
        t = tab.loc[m]
        try:
            hi = all(t.loc[(f, 0.1), 'D_err'] < t.loc[(f, 0.1), 'baseline'] for f in ('F3', 'F4'))
            lo = all(t.loc[(f, 0.01), 'D_err'] <= 1.2 * t.loc[(f, 0.01), 'baseline'] for f in ('F3', 'F4'))
            decision[m] = dict(high_noise_better=bool(hi), low_noise_within_20pct=bool(lo), passes=bool(hi and lo))
        except KeyError:
            decision[m] = dict(passes=None, note='incomplete: needs F3 and F4 at 1 % and 10 % noise')
    (run / 'outputs' / 'pilot_decision.json').write_text(json.dumps(decision, indent=1))
    print(json.dumps(decision, indent=1))
'''
def cell(src, kind='code'):
    lines = src.splitlines(keepends=True)
    d = dict(cell_type=kind, metadata={}, source=lines)
    if kind == 'code': d.update(execution_count=None, outputs=[])
    return d
nb = dict(nbformat=4, nbformat_minor=5, metadata=dict(accelerator='GPU', colab=dict(provenance=[], gpuType='A100'),
          kernelspec=dict(display_name='Python 3', name='python3'), language_info=dict(name='python')),
          cells=[cell(md0, 'markdown'), cell(c1), cell(c2), cell(c3), cell(c4)])
json.dump(nb, open('PINN_KAN_PIKAN_v19.ipynb', 'w'), indent=1)
print('notebook written, lib hash', V19_HASH[:12])
