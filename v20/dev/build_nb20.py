"""Builds PINN_KAN_PIKAN_v20_darcy_kaggle.ipynb: physics-informed networks on the Darcy problem (paper 2, Sections 3.2, 5.6).
The tested v20 library and the Darcy solver are embedded in the notebook (written to the run folder and checked by
SHA-256), so the notebook needs only the existing Kaggle dataset for pikan_v10_lib.py (KAN and MLP classes).
Run from the folder that holds code/."""
import json, hashlib
from pathlib import Path
LIB = Path('code/pikan_v20_darcy_lib.py').read_text(); DAR = Path('code/darcy.py').read_text()
H_LIB = hashlib.sha256(LIB.encode()).hexdigest(); H_DAR = hashlib.sha256(DAR.encode()).hexdigest()
H_V10 = 'a80c5efb09ebfc2e1aed75814b9bb656544598cba7c4388a2f3cdbe7894cdb32'

md0 = """# PIKAN v20 — physics-informed networks on the Darcy problem (paper 2, Sections 3.2 and 5.6)

Steady Darcy flow, −∇·(k∇p_j) = 0 on (0,2)², two experiments with pressure drops in x and in y; data are 100 noisy
pressures per experiment and the two outflow rates (1 % noise); misfit Φ weighted by the noise, target Φ ≈ N_d = 202.

| Method | What the discrepancy controller steers |
|---|---|
| `KANu16-MLPk` | unregularised baseline (gradient-norm balancing, as in the advection–diffusion problem) |
| `KANu16-MLPk+L` | the data weight |
| `KANu16-MLPk+U` | an H¹ penalty on both pressures |
| `KANu16-MLPk+2S` | stage 1 as +U; stage 2: pressures frozen, log k refitted from the equation error, weight by the discrepancy principle on forward solves |
| `KANu16-MLPk+LD` | optional: +L plus a fixed H¹ penalty on log k |

**Set `METHODS` to the methods that passed the advection–diffusion pilot** (paper Section 5.7); the baseline always runs.
Fields F3 and F4, noise 1/5/10 %, seeds 0–6; 10 % noise first, then 1 %, then 5 %.

**Budget:** the baseline gets `BASE_STEPS` steps; every other method gets the same isolated GPU time. Step times are
measured once at the start of the first session (`v20/code/timing.json`) and kept fixed afterwards.

**How to run on Kaggle:** Add input → the dataset `pika_v19_kaggle_inputs` (for `pikan_v10_lib.py`); Settings →
Accelerator → GPU T4 x2; Save Version → Save & Run All. The notebook stops its workers at 11.5 h. To continue, Add input →
Notebook output of the previous version and commit again: finished runs are kept, interrupted runs resume from their last
checkpoint (every 2,500 steps; the random-number state is not restored, so a resumed run can differ slightly).
"""

c1 = f'''import os, sys, json, time, shutil, subprocess, hashlib
from pathlib import Path
import numpy as np
import torch

QUICK_TEST = False                 # True: tiny end-to-end check (CPU is fine), results in Pikan/v20_quicktest
METHODS    = ['L', 'U', '2S']      # set to the methods that passed the pilot; the baseline always runs
SEEDS      = [0, 1, 2, 3, 4, 5, 6]
NOISES     = [0.10, 0.01, 0.05]    # run order
BASE_STEPS = 13960                 # baseline steps, as for KANu16-MLPD on the advection-diffusion problem
K_WORKERS  = None                  # None: one worker per GPU (Kaggle T4 x2: 2)
DEADLINE_H = 11.5                  # stop workers before Kaggle's 12-hour limit
T_START = time.time()

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
if device.type == 'cuda':
    GPU_NAME = torch.cuda.get_device_name(0); GPU_MEM_GB = torch.cuda.get_device_properties(0).total_memory / 1e9
elif QUICK_TEST:
    GPU_NAME, GPU_MEM_GB = 'cpu', 0.0
else:
    raise RuntimeError('No GPU. Kaggle: Settings > Accelerator > GPU T4 x2 (or P100), then commit again.')
print(f'Device: {{GPU_NAME}} ({{GPU_MEM_GB:.0f}} GB) | PyTorch {{torch.__version__}}')

KROOT = Path(os.environ.get('KAGGLE_ROOT', '/kaggle'))   # KAGGLE_ROOT only for local tests
hits = sorted((KROOT / 'input').glob('**/v17a/code/pikan_v10_lib.py'))
if not hits:
    raise FileNotFoundError('pikan_v10_lib.py not found: add the dataset pika_v19_kaggle_inputs (Add input).')
root = KROOT / 'working' / 'Pikan'
RUN_NAME = 'v20_quicktest' if QUICK_TEST else 'v20'
prev = [p for p in (KROOT / 'input').glob(f'**/Pikan/{{RUN_NAME}}') if (p / 'code' / 'config.json').exists()]
for p in prev:                     # resume: copy an earlier version's output (Add input > Notebook output)
    for f in sorted(p.rglob('*')):
        t = root / RUN_NAME / f.relative_to(p)
        if f.is_file() and not t.exists():
            t.parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(f, t)
    print('Resumed from earlier output:', p)
run = root / RUN_NAME
for d in ('code', 'checkpoints', 'results', 'logs', 'outputs'):
    (run / d).mkdir(parents=True, exist_ok=True)

def digest(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
if digest(hits[0]) != '{H_V10}':
    raise ValueError(f'{{hits[0]}} differs from the validated pikan_v10_lib.py')
shutil.copyfile(hits[0], run / 'code' / 'pikan_v10_lib.py')
(run / 'code' / 'darcy.py').write_text(DARCY_SRC)
(run / 'code' / 'pikan_v20_darcy_lib.py').write_text(LIB20_SRC)
for name, h in (('darcy.py', '{H_DAR}'), ('pikan_v20_darcy_lib.py', '{H_LIB}')):
    if digest(run / 'code' / name) != h:
        raise ValueError(f'{{name}} differs from the tested version')
sys.path.insert(0, str(run / 'code'))
import pikan_v20_darcy_lib as W
print('Run folder:', run)
'''

c2 = '''# Configuration and equal-time step counts
cfg = {}
if QUICK_TEST:
    cfg.update(coll_bs=128, bc_bs=32, reg_bs=128, warmup=5, ctrl_every=5, eval_every=10, print_every=20, ckpt_every=20)
    BASE_STEPS = 40
cfg['claim_dir'] = f'/tmp/{RUN_NAME}_claims'
timing_path = run / 'code' / 'timing.json'
if timing_path.exists():
    T = json.loads(timing_path.read_text()); print('Step times loaded (fixed after the first session).')
    if T.get('gpu') != GPU_NAME:
        print(f"Note: step times were measured on {T.get('gpu')}; this session has {GPU_NAME}. Step counts stay as measured.")
else:
    kw = dict(warm=3, timed=6) if QUICK_TEST else dict(warm=30, timed=150)
    c = {**cfg}
    T = dict(base=W.measure_step_time(W.BASE, c, device, **kw),
             L=W.measure_step_time(f'{W.BASE}+L', c, device, **kw),
             U=W.measure_step_time(f'{W.BASE}+U', c, device, **kw),
             LD=W.measure_step_time(f'{W.BASE}+LD', c, device, **kw),
             S2=W.measure_step_time(f'{W.BASE}+2S', c, device, stage=2, **kw),
             gpu=GPU_NAME)
    timing_path.write_text(json.dumps(T, indent=1))
budget = BASE_STEPS * T['base']                       # seconds of isolated GPU time per run
s1 = round(0.5 * budget / T['U']); s2 = round(0.5 * budget / T['S2'])
steps = {W.BASE: BASE_STEPS, f'{W.BASE}+L': round(budget / T['L']), f'{W.BASE}+LD': round(budget / T['LD']),
         f'{W.BASE}+U': round(budget / T['U']), f'{W.BASE}+2S': s1 + s2}
for k in ('L', 'U', 'LD', 'S2'):
    print(f'  {k:3s}: {T[k]*1e3:7.1f} ms/step = {T[k]/T["base"]:.2f} x baseline ({T["base"]*1e3:.1f} ms)')
for k, v in steps.items(): print(f'  {k:16s}: {v:6d} steps' + (f' (stage 1: {s1}, stage 2: {s2})' if k.endswith('2S') else ''))
if QUICK_TEST:
    jobs = W.make_jobs(modes=[''] + METHODS + ['LD'], fields=('F4',), seeds=(0,), noises=(0.10,))
else:
    jobs = W.make_jobs(modes=[''] + METHODS, seeds=tuple(SEEDS), noises=tuple(NOISES))
manifest = run / 'code' / 'config.json'
cfg.update(steps=steps, steps1={f'{W.BASE}+2S': s1})
if manifest.exists():                           # the settings may not change; new jobs may only be added
    old = json.loads(manifest.read_text())
    if {k: v for k, v in old.items() if k != 'jobs'} != {k: v for k, v in json.loads(json.dumps(cfg)).items() if k != 'jobs'}:
        raise ValueError(f'Existing v20 configuration differs: {manifest}')
    jobs = old['jobs'] + [j for j in jobs if j not in old['jobs']]
cfg['jobs'] = jobs
manifest.write_text(json.dumps(cfg, indent=2) + '\\n')
(run / 'code' / 'worker20.py').write_text(WORKER20_SRC)
todo = [j for j in jobs if not (run / 'results' / (W.job_key(j) + '.json')).exists()]
if K_WORKERS is None:
    K_WORKERS = 1 if device.type != 'cuda' else max(1, torch.cuda.device_count())
print(f'{len(jobs)} jobs in the manifest, {len(todo)} to run, {K_WORKERS} parallel workers; '
      f'{len(todo) * budget / 3600:.0f} GPU hours of isolated time in total')
'''

c3 = '''# Run (resumable; stops at DEADLINE_H)
shutil.rmtree(cfg['claim_dir'], ignore_errors=True); os.makedirs(cfg['claim_dir'])
for fn in os.listdir(run / 'results'):
    if fn.endswith('.err'): os.remove(run / 'results' / fn)
LOGS = [run / 'logs' / f'worker{w}_{time.strftime("%m%d_%H%M")}.log' for w in range(K_WORKERS)]
procs = []
for w in range(min(K_WORKERS, len(todo))):
    lf = open(LOGS[w], 'w'); env = dict(os.environ)
    if device.type == 'cuda': env['CUDA_VISIBLE_DEVICES'] = str(w % torch.cuda.device_count())   # one GPU per worker
    procs.append(subprocess.Popen([sys.executable, '-u', str(run / 'code' / 'worker20.py'), str(run), str(w)],
                                  stdout=lf, stderr=subprocess.STDOUT, env=env))
    time.sleep(2 if QUICK_TEST else 20)
def tail(p, n=4):
    try: return ''.join(open(p).readlines()[-n:])
    except OSError: return ''
def n_done(): return sum((run / 'results' / (W.job_key(j) + '.json')).exists() for j in jobs)
t0, last, last_n = time.time(), 0, -1
STOPPED = False
while procs and any(p.poll() is None for p in procs):
    if (time.time() - T_START) / 3600 > DEADLINE_H:
        for p in procs: p.terminate()
        for p in procs:
            try: p.wait(60)
            except subprocess.TimeoutExpired: p.kill()
        STOPPED = True; break
    time.sleep(5 if QUICK_TEST else 30)
    n = n_done()
    if n != last_n or time.time() - last > 600:
        print(f'[{time.strftime("%H:%M")}] {n}/{len(jobs)} runs done | {(time.time()-t0)/60:.0f} min', flush=True)
        for lp in LOGS[:len(procs)]: print('   ' + tail(lp, 2).replace('\\n', '\\n   ').rstrip())
        last, last_n = time.time(), n
errs = [fn for fn in os.listdir(run / 'results') if fn.endswith('.err')]
missing = [W.job_key(j) for j in jobs if not (run / 'results' / (W.job_key(j) + '.json')).exists()]
if STOPPED:
    print(f'Stopped at the {DEADLINE_H} h limit: {n_done()}/{len(jobs)} runs done. '
          'Add this version\\'s output as input and commit again to continue.')
elif errs or missing:
    for lp in LOGS[:len(procs)]: print(f'--- {lp.name} (tail) ---\\n' + tail(lp, 30))
    raise RuntimeError(f'{len(missing)} runs missing, {len(errs)} failed: {errs[:5]}. Fix, then commit again.')
else:
    print(f'All {len(jobs)} runs done.')
'''

c4 = '''# Summary of the finished runs (the paired statistics are made offline with paper2/analysis/stats)
import pandas as pd
rows = []
for j in jobs:
    p = run / 'results' / (W.job_key(j) + '.json')
    if not p.exists(): continue
    r = json.loads(p.read_text())
    rows.append(dict(method=(j['method'].split('+') + ['base'])[1], field=j['field'], noise=j['noise'], seed=j['seed'],
                     k_err=r['D_err'], k_err_inner=r['D_err_inner'], rho_net=r['rho_net_final'], rho_fwd=r['rho_fwd_final'],
                     lam=r['lam_final'], alpha_u=r['alpha_u_final']))
df = pd.DataFrame(rows)
if df.empty:
    print('No finished v20 runs yet.')
else:
    df.to_csv(run / 'outputs' / 'results_v20.csv', index=False)
    pd.set_option('display.width', 200); pd.set_option('display.max_columns', None)
    print(df.groupby(['method', 'field', 'noise']).agg(n=('k_err', 'size'), k_err=('k_err', 'median'),
          rho_net=('rho_net', 'median'), rho_fwd=('rho_fwd', 'median')).round(3))
'''

WORKER = r'''
import os, sys, json, time, traceback
run_dir, wid = sys.argv[1], int(sys.argv[2])
sys.path.insert(0, os.path.join(run_dir, 'code'))
import torch
import pikan_v20_darcy_lib as W
cfg = json.load(open(os.path.join(run_dir, 'code', 'config.json')))
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
claims = cfg['claim_dir']; os.makedirs(claims, exist_ok=True)
def log(msg): print(f'[w{wid} {time.strftime("%H:%M:%S")}] {msg}', flush=True)
log(f'worker started on {device}')
n_run = 0
for j in cfg['jobs']:
    key = W.job_key(j)
    if os.path.exists(os.path.join(run_dir, 'results', key + '.json')): continue
    try:
        fd = os.open(os.path.join(claims, key), os.O_CREAT | os.O_EXCL | os.O_WRONLY); os.write(fd, str(wid).encode()); os.close(fd)
    except FileExistsError:
        continue
    log(f'START {key}')
    t0 = time.time()
    try:
        r = W.run_job20(j, cfg, run_dir, device, log=lambda m: log(m))
        log(f'DONE  {key}: k err {r["D_err"]:.3e} | rho net {r["rho_net_final"]:.2f} fwd {r["rho_fwd_final"]:.2f} | {time.time()-t0:.0f}s')
        n_run += 1
    except Exception:
        tb = traceback.format_exc(); log(f'FAILED {key}\n{tb}')
        with open(os.path.join(run_dir, 'results', key + '.err'), 'w') as fh: fh.write(tb)
    if device.type == 'cuda': torch.cuda.empty_cache()
log(f'worker finished ({n_run} jobs)')
'''
c_src = ('# Embedded sources (tested on CPU; checked by SHA-256 in the next cell)\n'
         f'DARCY_SRC = {DAR!r}\nLIB20_SRC = {LIB!r}\nWORKER20_SRC = {WORKER!r}\n')

def cell(src, kind='code'):
    d = dict(cell_type=kind, metadata={}, source=src.splitlines(keepends=True))
    if kind == 'code': d.update(execution_count=None, outputs=[])
    return d
nb = dict(nbformat=4, nbformat_minor=5,
          metadata=dict(kernelspec=dict(display_name='Python 3', name='python3', language='python'), language_info=dict(name='python'),
                        kaggle=dict(accelerator='nvidiaTeslaT4', isGpuEnabled=True, isInternetEnabled=False)),
          cells=[cell(md0, 'markdown'), cell(c_src), cell(c1), cell(c2), cell(c3), cell(c4)])
nb['cells'][1]['metadata'] = {'jupyter': {'source_hidden': True}}
json.dump(nb, open('PINN_KAN_PIKAN_v20_darcy_kaggle.ipynb', 'w'), indent=1)
print('notebook written; lib', H_LIB[:12], 'darcy', H_DAR[:12])
