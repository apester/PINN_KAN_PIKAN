"""Builds PINN_KAN_PIKAN_v19_kaggle.ipynb from the cells of the tested Colab notebook (build_nb.py).
Changes for Kaggle only: input and output folders, resuming from an earlier version's output,
one worker per GPU (T4 x2 gives two workers), and a stop before Kaggle's 12-hour session limit.
The training library, the configuration, the budget rule and the pass rule are unchanged."""
import json, runpy
import os
B = runpy.run_path('build_nb.py' if os.path.exists('build_nb.py') else 'dev/build_nb.py')   # run from v19/ in the repository
md0, c1, c2, c3, c4, cell = B['md0'], B['c1'], B['c2'], B['c3'], B['c4'], B['cell']

def sub(s, old, new, n=1):
    assert s.count(old) == n, (old, s.count(old))
    return s.replace(old, new)

md0k = md0.split('**How to run:**')[0] + """**How to run on Kaggle (free GPU quota, 30 h per week):**
1. Upload the input zip `pikan_v19_kaggle_inputs.zip` once as a Kaggle dataset (Datasets → New dataset), e.g. named `pikan-v19-inputs`.
2. Create a notebook from this file (File → Import notebook), Add input → your dataset, Settings → Accelerator → **GPU T4 x2** (or P100), Internet may stay off.
3. **Save Version → Save & Run All (Commit)**. It runs in the background for up to 12 hours; the notebook stops its workers at 11.5 h so that the checkpoints are written to the output.
4. To continue: open the notebook, **Add input → Notebook output** of the previous version (this notebook itself), and commit again. Finished runs are copied in and skipped; interrupted runs resume from their last checkpoint (every 2,500 steps). The checkpoints do not store the random-number state, so a resumed run can differ slightly from an uninterrupted one.

The step budgets are measured once, on the GPU of the first session, and kept fixed (`v19/code/timing.json`); if a later session gets another GPU type, the notebook says so and keeps the first measurement, so all runs keep equal step counts.
"""

c1k = sub(c1, "K_WORKERS  = None             # None: from GPU memory (max 3)",
          "K_WORKERS  = None             # None: one worker per GPU (Kaggle T4 x2: 2)\nDEADLINE_H = 11.5             # stop workers before Kaggle's 12-hour limit\nT_START = time.time()")
c1k = sub(c1k, "raise RuntimeError('No GPU. Colab: Runtime > Change runtime type > GPU, then Run all.')",
          "raise RuntimeError('No GPU. Kaggle: Settings > Accelerator > GPU T4 x2 (or P100), then commit again.')")
old_root = c1k[c1k.index("try:\n    IN_COLAB"):c1k.index("src = root / 'v17a'")]
c1k = c1k.replace(old_root, """KROOT = Path(os.environ.get('KAGGLE_ROOT', '/kaggle'))   # KAGGLE_ROOT only for local tests
hits = sorted((KROOT / 'input').glob('**/v17a/setup.npz'))
if not hits:
    raise FileNotFoundError('Input dataset not found: add the dataset made from pikan_v19_kaggle_inputs.zip (Add input).')
INP = hits[0].parent.parent                      # .../v17a/setup.npz -> folder holding v17a, v10, v19
root = KROOT / 'working' / 'Pikan'
# resume: copy the v19 folder of an earlier version's output (attached via Add input > Notebook output)
RUN_NAME = 'v19_quicktest' if QUICK_TEST else 'v19'
prev = [p for p in (KROOT / 'input').glob(f'**/Pikan/{RUN_NAME}') if (p / 'code' / 'config.json').exists()]
for p in prev:
    for f in sorted(p.rglob('*')):
        t = root / RUN_NAME / f.relative_to(p)
        if f.is_file() and not t.exists():
            t.parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(f, t)
    print('Resumed from earlier output:', p)
""")
c1k = sub(c1k, "src = root / 'v17a'", "src = INP / 'v17a'")
c1k = sub(c1k, "if QUICK_TEST and not lib19.exists():\n    shutil.copyfile(root / 'v19' / 'code' / 'pikan_v19_lib.py', lib19)",
          "if not lib19.exists():\n    shutil.copyfile(INP / 'v19' / 'code' / 'pikan_v19_lib.py', lib19)")

c2k = sub(c2, "    T = json.loads(timing_path.read_text()); print('Step times loaded (fixed after the first session).')",
          "    T = json.loads(timing_path.read_text()); print('Step times loaded (fixed after the first session).')\n"
          "    if T.get('gpu') != GPU_NAME:\n"
          "        print(f\"Note: step times were measured on {T.get('gpu')}; this session has {GPU_NAME}. Step counts stay as measured.\")")
c2k = sub(c2k, "    K_WORKERS = 1 if device.type != 'cuda' else (3 if GPU_MEM_GB >= 40 else 2 if GPU_MEM_GB >= 20 else 1)",
          "    K_WORKERS = 1 if device.type != 'cuda' else max(1, torch.cuda.device_count())")

c3k = sub(c3, "    procs.append(subprocess.Popen([sys.executable, '-u', str(run / 'code' / 'worker19.py'), str(run), str(w)],\n                                  stdout=lf, stderr=subprocess.STDOUT))",
          "    env = dict(os.environ)\n"
          "    if device.type == 'cuda': env['CUDA_VISIBLE_DEVICES'] = str(w % torch.cuda.device_count())   # one GPU per worker\n"
          "    procs.append(subprocess.Popen([sys.executable, '-u', str(run / 'code' / 'worker19.py'), str(run), str(w)],\n"
          "                                  stdout=lf, stderr=subprocess.STDOUT, env=env))")
c3k = sub(c3k, "t0, last, last_n = time.time(), 0, -1\nwhile procs and any(p.poll() is None for p in procs):\n",
          "t0, last, last_n = time.time(), 0, -1\nSTOPPED = False\nwhile procs and any(p.poll() is None for p in procs):\n"
          "    if (time.time() - T_START) / 3600 > DEADLINE_H:\n"
          "        for p in procs: p.terminate()\n"
          "        for p in procs:\n"
          "            try: p.wait(60)\n"
          "            except subprocess.TimeoutExpired: p.kill()\n"
          "        STOPPED = True; break\n")
c3k = sub(c3k, "if errs or missing:\n",
          "if STOPPED:\n"
          "    print(f'Stopped at the {DEADLINE_H} h limit: {n_done()}/{len(jobs)} runs done. '\n"
          "          'Add this version\\'s output as input and commit again to continue.')\n"
          "elif errs or missing:\n")
c3k = sub(c3k, "print(f'All {len(jobs)} runs done.')", "else:\n    print(f'All {len(jobs)} runs done.')")
c4k = sub(c4, "base_dir = root / 'v10' / 'results'", "base_dir = INP / 'v10' / 'results'")

nb = dict(nbformat=4, nbformat_minor=5,
          metadata=dict(kernelspec=dict(display_name='Python 3', name='python3', language='python'),
                        language_info=dict(name='python'),
                        kaggle=dict(accelerator='nvidiaTeslaT4', isGpuEnabled=True, isInternetEnabled=False)),
          cells=[cell(md0k, 'markdown'), cell(c1k), cell(c2k), cell(c3k), cell(c4k)])
json.dump(nb, open('PINN_KAN_PIKAN_v19_kaggle.ipynb', 'w'), indent=1)
print('Kaggle notebook written')
