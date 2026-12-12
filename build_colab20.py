"""Colab version of the v20 Darcy notebook: Drive paths, up to three workers on one GPU, no 12-h deadline."""
import json, copy, sys
src = json.load(open(sys.argv[1] if len(sys.argv) > 1 else '/mnt/user-data/outputs/PINN_KAN_PIKAN_v20_darcy_kaggle.ipynb'))
nb = copy.deepcopy(src)
S = lambda c: ''.join(c['source'])
def sub(i, old, new):
    s = S(nb['cells'][i]); assert s.count(old) == 1, (i, old[:60]); nb['cells'][i]['source'] = s.replace(old, new).splitlines(True)

sub(0, '# PIKAN v20 — physics-informed networks on the Darcy problem (paper 2, Sections 3.2 and 5.6)',
       '# PIKAN v20 — physics-informed networks on the Darcy problem, Colab version (paper 2, Sections 3.2 and 5.6)')
md = S(nb['cells'][0]); i = md.index('**How to run on Kaggle:**')
nb['cells'][0]['source'] = (md[:i] +
 '**How to run on Colab:** the notebook expects `Colab/Pikan/v17a/code/pikan_v10_lib.py` on Google Drive (already there\n'
 'from v19) and writes to `Colab/Pikan/v20`. Runtime → Change runtime type → A100 GPU, then Run all. Up to three runs go in\n'
 'parallel on one GPU (by GPU memory). After a disconnect, reconnect a GPU and Run all again: finished runs are kept,\n'
 'interrupted runs resume from their last checkpoint (every 2,500 steps; the random-number state is not restored, so a\n'
 'resumed run can differ slightly).\n').splitlines(True)

sub(2, "K_WORKERS  = None                  # None: one worker per GPU (Kaggle T4 x2: 2)\nDEADLINE_H = 11.5                  # stop workers before Kaggle's 12-hour limit",
       "K_WORKERS  = None                  # None: from GPU memory (A100 40 GB: 3)\nDEADLINE_H = 1e9                   # no session limit on Colab; a disconnect is resumed by Run all")
sub(2, "    raise RuntimeError('No GPU. Kaggle: Settings > Accelerator > GPU T4 x2 (or P100), then commit again.')",
       "    raise RuntimeError('No GPU. Colab: Runtime > Change runtime type > GPU (A100), then Run all.')")
old = S(nb['cells'][2])
a = old.index("KROOT = Path("); b = old.index("run = root / RUN_NAME")
new_block = ("try:\n    IN_COLAB = 'google.colab' in str(get_ipython())\nexcept NameError:\n    IN_COLAB = False\n"
 "if IN_COLAB:\n    from google.colab import drive\n    drive.mount('/content/drive')\n    root = Path('/content/drive/MyDrive/Colab/Pikan')\n"
 "else:\n    root = Path(os.environ.get('PIKAN_ROOT', './Colab/Pikan')).resolve()   # local tests\n"
 "hits = [root / 'v17a' / 'code' / 'pikan_v10_lib.py']\n"
 "if not hits[0].exists():\n    raise FileNotFoundError(f'{hits[0]} not found on Drive')\n"
 "RUN_NAME = 'v20_quicktest' if QUICK_TEST else 'v20'\n")
nb['cells'][2]['source'] = (old[:a] + new_block + old[b:]).splitlines(True)

sub(3, "    K_WORKERS = 1 if device.type != 'cuda' else max(1, torch.cuda.device_count())",
       "    K_WORKERS = 1 if device.type != 'cuda' else (3 if GPU_MEM_GB >= 40 else 2 if GPU_MEM_GB >= 20 else 1)")
sub(4, "    if device.type == 'cuda': env['CUDA_VISIBLE_DEVICES'] = str(w % torch.cuda.device_count())   # one GPU per worker\n", "")
sub(4, "# Run (resumable; stops at DEADLINE_H)", "# Run (resumable: finished runs are kept, interrupted runs continue from their checkpoint)")
sub(4, "          'Add this version\\'s output as input and commit again to continue.')", "          'Run all again to continue.')")
sub(4, "Fix, then commit again.", "Fix, then Run all again.")
for c in nb['cells']:
    if c['cell_type'] == 'code': c['outputs'] = []; c['execution_count'] = None
json.dump(nb, open('/home/claude/v20/PINN_KAN_PIKAN_v20_darcy_colab.ipynb', 'w'), indent=1)
print('written')
