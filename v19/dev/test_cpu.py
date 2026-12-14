import os, tempfile
from pathlib import Path
# Colab/Pikan folder: the one that contains this v19 folder (Drive layout), or PIKAN_ROOT
ROOT = Path(os.environ.get('PIKAN_ROOT') or Path(__file__).resolve().parents[2]).expanduser()
if not (ROOT / 'v17a' / 'code' / 'pikan_v10_lib.py').exists():
    raise FileNotFoundError(f'No v17a/code/pikan_v10_lib.py under {ROOT}. Set PIKAN_ROOT to your Colab/Pikan folder.')
os.chdir(tempfile.mkdtemp(prefix='v19test_'))   # checkpoints of the test go to a temporary folder
import sys, os, json, time, shutil
sys.path[:0] = [str(ROOT / 'v19' / 'code'), str(ROOT / 'v17a' / 'code')]
import torch, numpy as np
import pikan_v10_lib as V, pikan_v19_lib as W
V.load_setup(str(ROOT / 'v17a' / 'setup.npz'))
cfg = json.load(open(ROOT / 'v17a' / 'code' / 'config.json'))
cfg.update(coll_bs=256, warmup=10, ctrl_every=5, eval_every=10, print_every=20, ckpt_every=20, reg_bs=256)
dev = torch.device('cpu'); torch.set_num_threads(2)
shutil.rmtree('test_run', ignore_errors=True)
for m in W.MODES:
    t = time.time()
    res, g = W.train_net19(f'{W.BASE}+{m}', 'F3', 0.1, 0, 100, 60, cfg, dev, 'test_run_ck.pt', log=lambda s: None)
    print(f'{m:3s} {time.time()-t:5.1f}s steps {res["steps"]} steps1 {res["steps1"]} D_err {res["D_err"]:.3f} '
          f'rho_net {res["rho_net_final"]:.2f} rho_fwd {res["rho_fwd_final"]:.2f} lam {res["lam_final"]:.2e} a_u {res["alpha_u_final"]:.2e} '
          f'hist {len(res["hist"])} sweep {len(res["sweep"])} choice {res["sweep_choice"]}')
    if m == '2S': print('   sweep:', [(f'{x["alpha"]:.0e}', round(x['rho_fwd'], 2)) for x in res['sweep']])
    if os.path.exists('test_run_ck.pt'): os.remove('test_run_ck.pt')
