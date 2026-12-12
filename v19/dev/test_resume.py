import os, tempfile
from pathlib import Path
# Colab/Pikan folder: the one that contains this v19 folder (Drive layout), or PIKAN_ROOT
ROOT = Path(os.environ.get('PIKAN_ROOT') or Path(__file__).resolve().parents[2]).expanduser()
if not (ROOT / 'v17a' / 'code' / 'pikan_v10_lib.py').exists():
    raise FileNotFoundError(f'No v17a/code/pikan_v10_lib.py under {ROOT}. Set PIKAN_ROOT to your Colab/Pikan folder.')
os.chdir(tempfile.mkdtemp(prefix='v19test_'))   # checkpoints of the test go to a temporary folder
import sys, os, json, time
sys.path[:0] = [str(ROOT / 'v19' / 'code'), str(ROOT / 'v17a' / 'code')]
import torch
import pikan_v10_lib as V, pikan_v19_lib as W
V.load_setup(str(ROOT / 'v17a' / 'setup.npz'))
cfg = json.load(open(ROOT / 'v17a' / 'code' / 'config.json'))
cfg.update(coll_bs=256, warmup=10, ctrl_every=5, eval_every=10, print_every=20, ckpt_every=20, reg_bs=256)
dev = torch.device('cpu'); torch.set_num_threads(2)
for m in ('U', '2S'):
    ck = f'resume_{m}.pt'
    if os.path.exists(ck): os.remove(ck)
    c1 = dict(cfg, max_wall_s=0.6 * 45)            # stop after ~60 % of the run: last checkpoint at step 20 or 40
    r1, _ = W.train_net19(f'{W.BASE}+{m}', 'F4', 0.05, 1, 100, 60, c1, dev, ck, log=print)
    print(m, 'interrupted at step', r1['steps'], '| checkpoint exists:', os.path.exists(ck))
    st = torch.load(ck, weights_only=False); print('   checkpoint step', st['step'], 'stage', st['v19']['stage'], 'sweep', len(st['v19']['sweep']))
    r2, _ = W.train_net19(f'{W.BASE}+{m}', 'F4', 0.05, 1, 100, 60, cfg, dev, ck, log=print)
    print(m, 'resumed and finished: steps', r2['steps'], 'hist', len(r2['hist']), 'sweep', len(r2['sweep']), 'D_err %.3f' % r2['D_err'])
    os.remove(ck)
