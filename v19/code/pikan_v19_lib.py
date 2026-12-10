"""PIKAN v19 -- regularising the u-fit (paper 2, Section 5).

Extends the unchanged v17 library (pikan_v10_lib.py, hash-checked by the notebook). All methods use the grid-16 KAN
for u and the MLP for log D of 'KANu16-MLPD', the same data, initialisation (same seed) and protocol, and one
discrepancy controller (paper eq. controller): every `ctrl_every` steps after the warm-up a weight w is multiplied
by f (rho_ema < tau) or divided by f (rho_ema >= tau), where rho = data misfit / noise^2 (paper eq. rho).

Methods (name = 'KANu16-MLPD+<mode>'):
  +L   data weight lambda_d steered by the controller instead of gradient-norm balancing (paper Sec. m-lambda)
  +U   H1 penalty on the state, weight alpha_u steered by the controller (paper Sec. m-state)
  +2S  two stages: +U for the first part of the budget, then u frozen and log D refitted from the equation error
       with an H1 penalty whose weight is chosen by the discrepancy principle on forward solves (paper Sec. m-twostage)
  +LD  +L plus a fixed H1 penalty on log D (optional, paper Sec. m-combined)
"""
import os, json, time, math, copy
import numpy as np
import torch
import torch.nn as nn
from scipy.interpolate import RegularGridInterpolator
import pikan_v10_lib as V

BASE = 'KANu16-MLPD'
MODES = ('L', 'U', '2S', 'LD')
DEFAULTS = dict(tau=1.0, ctrl_every=50, ctrl_factor=1.3, rho_ema=0.98,
                lam_min=1e-6, lam_max=1e2,                 # +L, +LD
                u_alpha0=1e-6, u_min=1e-8, u_max=1e3,       # +U, +2S stage 1
                ld_alpha=1.3e-4, reg_bs=4096,               # +LD (median final weight of the v15 1 % runs)
                s2_alphas=[10.0 ** (-k) for k in range(1, 9)],   # +2S stage 2: 1e-1 ... 1e-8, decreasing
                s2_lr=1e-3, s2_split=0.5)

def mode_of(kind):
    if '+' not in kind or kind.split('+', 1)[0] != BASE or kind.split('+', 1)[1] not in MODES:
        raise ValueError(f'unknown v19 method {kind!r}')
    return kind.split('+', 1)[1]

def residual_and_grad(model, X):
    """PDE residual as in V.residual, plus the gradient of u w.r.t. the normalised inputs (t, x, y)."""
    X = X.clone().requires_grad_(True)
    u = model(X)
    g = torch.autograd.grad(u, X, torch.ones_like(u), create_graph=True)[0]
    ut, ux, uy = g[:, 0:1] * V.ST_, g[:, 1:2] * V.SX_, g[:, 2:3] * V.SY_
    uxx = torch.autograd.grad(g[:, 1:2], X, torch.ones_like(u), create_graph=True)[0][:, 1:2] * V.SX_**2
    uyy = torch.autograd.grad(g[:, 2:3], X, torch.ones_like(u), create_graph=True)[0][:, 2:3] * V.SY_**2
    Dv = model.D_of(X[:, 1:3])
    gD = torch.autograd.grad(Dv, X, torch.ones_like(Dv), create_graph=True)[0]
    r = ut + V.CX * ux + V.CY * uy - (Dv * (uxx + uyy) + gD[:, 1:2] * V.SX_ * ux + gD[:, 2:3] * V.SY_ * uy)
    return r, g

def h1_logD(model, n, device):
    XY = (torch.rand(n, 2, device=device) * 2 - 1).requires_grad_(True)
    ld = model.dnet(XY)
    gr = torch.autograd.grad(ld, XY, torch.ones_like(ld), create_graph=True)[0]
    return (gr**2).sum(1).mean()

def forward_misfit(Dg, field, noise, seed, nsens):
    """rho of the forward solution (N = 80 solver of the v17 library) for a nodal 81x81 coefficient."""
    d, rms, _ = V.observations(field, noise, seed, nsens)
    x, out = V.solve_var(80, lambda X, Y: Dg, V.CX, V.CY, V.OBS_T)
    pred = np.concatenate([RegularGridInterpolator((x, x), out[t], method='cubic')(np.c_[V.SY[:nsens], V.SX[:nsens]])
                           for t in V.OBS_T])
    return float(np.mean((pred - d)**2) / (noise * rms)**2)

class Trainer19(V.Trainer):
    def __init__(self, kind, field, noise, seed, nsens, steps, cfg, device, steps1=None):
        cfg = {**DEFAULTS, **cfg}
        super().__init__(BASE, field, noise, seed, nsens, steps, cfg, device)   # same model init as the baseline
        self.kind, self.mode = kind, mode_of(kind)
        self.noise, self.seed, self.nsens = noise, seed, nsens
        self.rho_ema, self.alpha_u, self.stage = None, cfg['u_alpha0'], 1
        self.steps1 = steps if self.mode != '2S' else (steps1 if steps1 is not None else int(cfg['s2_split'] * steps))
        self.sweep, self.seg_states = [], []

    # ── stage 1 (all modes) ────────────────────────────────────────────────────────────────
    def step(self):
        if self.mode == '2S' and self.step_i >= self.steps1:
            return self.step_stage2()
        cfg = self.cfg; self.step_i += 1; s = self.step_i
        r, g = residual_and_grad(self.model, self.sample(cfg['coll_bs']))
        l_pde = (r**2).mean()
        l_data = ((self.model(self.X_obs) - self.d_obs)**2).mean() / self.rms2
        rho = l_data.item() / self.noise2
        self.rho_ema = rho if self.rho_ema is None else cfg['rho_ema'] * self.rho_ema + (1 - cfg['rho_ema']) * rho
        ctrl = s % cfg['ctrl_every'] == 0 and s > cfg['warmup']
        under = self.rho_ema < cfg['tau']
        f = cfg['ctrl_factor']
        if self.mode in ('L', 'LD') and s > cfg['warmup']:
            if ctrl:   # lower the data weight while the data are fitted below the noise level, else raise it
                self.lam = min(max(self.lam * (1 / f if under else f), cfg['lam_min']), cfg['lam_max'])
        elif (s - 1) % cfg['balance_every'] == 0:     # gradient-norm balancing, as in the v17 protocol
            gp = torch.autograd.grad(l_pde, self.net_params, retain_graph=True, allow_unused=True)
            gd = torch.autograd.grad(l_data, self.net_params, retain_graph=True, allow_unused=True)
            npde = torch.sqrt(sum((x**2).sum() for x in gp if x is not None)).item()
            ndat = torch.sqrt(sum((x**2).sum() for x in gd if x is not None)).item() + 1e-12
            self.lam = cfg['balance_alpha'] * self.lam + (1 - cfg['balance_alpha']) * min(max(npde / ndat, 1e-2), 1e6)
        reg = 0.0
        if self.mode in ('U', '2S'):
            if ctrl:   # raise the state penalty while the data are fitted below the noise level, else lower it
                self.alpha_u = min(max(self.alpha_u * (f if under else 1 / f), cfg['u_min']), cfg['u_max'])
            reg = self.alpha_u * (g**2).sum(1).mean() / self.rms2      # paper eq. Pu
        elif self.mode == 'LD':
            reg = cfg['ld_alpha'] * h1_logD(self.model, cfg['reg_bs'], self.dev)
        loss = l_pde + self.lam * (l_data + reg)
        if not torch.isfinite(loss):
            self.model.load_state_dict(self.ema.state_dict()); return None
        self.opt.zero_grad(set_to_none=True); loss.backward()
        nn.utils.clip_grad_norm_(self.net_params, cfg['clip']); self.opt.step(); self.sched.step()
        with torch.no_grad():
            dcy = min(cfg['ema_decay'], (1 + s) / (10 + s))
            torch._foreach_lerp_(self.ema_params, self.net_params, 1 - dcy)
        if self.mode == '2S' and self.step_i == self.steps1:
            self.enter_stage2()
        return l_pde, l_data

    # ── stage 2 (+2S): equation error with frozen u, alpha_D by the discrepancy principle ─────
    def enter_stage2(self):
        cfg = self.cfg
        unet = copy.deepcopy(self.ema.unet)
        for p in unet.parameters(): p.requires_grad_(False)
        torch.manual_seed(10_000 + self.seed)
        model2 = V.InverseModel(unet, V._mlp_d()).to(self.dev)       # fresh coefficient network
        self.model, self.stage = model2, 2
        self.net_params = list(self.model.dnet.parameters())
        self.opt = torch.optim.Adam(self.net_params, lr=cfg['s2_lr'])
        self.sched = torch.optim.lr_scheduler.LambdaLR(self.opt, lambda s: 1.0)
        self.ema = copy.deepcopy(self.model)
        for p in self.ema.parameters(): p.requires_grad_(False)
        self.ema_params = list(self.ema.dnet.parameters())
        n_seg = len(cfg['s2_alphas'])
        self.seg_len = max(1, (self.steps - self.steps1) // n_seg)

    def seg_index(self):
        return min((self.step_i - self.steps1) // self.seg_len, len(self.cfg['s2_alphas']) - 1)

    def step_stage2(self):
        cfg = self.cfg; self.step_i += 1; s = self.step_i
        k = min((s - 1 - self.steps1) // self.seg_len, len(cfg['s2_alphas']) - 1)
        alpha = cfg['s2_alphas'][k]
        r, _ = residual_and_grad(self.model, self.sample(cfg['coll_bs']))
        l_pde = (r**2).mean()
        loss = l_pde + alpha * h1_logD(self.model, cfg['reg_bs'], self.dev)
        if not torch.isfinite(loss):
            self.model.dnet.load_state_dict(self.ema.dnet.state_dict()); return None
        self.opt.zero_grad(set_to_none=True); loss.backward()
        nn.utils.clip_grad_norm_(self.net_params, cfg['clip']); self.opt.step(); self.sched.step()
        with torch.no_grad():
            dcy = min(cfg['ema_decay'], (1 + s - self.steps1) / (10 + s - self.steps1))
            torch._foreach_lerp_(self.ema_params, self.net_params, 1 - dcy)
        seg_end = (s - self.steps1) % self.seg_len == 0 and len(self.sweep) < len(cfg['s2_alphas'])
        if seg_end or (s == self.steps and len(self.sweep) < len(cfg['s2_alphas'])):
            ev, Dg = self.evaluate(with_u=False)
            rho_f = forward_misfit(Dg, self.field, self.noise, self.seed, self.nsens)
            self.sweep.append(dict(alpha=alpha, rho_fwd=rho_f, step=s, **ev))
            self.seg_states.append(copy.deepcopy(self.ema.dnet.state_dict()))
        with torch.no_grad():
            l_data = ((self.model(self.X_obs) - self.d_obs)**2).mean() / self.rms2
        return l_pde, l_data

    def finish(self):
        """+2S: pick the largest alpha_D whose forward misfit does not exceed tau (else the smallest misfit)."""
        if self.mode != '2S' or not self.sweep: return None
        ok = [i for i, x in enumerate(self.sweep) if x['rho_fwd'] <= self.cfg['tau']]
        i = ok[0] if ok else int(np.argmin([x['rho_fwd'] for x in self.sweep]))
        self.ema.dnet.load_state_dict(self.seg_states[i])
        return i

    # ── checkpoints ───────────────────────────────────────────────────────────────────────
    def state(self, elapsed):
        st = super().state(elapsed)
        st.update(v19=dict(rho_ema=self.rho_ema, alpha_u=self.alpha_u, stage=self.stage, sweep=self.sweep,
                           seg_states=self.seg_states))
        return st
    def load(self, ck):
        x = ck['v19']
        if x['stage'] == 2: self.enter_stage2()
        el = super().load(ck)
        self.rho_ema, self.alpha_u, self.sweep, self.seg_states = x['rho_ema'], x['alpha_u'], x['sweep'], x['seg_states']
        return el

def measure_step_time(kind, cfg, device, warm=20, timed=60, stage=1):
    """Seconds per step of `kind` (stage 1, or stage 2 of +2S) on F3, 10 % noise, seed 0."""
    tr = Trainer19(kind, 'F3', 0.1, 0, V.N_SENSORS, 10**6, cfg, device, steps1=10**6 if stage == 1 else 1)
    if stage == 2:
        tr.step(); tr.step()                      # step 1 ends stage 1 (steps1 = 1) and switches to stage 2
    sync = (lambda: torch.cuda.synchronize()) if device.type == 'cuda' else (lambda: None)
    for _ in range(warm): tr.step()
    sync(); t0 = time.time()
    for _ in range(timed): tr.step()
    sync(); dt = (time.time() - t0) / timed
    del tr
    if device.type == 'cuda': torch.cuda.empty_cache()
    return dt

def train_net19(kind, field, noise, seed, nsens, steps, cfg, device, ckpt_path, steps1=None, log=print):
    tr = Trainer19(kind, field, noise, seed, nsens, steps, cfg, device, steps1=steps1)
    cfg = tr.cfg
    elapsed0 = 0.0
    if os.path.exists(ckpt_path):
        elapsed0 = tr.load(torch.load(ckpt_path, map_location=device, weights_only=False))
        log(f'    resumed at step {tr.step_i} (stage {tr.stage})')
    t_start = time.time() - elapsed0
    while tr.step_i < steps:
        if time.time() - t_start > cfg['max_wall_s']:
            log(f'    wall-clock limit reached at step {tr.step_i}'); break
        r = tr.step(); s = tr.step_i
        if r is None: continue
        if s % cfg['eval_every'] == 0 or s == steps:
            ev, _ = tr.evaluate(with_u=(s % cfg['print_every'] == 0 or s == steps))
            tr.hist.append(dict(step=s, t=time.time() - t_start, stage=tr.stage, l_pde=r[0].item(), l_data=r[1].item(),
                                rho=r[1].item() / tr.noise2, rho_ema=tr.rho_ema, lam=tr.lam, alpha_u=tr.alpha_u, **ev))
        if s % cfg['print_every'] == 0:
            h = tr.hist[-1]
            log(f'    {kind} {s:6d}/{steps} st{tr.stage} | pde {h["l_pde"]:.2e} rho {h["rho"]:.2f} (ema {h["rho_ema"]:.2f}) '
                f'lam {tr.lam:.1e} a_u {tr.alpha_u:.1e} | D err {h["D_err"]:.3e} | {time.time()-t_start:.0f}s')
        if s % cfg['ckpt_every'] == 0:
            torch.save(tr.state(time.time() - t_start), ckpt_path + '.tmp'); os.replace(ckpt_path + '.tmp', ckpt_path)
    chosen = tr.finish()
    total = time.time() - t_start
    ev, Dg = tr.evaluate()
    rho_f = forward_misfit(Dg, field, noise, seed, nsens)
    with torch.no_grad():
        rho_net = (((tr.ema(tr.X_obs) - tr.d_obs)**2).mean() / tr.rms2).item() / tr.noise2
    res = dict(method=kind, field=field, noise=noise, nsens=nsens, seed=seed, steps=tr.step_i, steps_planned=steps,
               steps1=tr.steps1, time_s=total, params=sum(p.numel() for p in tr.model.parameters()), hist=tr.hist,
               rho_net_final=rho_net, rho_fwd_final=rho_f, lam_final=tr.lam, alpha_u_final=tr.alpha_u,
               sweep=tr.sweep, sweep_choice=chosen, **ev)
    return res, dict(D_grid=Dg)

def job_key(j): return V.job_key(j)

def run_job19(j, cfg, run_dir, device, log=print):
    key = job_key(j)
    for sub in ('results', 'checkpoints'): os.makedirs(os.path.join(run_dir, sub), exist_ok=True)
    steps = cfg['steps'][j['method']]
    steps1 = cfg.get('steps1', {}).get(j['method'])
    ck = os.path.join(run_dir, 'checkpoints', key + '_train.pt')
    res, grids = train_net19(j['method'], j['field'], j['noise'], j['seed'], j['nsens'], steps, cfg, device, ck,
                             steps1=steps1, log=log)
    if res['steps'] != steps:
        raise RuntimeError(f'{key} stopped at step {res["steps"]} of {steps}; checkpoint kept, rerun to resume')
    res['device'] = torch.cuda.get_device_name(0) if device.type == 'cuda' else 'cpu'
    np.savez(os.path.join(run_dir, 'results', key + '_grids.npz'), **grids)
    p = os.path.join(run_dir, 'results', key + '.json')
    with open(p + '.tmp', 'w') as fh: json.dump(res, fh, default=float)
    os.replace(p + '.tmp', p)                 # the .json is written last: it marks the job as done
    try: os.remove(ck)
    except OSError: pass
    return res

def make_jobs(modes=('L', 'U', '2S'), fields=('F3', 'F4'), seeds=(0, 1, 2), noises=(0.10, 0.01, 0.05)):
    """10 % noise first (the pilot criterion needs it), then 1 %, then 5 %."""
    return [dict(method=f'{BASE}+{m}', field=f, noise=nz, nsens=V.N_SENSORS, seed=s, stage=1)
            for nz in noises for s in seeds for f in fields for m in modes]

WORKER_SRC = r'''
import os, sys, json, time, traceback
run_dir, wid = sys.argv[1], int(sys.argv[2])
sys.path.insert(0, os.path.join(run_dir, 'code'))
import torch
import pikan_v10_lib as V
import pikan_v19_lib as W
cfg = json.load(open(os.path.join(run_dir, 'code', 'config.json')))
V.load_setup(os.path.join(run_dir, 'setup.npz'))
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
        r = W.run_job19(j, cfg, run_dir, device, log=lambda m: log(m))
        log(f'DONE  {key}: D err {r["D_err"]:.3e} | rho net {r["rho_net_final"]:.2f} fwd {r["rho_fwd_final"]:.2f} | {time.time()-t0:.0f}s')
        n_run += 1
    except Exception:
        tb = traceback.format_exc(); log(f'FAILED {key}\n{tb}')
        with open(os.path.join(run_dir, 'results', key + '.err'), 'w') as fh: fh.write(tb)
    if device.type == 'cuda': torch.cuda.empty_cache()
log(f'worker finished ({n_run} jobs)')
'''
