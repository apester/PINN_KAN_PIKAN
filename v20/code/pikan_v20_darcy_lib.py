"""PIKAN v20 -- steady Darcy flow (paper 2, Sections 3.2 and 5.6).

-div(k grad p_j) = 0 on (0,2)^2, j = 1, 2. Experiment 1: p = 1 on x = 0, p = 0 on x = 2, no flow on y = 0, 2;
experiment 2: x and y exchanged. Data: 100 noisy pressures per experiment (noise eta * rms(p_j)) and the two outflow
rates Q_j with 1 % noise, exactly the observations of paper2/analysis/darcy/data.py (reference grid 320, cubic
interpolation, random stream id 7). Weighted misfit Phi (paper eq. darcymisfit), rho = Phi / N_d, N_d = 202.

Model: one state network with two outputs (p_1, p_2), inputs (x, y) normalised to [-1, 1]; Dirichlet conditions exact,
p_1 = (1 - x)/2 + (1 - x^2) n_1(x, y), p_2 = (1 - y)/2 + (1 - y^2) n_2(x, y); Neumann conditions as a loss term.
Coefficient network for log k: k = 0.5 exp(dnet(x, y)), as D in the v10/v19 libraries.
PDE residual in divided form r_j = Delta p_j + grad(log k) . grad p_j (= -div(k grad p_j)/k): it does not change when k is
multiplied by a constant, so the scale of k is fixed by the flow rates alone, as in the identifiability argument.
Q_j = -int_{out} k d_n p_j ds by 64-point Gauss-Legendre quadrature on the outflow side.

Methods, with the u-network of KANu16-MLPD (KAN [2,32,32,32,2], grid 16) and the MLP for log k:
  base  'KANu16-MLPk'      gradient-norm balancing of the data weight (v17 protocol)
  +L    data weight steered by the discrepancy controller
  +U    H1 penalty on both pressures, weight steered by the controller
  +2S   +U for the first part, then p frozen, fresh log-k network fitted to the equation error with an H1 penalty;
        the constant of log k from the flow rates by least squares; alpha by the discrepancy principle on forward solves
  +LD   +L plus a fixed H1 penalty on log k
"""
import os, sys, json, time, math, copy
from functools import lru_cache
import numpy as np
import torch
import torch.nn as nn
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pikan_v10_lib as V                    # KAN, MLP (unchanged v17 library)
import darcy as DA                           # finite-volume solver and sensors (paper 2, Section 3.2)

BASE = 'KANu16-MLPk'
MODES = ('', 'L', 'U', '2S', 'LD')
L = DA.L
ND = 202
N_FWD = 80                                   # forward solver of the two-stage method and of rho_fwd
FN = ['F1', 'F2', 'F3', 'F4']
xe = np.linspace(0, L, 81); XE, YE = np.meshgrid(xe, xe, indexing='xy')
INNER = (XE > 0.2) & (XE < 1.8) & (YE > 0.2) & (YE < 1.8)
DEFAULTS = dict(lr=1e-3, lr_min_factor=0.01, warmup=500, coll_bs=8192, bc_bs=1024, ema_decay=0.999, clip=1.0,
                balance_every=100, balance_alpha=0.9, eval_every=500, print_every=2500, ckpt_every=2500,
                max_wall_s=21600,
                tau=1.0, ctrl_every=50, ctrl_factor=1.3, rho_ema=0.98,
                lam_min=1e-6, lam_max=1e2, u_alpha0=1e-6, u_min=1e-8, u_max=1e3,
                ld_alpha=1.3e-4, reg_bs=4096,
                s2_alphas=[10.0 ** (-k) for k in range(1, 9)], s2_lr=1e-3, s2_split=0.5)

def mode_of(kind):
    b, _, m = kind.partition('+')
    if b != BASE or m not in MODES: raise ValueError(f'unknown v20 method {kind!r}')
    return m

# ── data ────────────────────────────────────────────────────────────────────────────────
@lru_cache(maxsize=None)
def reference(field):
    return {e: DA.solve(DA.FIELDS[field], 320, e) for e in (1, 2)}

@lru_cache(maxsize=None)
def observations(field, noise, seed):
    """Identical to paper2/analysis/darcy/data.py."""
    ref = reference(field)
    rng = np.random.default_rng([seed, FN.index(field), int(round(noise * 1e4)), 100, 7])
    d, sp_, Qt, sq = [], [], [], []
    for e in (1, 2):
        xc, P, Q, _ = ref[e]; c = DA.at(xc, P, DA.SX, DA.SY); s = noise * np.sqrt(np.mean(c ** 2))
        d.append(c + s * rng.standard_normal(c.size)); sp_.append(s)
        Qt.append(Q * (1 + 0.01 * rng.standard_normal())); sq.append(0.01 * abs(Q))
    return np.array(d), np.array(sp_), np.array(Qt), np.array(sq)

def k_true_grid(field): return DA.FIELDS[field](XE, YE)

def k_errors(Kg, field):
    Kt = k_true_grid(field)
    return dict(D_err=V.rel(Kg, Kt), D_err_inner=V.rel(Kg[INNER], Kt[INNER]))

def forward_rho(kfun_cells, field, noise, seed, N=N_FWD):
    """rho = Phi/N_d of the finite-volume solution for k given at the N x N cell centres (K[j, i]: y index j)."""
    d, sp_, Qt, sq = observations(field, noise, seed); phi = 0.0
    for j, e in enumerate((1, 2)):
        xc, P, Q, _ = DA.solve(lambda X, Y: kfun_cells, N, e)
        phi += np.sum((DA.at(xc, P, DA.SX, DA.SY) - d[j]) ** 2) / sp_[j] ** 2 + (Q - Qt[j]) ** 2 / sq[j] ** 2
    return float(phi / ND)

# ── model ───────────────────────────────────────────────────────────────────────────────
S_ = 2.0 / L                                   # d(normalised)/d(physical)

def _kan_p16():
    """KAN [2,32,32,32,2] with grid 16, initialised by exact grid extension of the grid-8 network (as V._kan_u_fine)."""
    g8 = V.KAN([2, 32, 32, 32, 2], grid_size=8, spline_order=3, smooth=False, norm='tanh')
    rng = torch.get_rng_state()
    g16 = V.KAN([2, 32, 32, 32, 2], grid_size=16, spline_order=3, smooth=False, norm='tanh')
    torch.set_rng_state(rng)
    xs = torch.linspace(-1, 1, 801).unsqueeze(1)
    with torch.no_grad():
        for l8, l16 in zip(g8.layers, g16.layers):
            B8, B16 = l8._basis(xs)[:, 0, :], l16._basis(xs)[:, 0, :]
            Y = B8 @ l8.coeff.reshape(-1, B8.shape[1]).T
            C = torch.linalg.lstsq(B16, Y).solution.T
            l16.coeff.copy_(C.reshape(l8.in_dim, l8.out_dim, -1)); l16.res_w.copy_(l8.res_w)
    return g16

class DarcyModel(nn.Module):
    def __init__(self, pnet, dnet):
        super().__init__(); self.unet, self.dnet = pnet, dnet          # 'unet' so that the v19 naming carries over
    def forward(self, XY):
        xn, yn = XY[:, 0:1], XY[:, 1:2]; n = self.unet(XY)
        return torch.cat([(1 - xn) / 2 + (1 - xn ** 2) * n[:, 0:1], (1 - yn) / 2 + (1 - yn ** 2) * n[:, 1:2]], 1)
    def D_of(self, XY): return 0.5 * torch.exp(self.dnet(XY))

def make_model(device):
    return DarcyModel(_kan_p16(), V._mlp_d()).to(device)

def grads(model, XY, second=True):
    """p (n,2), grad p in physical units (n,2,2: [point, experiment, x/y]), Laplacian (n,2)."""
    XY = XY.clone().requires_grad_(True); p = model(XY)
    G, Lap = [], []
    for j in range(2):
        g = torch.autograd.grad(p[:, j:j + 1], XY, torch.ones_like(p[:, :1]), create_graph=True)[0]
        G.append(g * S_)
        if second:
            gxx = torch.autograd.grad(g[:, 0:1], XY, torch.ones_like(p[:, :1]), create_graph=True)[0][:, 0:1]
            gyy = torch.autograd.grad(g[:, 1:2], XY, torch.ones_like(p[:, :1]), create_graph=True)[0][:, 1:2]
            Lap.append((gxx + gyy) * S_ ** 2)
    return XY, p, torch.stack(G, 1), (torch.cat(Lap, 1) if second else None)

def residual(model, XY):
    """r_j = Delta p_j + grad(log k) . grad p_j; also returns grad p (physical units) for the state penalty."""
    XY, p, G, Lap = grads(model, XY)
    q = model.dnet(XY)                                               # log k - log 0.5
    gq = torch.autograd.grad(q, XY, torch.ones_like(q), create_graph=True)[0] * S_
    r = Lap + (G * gq.unsqueeze(1)).sum(2)
    return r, G

GL_X, GL_W = np.polynomial.legendre.leggauss(64)

def neumann_loss(model, n, device):
    """mean (d_n p)^2: p_1 on y = 0, 2 and p_2 on x = 0, 2."""
    t = torch.rand(n, 1, device=device) * 2 - 1; s = torch.where(torch.rand(n, 1, device=device) < 0.5, -1.0, 1.0)
    _, _, G1, _ = grads(model, torch.cat([t, s], 1), second=False)
    _, _, G2, _ = grads(model, torch.cat([s, t], 1), second=False)
    return (G1[:, 0, 1] ** 2).mean() + (G2[:, 1, 0] ** 2).mean()

class Flow:
    """Outflow rates Q_1 (through x = 2) and Q_2 (through y = 2) by Gauss-Legendre quadrature, ds = (L/2) dt."""
    def __init__(self, device):
        t = torch.tensor(GL_X, dtype=torch.float32, device=device).unsqueeze(1)
        self.w = torch.tensor(GL_W * L / 2, dtype=torch.float32, device=device)
        self.X1 = torch.cat([torch.ones_like(t), t], 1); self.X2 = torch.cat([t, torch.ones_like(t)], 1)
    def __call__(self, model, kscale=None):
        _, _, G1, _ = grads(model, self.X1, second=False); _, _, G2, _ = grads(model, self.X2, second=False)
        k1, k2 = model.D_of(self.X1)[:, 0], model.D_of(self.X2)[:, 0]
        return torch.stack([-(self.w * k1 * G1[:, 0, 0]).sum(), -(self.w * k2 * G2[:, 1, 1]).sum()])

def h1_logk(model, n, device):
    XY = (torch.rand(n, 2, device=device) * 2 - 1).requires_grad_(True)
    q = model.dnet(XY); g = torch.autograd.grad(q, XY, torch.ones_like(q), create_graph=True)[0]
    return (g ** 2).sum(1).mean()

# ── trainer ─────────────────────────────────────────────────────────────────────────────
class Trainer20:
    def __init__(self, kind, field, noise, seed, steps, cfg, device, steps1=None):
        cfg = {**DEFAULTS, **cfg}
        self.kind, self.mode, self.field, self.noise, self.seed = kind, mode_of(kind), field, noise, seed
        self.cfg, self.dev, self.steps = cfg, device, steps
        torch.manual_seed(seed); np.random.seed(seed)
        self.model = make_model(device)
        d, sp_, Qt, sq = observations(field, noise, seed)
        xn, yn = 2 * DA.SX / L - 1, 2 * DA.SY / L - 1
        self.X_obs = torch.tensor(np.stack([xn, yn], 1), dtype=torch.float32, device=device)
        self.d_obs = torch.tensor(d.T, dtype=torch.float32, device=device)          # (100, 2)
        self.s_p = torch.tensor(sp_, dtype=torch.float32, device=device)
        self.Qt = torch.tensor(Qt, dtype=torch.float32, device=device); self.s_Q = torch.tensor(sq, dtype=torch.float32, device=device)
        self.rms2 = torch.tensor((sp_ / noise) ** 2, dtype=torch.float32, device=device)   # rms(p_j)^2
        self.flow = Flow(device)
        self.net_params = list(self.model.parameters())
        self.opt = torch.optim.Adam(self.net_params, lr=cfg['lr'])
        wu, lmin = cfg['warmup'], cfg['lr_min_factor']
        def lr_factor(s):
            if s < wu: return (s + 1) / wu
            p = min(1.0, (s - wu) / max(1, steps - wu))
            return lmin + (1 - lmin) * 0.5 * (1 + math.cos(math.pi * p))
        self.sched = torch.optim.lr_scheduler.LambdaLR(self.opt, lr_factor)
        self.ema = copy.deepcopy(self.model)
        for p in self.ema.parameters(): p.requires_grad_(False)
        self.ema_params = list(self.ema.parameters())
        self.lam, self.step_i, self.hist = 1.0, 0, []
        self.rho_ema, self.alpha_u, self.stage, self.kscale = None, cfg['u_alpha0'], 1, 1.0
        self.steps1 = steps if self.mode != '2S' else (steps1 if steps1 is not None else int(cfg['s2_split'] * steps))
        self.sweep, self.seg_states = [], []
        xg, yg = 2 * XE.ravel() / L - 1, 2 * YE.ravel() / L - 1
        self.XY_grid = torch.tensor(np.stack([xg, yg], 1), dtype=torch.float32, device=device)
        hc = L / N_FWD; xc = (np.arange(N_FWD) + 0.5) * hc; XC, YC = np.meshgrid(xc, xc, indexing='xy')
        self.XY_cells = torch.tensor(np.stack([2 * XC.ravel() / L - 1, 2 * YC.ravel() / L - 1], 1), dtype=torch.float32, device=device)

    def phi(self, model, kscale=1.0):
        """weighted misfit Phi (paper eq. darcymisfit) of the network state and coefficient."""
        rp = ((model(self.X_obs) - self.d_obs) / self.s_p) ** 2
        rq = ((kscale * self.flow(model) - self.Qt) / self.s_Q) ** 2
        return rp.sum() + rq.sum()

    def sample(self, n): return torch.rand(n, 2, device=self.dev) * 2 - 1

    def step(self):
        if self.mode == '2S' and self.step_i >= self.steps1: return self.step_stage2()
        cfg = self.cfg; self.step_i += 1; s = self.step_i
        r, G = residual(self.model, self.sample(cfg['coll_bs']))
        l_pde = (r ** 2).mean() + neumann_loss(self.model, cfg['bc_bs'], self.dev)
        l_data = self.phi(self.model) / ND                                   # = rho
        rho = l_data.item()
        self.rho_ema = rho if self.rho_ema is None else cfg['rho_ema'] * self.rho_ema + (1 - cfg['rho_ema']) * rho
        ctrl = s % cfg['ctrl_every'] == 0 and s > cfg['warmup']; under = self.rho_ema < cfg['tau']; f = cfg['ctrl_factor']
        if self.mode in ('L', 'LD') and s > cfg['warmup']:
            if ctrl: self.lam = min(max(self.lam * (1 / f if under else f), cfg['lam_min']), cfg['lam_max'])
        elif self.mode not in ('L', 'LD') and (s - 1) % cfg['balance_every'] == 0:
            gp = torch.autograd.grad(l_pde, self.net_params, retain_graph=True, allow_unused=True)
            gd = torch.autograd.grad(l_data, self.net_params, retain_graph=True, allow_unused=True)
            npde = torch.sqrt(sum((x ** 2).sum() for x in gp if x is not None)).item()
            ndat = torch.sqrt(sum((x ** 2).sum() for x in gd if x is not None)).item() + 1e-12
            self.lam = cfg['balance_alpha'] * self.lam + (1 - cfg['balance_alpha']) * min(max(npde / ndat, 1e-2), 1e6)
        reg = 0.0
        if self.mode in ('U', '2S'):
            if ctrl: self.alpha_u = min(max(self.alpha_u * (f if under else 1 / f), cfg['u_min']), cfg['u_max'])
            reg = self.alpha_u * ((G / S_) ** 2).sum(2).div(self.rms2).sum(1).mean()   # normalised coordinates / rms^2
        elif self.mode == 'LD':
            reg = cfg['ld_alpha'] * h1_logk(self.model, cfg['reg_bs'], self.dev)
        loss = l_pde + self.lam * (l_data + reg)
        if not torch.isfinite(loss):
            self.model.load_state_dict(self.ema.state_dict()); return None
        self.opt.zero_grad(set_to_none=True); loss.backward()
        nn.utils.clip_grad_norm_(self.net_params, cfg['clip']); self.opt.step(); self.sched.step()
        with torch.no_grad():
            dcy = min(cfg['ema_decay'], (1 + s) / (10 + s)); torch._foreach_lerp_(self.ema_params, self.net_params, 1 - dcy)
        if self.mode == '2S' and self.step_i == self.steps1: self.enter_stage2()
        return l_pde, l_data

    # ── stage 2 ──────────────────────────────────────────────────────────────────────────
    def enter_stage2(self):
        cfg = self.cfg
        pnet = copy.deepcopy(self.ema.unet)
        for p in pnet.parameters(): p.requires_grad_(False)
        torch.manual_seed(10_000 + self.seed)
        self.model, self.stage = DarcyModel(pnet, V._mlp_d()).to(self.dev), 2
        self.net_params = list(self.model.dnet.parameters())
        self.opt = torch.optim.Adam(self.net_params, lr=cfg['s2_lr'])
        self.sched = torch.optim.lr_scheduler.LambdaLR(self.opt, lambda s: 1.0)
        self.ema = copy.deepcopy(self.model)
        for p in self.ema.parameters(): p.requires_grad_(False)
        self.ema_params = list(self.ema.dnet.parameters())
        self.seg_len = max(1, (self.steps - self.steps1) // len(cfg['s2_alphas']))

    def fit_scale(self, model):
        """least-squares constant c for k -> c k from the two flow rates (the equation error does not see it)."""
        Q = self.flow(model).detach(); w = 1 / self.s_Q ** 2
        return float((w * Q * self.Qt).sum() / (w * Q * Q).sum())

    def step_stage2(self):
        cfg = self.cfg; self.step_i += 1; s = self.step_i
        k = min((s - 1 - self.steps1) // self.seg_len, len(cfg['s2_alphas']) - 1); alpha = cfg['s2_alphas'][k]
        r, _ = residual(self.model, self.sample(cfg['coll_bs']))
        l_pde = (r ** 2).mean()
        loss = l_pde + alpha * h1_logk(self.model, cfg['reg_bs'], self.dev)
        if not torch.isfinite(loss):
            self.model.dnet.load_state_dict(self.ema.dnet.state_dict()); return None
        self.opt.zero_grad(set_to_none=True); loss.backward()
        nn.utils.clip_grad_norm_(self.net_params, cfg['clip']); self.opt.step(); self.sched.step()
        with torch.no_grad():
            dcy = min(cfg['ema_decay'], (1 + s - self.steps1) / (10 + s - self.steps1))
            torch._foreach_lerp_(self.ema_params, self.net_params, 1 - dcy)
        if ((s - self.steps1) % self.seg_len == 0 or s == self.steps) and len(self.sweep) < len(cfg['s2_alphas']):
            self.kscale = self.fit_scale(self.ema)
            ev, _ = self.evaluate(with_fwd=True)
            self.sweep.append(dict(alpha=alpha, step=s, kscale=self.kscale, **ev))
            self.seg_states.append((copy.deepcopy(self.ema.dnet.state_dict()), self.kscale))
        with torch.no_grad():
            l_data = ((self.model(self.X_obs) - self.d_obs) / self.s_p).pow(2).sum() / ND
        return l_pde, l_data

    def finish(self):
        if self.mode != '2S' or not self.sweep: return None
        ok = [i for i, x in enumerate(self.sweep) if x['rho_fwd'] <= self.cfg['tau']]
        i = ok[0] if ok else int(np.argmin([x['rho_fwd'] for x in self.sweep]))
        self.ema.dnet.load_state_dict(self.seg_states[i][0]); self.kscale = self.seg_states[i][1]
        return i

    # ── evaluation and checkpoints ───────────────────────────────────────────────────────
    def evaluate(self, model=None, with_fwd=False):
        model = model or self.ema; model.eval()
        with torch.no_grad():
            Kg = self.kscale * model.D_of(self.XY_grid).cpu().numpy().reshape(81, 81).astype(float)
        out = k_errors(Kg, self.field)
        with torch.enable_grad():
            out['rho_net'] = self.phi(model, self.kscale).item() / ND
        if with_fwd:
            with torch.no_grad():
                Kc = self.kscale * model.D_of(self.XY_cells).cpu().numpy().reshape(N_FWD, N_FWD).astype(float)
            out['rho_fwd'] = forward_rho(Kc, self.field, self.noise, self.seed)
        model.train()
        return out, Kg

    def state(self, elapsed):
        return dict(model=self.model.state_dict(), ema=self.ema.state_dict(), opt=self.opt.state_dict(),
                    sched=self.sched.state_dict(), lam=self.lam, hist=self.hist, step=self.step_i, elapsed=elapsed,
                    v20=dict(rho_ema=self.rho_ema, alpha_u=self.alpha_u, stage=self.stage, kscale=self.kscale,
                             sweep=self.sweep, seg_states=self.seg_states))
    def load(self, ck):
        x = ck['v20']
        if x['stage'] == 2: self.enter_stage2()
        self.model.load_state_dict(ck['model']); self.ema.load_state_dict(ck['ema']); self.opt.load_state_dict(ck['opt'])
        self.sched.load_state_dict(ck['sched']); self.lam, self.hist, self.step_i = ck['lam'], ck['hist'], ck['step']
        self.rho_ema, self.alpha_u, self.kscale, self.sweep, self.seg_states = x['rho_ema'], x['alpha_u'], x['kscale'], x['sweep'], x['seg_states']
        return ck['elapsed']

def measure_step_time(kind, cfg, device, warm=20, timed=60, stage=1):
    tr = Trainer20(kind, 'F3', 0.1, 0, 10 ** 6, cfg, device, steps1=10 ** 6 if stage == 1 else 1)
    if stage == 2: tr.step(); tr.step()
    sync = (lambda: torch.cuda.synchronize()) if device.type == 'cuda' else (lambda: None)
    for _ in range(warm): tr.step()
    sync(); t0 = time.time()
    for _ in range(timed): tr.step()
    sync(); dt = (time.time() - t0) / timed
    del tr
    if device.type == 'cuda': torch.cuda.empty_cache()
    return dt

def train_net20(kind, field, noise, seed, steps, cfg, device, ckpt_path, steps1=None, log=print):
    tr = Trainer20(kind, field, noise, seed, steps, cfg, device, steps1=steps1); cfg = tr.cfg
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
            ev, _ = tr.evaluate()
            tr.hist.append(dict(step=s, t=time.time() - t_start, stage=tr.stage, l_pde=r[0].item(), rho=r[1].item(),
                                rho_ema=tr.rho_ema, lam=tr.lam, alpha_u=tr.alpha_u, **ev))
        if s % cfg['print_every'] == 0 and tr.hist:
            h = tr.hist[-1]
            log(f'    {kind} {s:6d}/{steps} st{tr.stage} | pde {h["l_pde"]:.2e} rho {h["rho"]:.2f} (ema {h["rho_ema"] or 0:.2f}) '
                f'lam {tr.lam:.1e} a_u {tr.alpha_u:.1e} | k err {h["D_err"]:.3e} | {time.time()-t_start:.0f}s')
        if s % cfg['ckpt_every'] == 0:
            torch.save(tr.state(time.time() - t_start), ckpt_path + '.tmp'); os.replace(ckpt_path + '.tmp', ckpt_path)
    chosen = tr.finish()
    total = time.time() - t_start
    ev, Kg = tr.evaluate(with_fwd=True)
    res = dict(method=kind, field=field, noise=noise, seed=seed, steps=tr.step_i, steps_planned=steps, steps1=tr.steps1,
               time_s=total, params=sum(p.numel() for p in tr.model.parameters()), hist=tr.hist,
               rho_net_final=ev['rho_net'], rho_fwd_final=ev['rho_fwd'], lam_final=tr.lam, alpha_u_final=tr.alpha_u,
               kscale=tr.kscale, sweep=tr.sweep, sweep_choice=chosen, **ev)
    return res, dict(K_grid=Kg)

def job_key(j): return f'{j["method"]}_{j["field"]}_n{j["noise"]}_seed{j["seed"]}'

def run_job20(j, cfg, run_dir, device, log=print):
    key = job_key(j)
    for sub in ('results', 'checkpoints'): os.makedirs(os.path.join(run_dir, sub), exist_ok=True)
    steps = cfg['steps'][j['method']]; steps1 = cfg.get('steps1', {}).get(j['method'])
    ck = os.path.join(run_dir, 'checkpoints', key + '_train.pt')
    res, grids = train_net20(j['method'], j['field'], j['noise'], j['seed'], steps, cfg, device, ck, steps1=steps1, log=log)
    if res['steps'] != steps:
        raise RuntimeError(f'{key} stopped at step {res["steps"]} of {steps}; checkpoint kept, rerun to resume')
    res['device'] = torch.cuda.get_device_name(0) if device.type == 'cuda' else 'cpu'
    np.savez(os.path.join(run_dir, 'results', key + '_grids.npz'), **grids)
    p = os.path.join(run_dir, 'results', key + '.json')
    with open(p + '.tmp', 'w') as fh: json.dump(res, fh, default=float)
    os.replace(p + '.tmp', p)
    try: os.remove(ck)
    except OSError: pass
    return res

def make_jobs(modes=('', 'L', 'U', '2S'), fields=('F3', 'F4'), seeds=tuple(range(7)), noises=(0.10, 0.01, 0.05)):
    return [dict(method=BASE + (f'+{m}' if m else ''), field=f, noise=nz, seed=s)
            for nz in noises for s in seeds for f in fields for m in modes]
