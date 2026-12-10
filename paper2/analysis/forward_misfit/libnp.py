"""PIKAN v10 library (v9 + hybrid/Fourier-feature models, all-alpha snapshots, alpha-rule analysis) — harder diffusivity fields, fair (equal-time) networks, tuned adjoint classical inversion.
Written into RUN_DIR/code by the notebook; imported by the notebook and by the worker processes."""
import os, json, time, math, copy
import numpy as np
from scipy.linalg import solve_banded
from scipy.interpolate import RegularGridInterpolator


# ── problem ─────────────────────────────────────────────────────────────────────────────
L, T = 2.0, 1.0
CX, CY = 1.0, 1.0                     # known advection
A_X, A_Y = 1.0, 1.0                   # IC shape (as in v6-v8)
DT0, NX0 = 2e-3, 80                   # solver time step at N = 80 (dt ~ 1/N)
N_SENSORS = 100
OBS_T = np.round(0.05 + 0.1 * np.arange(10), 3)
EVAL_T = np.round(np.linspace(0, T, 21), 3)
xe = np.linspace(0, L, 81); XE, YE = np.meshgrid(xe, xe, indexing='xy')
INNER = (XE > 0.2) & (XE < 1.8) & (YE > 0.2) & (YE < 1.8)
_rs = np.random.default_rng(0)                          # identical sensors to v8
SX, SY = _rs.uniform(0.05, 1.95, N_SENSORS), _rs.uniform(0.05, 1.95, N_SENSORS)

def u0_np(x, y):    return np.exp(A_X * (x - L) + A_Y * (y - L)) * np.sin(np.pi * x / L) * np.sin(np.pi * y / L)
def u0_torch(x, y): return torch.exp(A_X * (x - L) + A_Y * (y - L)) * torch.sin(np.pi * x / L) * torch.sin(np.pi * y / L)

def _g(x, y, x0, y0, s): return np.exp(-((x - x0)**2 + (y - y0)**2) / (2 * s**2))
def _F4(x, y, th=np.deg2rad(35.0), s1=0.55, s2=0.14):
    xr = (x - 1) * np.cos(th) + (y - 1) * np.sin(th); yr = -(x - 1) * np.sin(th) + (y - 1) * np.cos(th)
    return 0.3 + 0.4 * np.exp(-(xr**2 / (2 * s1**2) + yr**2 / (2 * s2**2)))
FIELDS = {
    'F1': lambda x, y: 0.3 + 0.4 * _g(x, y, 1.2, 0.9, 0.35),
    'F2': lambda x, y: 0.3 + 0.35 * _g(x, y, 0.7, 1.3, 0.25) + 0.3 * _g(x, y, 1.35, 0.65, 0.2),
    'F3': lambda x, y: 0.3 + 0.35 / (1 + np.exp(-(x + 0.6 * y - 1.6) / 0.04)),
    'F4': _F4,
}
FIELD_DESC = {
    'F1': 'single Gaussian (v8 field): 0.3 + 0.4 G((1.2,0.9), 0.35)',
    'F2': 'two anomalies: 0.3 + 0.35 G((0.7,1.3), 0.25) + 0.3 G((1.35,0.65), 0.2)',
    'F3': 'sharp interface: 0.3 + 0.35 / (1 + exp(-(x + 0.6y - 1.6)/0.04))',
    'F4': 'anisotropic: 0.3 + 0.4 x rotated Gaussian, centre (1,1), 35 deg, sigma 0.55 x 0.14',
}
FIELD_NAMES = list(FIELDS)

def rel(a, b): return float(np.linalg.norm((np.asarray(a) - np.asarray(b)).ravel()) / np.linalg.norm(np.asarray(b).ravel()))

# ── second-order reference solver (numpy; identical to v8) ──────────────────────────────
def solve_var(N, Dfun, cx, cy, times):
    """Douglas-ADI Crank-Nicolson for div(D grad u) + AB2 central advection; zero Dirichlet BC.
    Dfun(X, Y) -> nodal D (array or scalar). Returns x-grid and {t: U} with rows = y, cols = x."""
    dx, dt = L / N, DT0 * NX0 / N
    x = np.linspace(0, L, N + 1); X, Y = np.meshgrid(x, x, indexing='xy')
    U = u0_np(X, Y); U[0, :] = U[-1, :] = U[:, 0] = U[:, -1] = 0.0
    Dn = np.broadcast_to(np.asarray(Dfun(X, Y), float), X.shape)
    Dxf, Dyf = 0.5 * (Dn[:, 1:] + Dn[:, :-1]), 0.5 * (Dn[1:, :] + Dn[:-1, :])
    m, k = N - 1, 0.5 * dt / dx**2
    def banded(wm, wp):
        ab = np.zeros((3, m * m)); ab[1] = (1 + k * (wm + wp)).ravel()
        up = (-k * wp).ravel().copy(); up[m - 1::m] = 0; ab[0, 1:] = up[:-1]
        lo = (-k * wm).ravel().copy(); lo[0::m] = 0; ab[2, :-1] = lo[1:]
        return ab
    abx = banded(Dxf[1:-1, :-1], Dxf[1:-1, 1:])
    aby = banded(Dyf[:-1, 1:-1].T, Dyf[1:, 1:-1].T)
    def Lop(U):
        return (Dxf[1:-1, 1:] * (U[1:-1, 2:] - U[1:-1, 1:-1]) - Dxf[1:-1, :-1] * (U[1:-1, 1:-1] - U[1:-1, :-2])
              + Dyf[1:, 1:-1] * (U[2:, 1:-1] - U[1:-1, 1:-1]) - Dyf[:-1, 1:-1] * (U[1:-1, 1:-1] - U[:-2, 1:-1])) / dx**2
    def adv(U):
        return (cx * (U[1:-1, 2:] - U[1:-1, :-2]) + cy * (U[2:, 1:-1] - U[:-2, 1:-1])) / (2 * dx)
    want = {int(round(t / dt)): t for t in times}; out = {}; A_prev = None
    if 0 in want: out[want[0]] = U.copy()
    for s in range(1, max(want) + 1):
        A = adv(U); A_eff = A if A_prev is None else 1.5 * A - 0.5 * A_prev
        Fr = dt * (Lop(U) - A_eff)
        W = solve_banded((1, 1), abx, Fr.ravel()).reshape(m, m)
        U[1:-1, 1:-1] += solve_banded((1, 1), aby, W.T.ravel()).reshape(m, m).T
        A_prev = A
        if s in want: out[want[s]] = U.copy()
    return x, out

def build_setup(path, n_ref, log=print):
    """Reference data for every field (solver N = n_ref), saved to setup.npz."""
    times = sorted(set(EVAL_T.tolist()) | set(OBS_T.tolist()))
    data, sub = {}, n_ref // 80
    for f in FIELD_NAMES:
        t0 = time.time()
        xr, ref = solve_var(n_ref, FIELDS[f], CX, CY, times)
        data[f'clean_{f}'] = np.stack([RegularGridInterpolator((xr, xr), ref[t], method='cubic')(np.c_[SY, SX]) for t in OBS_T])
        data[f'utrue_{f}'] = np.stack([ref[t][::sub, ::sub] for t in EVAL_T])
        data[f'Dtrue_{f}'] = FIELDS[f](XE, YE)
        xc, rc = solve_var(n_ref // 2, FIELDS[f], CX, CY, (0.5, 1.0))
        chk = [rel(rc[t], ref[t][::2, ::2]) for t in (0.5, 1.0)]
        data[f'refchk_{f}'] = np.array(chk)
        log(f'  {f}: reference N={n_ref} in {time.time()-t0:.0f}s | difference to N={n_ref//2}: '
            f'{chk[0]:.1e} (t=0.5), {chk[1]:.1e} (t=1)  -> reference error ~{chk[1]/3:.0e}')
    np.savez(path + '.tmp.npz', n_ref=n_ref, **data); os.replace(path + '.tmp.npz', path)

SETUP = {}
def load_setup(path):
    z = np.load(path); SETUP.clear(); SETUP.update({k: z[k] for k in z.files})

def observations(field, noise, seed, nsens=N_SENSORS):
    """Noisy data (10 times x first nsens sensors, time-major). Same (seed, field, noise, nsens) -> same realisation
    for every method."""
    c = SETUP[f'clean_{field}'][:, :nsens].ravel()
    rms = float(np.sqrt(np.mean(c**2)))
    rng = np.random.default_rng([seed, FIELD_NAMES.index(field), int(round(noise * 1e4)), nsens])
    d = c + noise * rms * rng.standard_normal(c.size)
    ox, oy, ot = np.tile(SX[:nsens], len(OBS_T)), np.tile(SY[:nsens], len(OBS_T)), np.repeat(OBS_T, nsens)
    return d, rms, (ox, oy, ot)

def d_errors(Dg, field):
    Dt = SETUP[f'Dtrue_{field}']
    return dict(D_err=rel(Dg, Dt), D_err_inner=rel(Dg[INNER], Dt[INNER]))

def u_err_solver(Dg, field):
    """u error of a nodal 81x81 D field, forward-solved at N = 80, against the reference."""
    x, out = solve_var(80, lambda X, Y: Dg, CX, CY, EVAL_T)
    return rel(np.stack([out[t] for t in EVAL_T]), SETUP[f'utrue_{field}'])

# ── classical baseline: differentiable ADI (torch, float64) + adjoint gradients + L-BFGS ─
