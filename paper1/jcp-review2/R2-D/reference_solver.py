import numpy as np
from scipy.linalg import solve_banded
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
def solve_var(N, Dfun, cx, cy, times, dt_override=None):
    """Douglas-ADI Crank-Nicolson for div(D grad u) + AB2 central advection; zero Dirichlet BC.
    Dfun(X, Y) -> nodal D (array or scalar). Returns x-grid and {t: U} with rows = y, cols = x."""
    dx, dt = L / N, DT0 * NX0 / N if dt_override is None else dt_override
    assert all(abs(round(t/dt)*dt-t) < 1e-12 for t in times), "unaligned output time"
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


