"""Classical Darcy baselines (paper 2, Section 5.6): log k per cell on a 40x40 FV grid,
H1 or smoothed-TV regularisation, L-BFGS-B with exact adjoint gradients,
alpha swept downwards (warm start), alpha chosen by the discrepancy principle Phi <= tau*N_d, tau = 1, N_d = 202.
Data: the noisy observations of data.py (reference grid 320, cubic interpolation, RNG stream id 7)."""
import sys, json, time
from pathlib import Path
import numpy as np, scipy.sparse as sp
from scipy.sparse.linalg import splu
from scipy.optimize import minimize
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from darcy import solve, at, FIELDS, SX, SY, L

N_INV = 40
ND = 202                                   # 2 x 100 pressures + 2 flow rates
TAU = 1.0
ALPHAS = 10.0 ** np.arange(3, -2.01, -0.25)   # 1e3 ... 1e-2, quarter decades
K_BOUNDS = (0.05, 5.0)
K0 = 0.45                                  # start: constant field

def observations(f, eta, seed, ref):       # identical to data.py
    FN = ['F1', 'F2', 'F3', 'F4']
    rng = np.random.default_rng([seed, FN.index(f), int(round(eta * 1e4)), 100, 7])
    d = []; s_ = []; Qt = []; sq = []
    for e in (1, 2):
        xc, P, Q, _ = ref[(f, e)]; c = at(xc, P, SX, SY); s = eta * np.sqrt(np.mean(c ** 2))
        d.append(c + s * rng.standard_normal(c.size)); s_.append(s)
        Qt.append(Q * (1 + 0.01 * rng.standard_normal())); sq.append(0.01 * abs(Q))
    return d, s_, Qt, sq

class Inv:
    def __init__(s, N):
        s.N = N; h = L / N; s.h = h; s.xc = (np.arange(N) + 0.5) * h; s.idx = np.arange(N * N).reshape(N, N)
        s.C = {}
        for e in (1, 2):                   # bilinear sensor interpolation; experiment 2 is solved transposed
            x, y = (SX, SY) if e == 1 else (SY, SX)
            fx = np.clip(x / h - 0.5, 0, N - 1 - 1e-12); fy = np.clip(y / h - 0.5, 0, N - 1 - 1e-12)
            i0 = np.floor(fx).astype(int); j0 = np.floor(fy).astype(int); ax = fx - i0; ay = fy - j0
            r = np.repeat(np.arange(len(x)), 4)
            c = np.stack([s.idx[j0, i0], s.idx[j0, i0 + 1], s.idx[j0 + 1, i0], s.idx[j0 + 1, i0 + 1]], 1).ravel()
            w = np.stack([(1 - ax) * (1 - ay), ax * (1 - ay), (1 - ax) * ay, ax * ay], 1).ravel()
            s.C[e] = sp.csr_matrix((w, (r, c)), shape=(len(x), N * N))
    def fwd(s, K):
        N = s.N; idx = s.idx; hm = lambda a, b: 2 * a * b / (a + b)
        Tx = hm(K[:, :-1], K[:, 1:]); Ty = hm(K[:-1, :], K[1:, :])
        diag = np.zeros((N, N)); diag[:, :-1] += Tx; diag[:, 1:] += Tx; diag[:-1, :] += Ty; diag[1:, :] += Ty
        TL = 2 * K[:, 0]; TR = 2 * K[:, -1]; diag[:, 0] += TL; diag[:, -1] += TR
        rows = np.concatenate([idx[:, :-1].ravel(), idx[:, 1:].ravel(), idx[:-1, :].ravel(), idx[1:, :].ravel(), idx.ravel()])
        cols = np.concatenate([idx[:, 1:].ravel(), idx[:, :-1].ravel(), idx[1:, :].ravel(), idx[:-1, :].ravel(), idx.ravel()])
        vals = np.concatenate([-Tx.ravel(), -Tx.ravel(), -Ty.ravel(), -Ty.ravel(), diag.ravel()])
        A = sp.csc_matrix((vals, (rows, cols)), shape=(N * N, N * N)); rhs = np.zeros(N * N); rhs[idx[:, 0]] = TL
        lu = splu(A); P = lu.solve(rhs).reshape(N, N); Q = float(np.sum(TR * P[:, -1]))
        return P, Q, lu
    def misfit(s, m, obs, grad=True):
        d, s_, Qt, sq = obs; N = s.N; K0_ = np.exp(m.reshape(N, N)); phi = 0.0; g = np.zeros((N, N))
        for j, e in enumerate((1, 2)):
            K = K0_ if e == 1 else K0_.T
            P, Q, lu = s.fwd(K); r = (s.C[e] @ P.ravel() - d[j]) / s_[j]; rq = (Q - Qt[j]) / sq[j]
            phi += r @ r + rq * rq
            if not grad: continue
            dP = (2 * (s.C[e].T @ r) / s_[j]).reshape(N, N); dP[:, -1] += 2 * rq / sq[j] * 2 * K[:, -1]
            lam = lu.solve(dP.ravel(), trans='T').reshape(N, N)
            gK = np.zeros((N, N)); gK[:, -1] += 2 * rq / sq[j] * 2 * P[:, -1]
            for horiz in (True, False):
                if horiz: Ka, Kb, pa, pb, la, lb = K[:, :-1], K[:, 1:], P[:, :-1], P[:, 1:], lam[:, :-1], lam[:, 1:]
                else:     Ka, Kb, pa, pb, la, lb = K[:-1, :], K[1:, :], P[:-1, :], P[1:, :], lam[:-1, :], lam[1:, :]
                w = (pa - pb) * (la - lb); da = 2 * Kb ** 2 / (Ka + Kb) ** 2; db = 2 * Ka ** 2 / (Ka + Kb) ** 2
                if horiz: gK[:, :-1] -= w * da; gK[:, 1:] -= w * db
                else:     gK[:-1, :] -= w * da; gK[1:, :] -= w * db
            gK[:, 0] -= 2 * (P[:, 0] - 1) * lam[:, 0]; gK[:, -1] -= 2 * P[:, -1] * lam[:, -1]
            g += gK if e == 1 else gK.T
        return phi, (g * K0_).ravel()
    def H1(s, m):
        M = m.reshape(s.N, s.N); gx = np.diff(M, axis=1) / s.h; gy = np.diff(M, axis=0) / s.h
        R = s.h ** 2 * (np.sum(gx ** 2) + np.sum(gy ** 2)); G = np.zeros_like(M); c = 2 * s.h
        G[:, :-1] -= c * gx; G[:, 1:] += c * gx; G[:-1, :] -= c * gy; G[1:, :] += c * gy
        return R, G.ravel()
    def TV(s, m, eps=1e-2):
        M = m.reshape(s.N, s.N); gx = np.diff(M, axis=1)[:-1, :] / s.h; gy = np.diff(M, axis=0)[:, :-1] / s.h
        n = np.sqrt(gx ** 2 + gy ** 2 + eps ** 2); R = s.h ** 2 * np.sum(n); G = np.zeros_like(M)
        ux = s.h * gx / n; uy = s.h * gy / n
        G[:-1, :-1] -= ux + uy; G[:-1, 1:] += ux; G[1:, :-1] += uy
        return R, G.ravel()

def sweep(I, obs, reg, kt, maxiter=400, stop_rho=0.5):
    """alpha from large to small with warm start; stops once rho < stop_rho (far past the discrepancy level)."""
    m = np.full(I.N * I.N, np.log(K0)); rows = []; fields = []
    lb = [(np.log(K_BOUNDS[0]), np.log(K_BOUNDS[1]))] * m.size
    for a in ALPHAS:
        fun = lambda m: (lambda p, r: (p[0] + a * r[0], p[1] + a * r[1]))(I.misfit(m, obs), reg(m))
        res = minimize(fun, m, jac=True, method='L-BFGS-B', bounds=lb,
                       options=dict(maxiter=maxiter, maxcor=20, ftol=1e-12, gtol=1e-8))
        m = res.x; phi = I.misfit(m, obs, False)[0]; K = np.exp(m)
        rows.append(dict(alpha=float(a), phi=float(phi), rho=float(phi / ND),
                         err=float(np.linalg.norm(K - kt) / np.linalg.norm(kt)), nit=int(res.nit)))
        fields.append(m.copy())
        if phi / ND < stop_rho: break
    ok = [i for i, r in enumerate(rows) if r['rho'] <= TAU]
    i_dp = ok[0] if ok else int(np.argmin([r['rho'] for r in rows]))
    i_or = int(np.argmin([r['err'] for r in rows]))
    return rows, i_dp, i_or, fields

def run_one(args):
    f, eta, seed, regname, out = args
    t = time.time()
    ref = {(f, e): solve(FIELDS[f], 320, e) for e in (1, 2)}
    I = Inv(N_INV); X, Y = np.meshgrid(I.xc, I.xc); kt = FIELDS[f](X, Y).ravel()
    obs = observations(f, eta, seed, ref)
    rows, i_dp, i_or, fields = sweep(I, obs, getattr(I, regname), kt)
    r = dict(field=f, noise=eta, seed=seed, reg=regname, N=N_INV, path=rows, i_dp=i_dp, i_oracle=i_or,
             err_dp=rows[i_dp]['err'], rho_dp=rows[i_dp]['rho'], alpha_dp=rows[i_dp]['alpha'],
             err_oracle=rows[i_or]['err'], dp_hit=rows[i_dp]['rho'] <= TAU, seconds=time.time() - t)
    Path(out).mkdir(parents=True, exist_ok=True)
    key = f'{regname}_{f}_n{eta}_seed{seed}'
    (Path(out) / f'{key}.json').write_text(json.dumps(r))
    np.save(Path(out) / f'{key}_logk_dp.npy', fields[i_dp])
    return key, r['err_dp'], r['rho_dp'], r['seconds']
