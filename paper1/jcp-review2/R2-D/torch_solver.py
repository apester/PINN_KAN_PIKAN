import torch
import torch.nn.functional as F
from reference_solver import *
class TorchADI:
    """Same discretisation as solve_var (N x N grid), written in torch so that autograd gives the exact
    discrete adjoint gradient of the data misfit with respect to the nodal log D field."""
    def __init__(self, N, sx, sy, times, device, dtype=torch.float64, dt_override=None):
        self.N, self.dev, self.dt_ = N, device, dtype
        self.dx, self.dt = L / N, DT0 * NX0 / N if dt_override is None else dt_override
        assert all(abs(round(t/self.dt)*self.dt-t)<1e-12 for t in times)
        self.k = 0.5 * self.dt / self.dx**2
        x = np.linspace(0, L, N + 1); X, Y = np.meshgrid(x, x, indexing='xy')
        U0 = u0_np(X, Y); U0[0, :] = U0[-1, :] = U0[:, 0] = U0[:, -1] = 0.0
        self.U0 = torch.tensor(U0, dtype=dtype, device=device)
        self.obs_steps = [int(round(t / self.dt)) for t in times]
        # bilinear interpolation matrix: sensors -> nodal values (rows = y, cols = x)
        P = np.zeros((len(sx), (N + 1)**2))
        for s, (px, py) in enumerate(zip(sx, sy)):
            i = min(int(px / self.dx), N - 1); j = min(int(py / self.dx), N - 1)
            a, b = px / self.dx - i, py / self.dx - j
            for (jj, ii, w) in ((j, i, (1 - a) * (1 - b)), (j, i + 1, a * (1 - b)), (j + 1, i, (1 - a) * b), (j + 1, i + 1, a * b)):
                P[s, jj * (N + 1) + ii] += w
        self.P = torch.tensor(P, dtype=dtype, device=device)

    def _tridiag_inv(self, wm, wp):
        k = self.k
        A = torch.diag_embed(1 + k * (wm + wp)) + torch.diag_embed(-k * wp[:, :-1], offset=1) \
            + torch.diag_embed(-k * wm[:, 1:], offset=-1)
        return torch.linalg.inv(A)

    def run(self, Dn, n_steps=None, keep=None):
        """Dn: nodal D (N+1, N+1). Returns list of U at the observation steps (or at `keep` steps)."""
        dx, dt = self.dx, self.dt
        Dxf, Dyf = 0.5 * (Dn[:, 1:] + Dn[:, :-1]), 0.5 * (Dn[1:, :] + Dn[:-1, :])
        Mx = self._tridiag_inv(Dxf[1:-1, :-1], Dxf[1:-1, 1:])          # one matrix per interior row (y line)
        My = self._tridiag_inv(Dyf[:-1, 1:-1].T, Dyf[1:, 1:-1].T)      # one matrix per interior column (x line)
        want = keep if keep is not None else self.obs_steps
        U, A_prev, out = self.U0, None, []
        for s in range(1, max(want) + 1):
            A = (CX * (U[1:-1, 2:] - U[1:-1, :-2]) + CY * (U[2:, 1:-1] - U[:-2, 1:-1])) / (2 * dx)
            A_eff = A if A_prev is None else 1.5 * A - 0.5 * A_prev
            Lu = (Dxf[1:-1, 1:] * (U[1:-1, 2:] - U[1:-1, 1:-1]) - Dxf[1:-1, :-1] * (U[1:-1, 1:-1] - U[1:-1, :-2])
                  + Dyf[1:, 1:-1] * (U[2:, 1:-1] - U[1:-1, 1:-1]) - Dyf[:-1, 1:-1] * (U[1:-1, 1:-1] - U[:-2, 1:-1])) / dx**2
            Fr = dt * (Lu - A_eff)
            W = torch.einsum('jab,jb->ja', Mx, Fr)
            dU = torch.einsum('iab,ib->ia', My, W.T).T
            U = U + F.pad(dU, (1, 1, 1, 1))
            A_prev = A
            if s in want: out.append(U)
        return out

    def predict(self, Dn):
        return torch.stack([self.P @ U.reshape(-1) for U in self.run(Dn)])   # (n_times, n_sensors)

def regulariser(m, kind, h, eps=0.05):
    gx = (m[:, 1:] - m[:, :-1]) / h; gy = (m[1:, :] - m[:-1, :]) / h
    if kind == 'H1':
        return (gx**2).mean() + (gy**2).mean()
    # isotropic TV with forward differences per cell (no checkerboard null space)
    return torch.sqrt(gx[:-1, :]**2 + gy[:, :-1]**2 + eps**2).mean()


