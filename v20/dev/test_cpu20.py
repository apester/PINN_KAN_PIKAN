"""CPU tests of the v20 Darcy library: exact checks of the building blocks, then a tiny run of every method,
then a checkpoint resume inside stage 2."""
import os, sys, shutil, json, numpy as np, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'code'))
import pikan_v20_darcy_lib as W
torch.set_num_threads(1)
dev = torch.device('cpu')

# 1. observations identical to the paper's data script (checked against data_check.json statistics)
d, sp_, Qt, sq = W.observations('F3', 0.05, 0)
assert d.shape == (2, 100) and np.all(sq > 0)
ref = W.reference('F3'); Q1 = ref[1][2]
print('Q1(F3) reference %.5f, observed %.5f' % (Q1, Qt[0]))

# 2. analytic state: p1 = 1 - x/2, p2 = 1 - y/2, k = 0.5 -> residual 0, Neumann 0, Q_j = 0.5
class Zero(torch.nn.Module):
    def forward(self, X): return torch.zeros(X.shape[0], 2)
class ZeroD(torch.nn.Module):
    def forward(self, X): return torch.zeros(X.shape[0], 1) + 0 * X[:, :1]
m = W.DarcyModel(Zero(), ZeroD())
r, G = W.residual(m, torch.rand(50, 2) * 2 - 1)
assert r.abs().max() < 1e-6, r.abs().max()
assert torch.allclose(G[:, 0, 0], torch.full((50,), -0.5)) and torch.allclose(G[:, 1, 1], torch.full((50,), -0.5))
assert W.neumann_loss(m, 64, dev).item() < 1e-12
Q = W.Flow(dev)(m); assert torch.allclose(Q, torch.tensor([0.5, 0.5]), atol=1e-5), Q
print('analytic checks passed: residual, gradients, Neumann term, flow rates')

# 3. residual against finite differences of the FV pressure for the true field (consistency of the divided form)
xc, P, _, _ = ref[1]; h = xc[1] - xc[0]
q = np.log(W.DA.F3(*np.meshgrid(xc, xc, indexing='xy')))
gy, gx = np.gradient(P, h, h); qy, qx = np.gradient(q, h, h)
lap = np.gradient(gx, h, axis=1) + np.gradient(gy, h, axis=0)
res = (lap + qx * gx + qy * gy)[40:-40, 40:-40]
print('FV check: |Delta p + grad q . grad p| / |Delta p| = %.2e' % (np.abs(res).mean() / np.abs(lap[40:-40, 40:-40]).mean()))

# 4. forward misfit of the true k on the 80 grid ~ Phi/N_d at the true field
xc80 = (np.arange(80) + 0.5) * 2 / 80; Kc = W.DA.F3(*np.meshgrid(xc80, xc80, indexing='xy'))
print('rho_fwd(true k, F3, 5 %%, seed 0) = %.3f' % W.forward_rho(Kc, 'F3', 0.05, 0))

# 5. tiny runs of all methods
cfg = dict(coll_bs=128, bc_bs=32, reg_bs=128, warmup=5, ctrl_every=5, eval_every=10, print_every=20, ckpt_every=10)
run = '/tmp/v20test'; shutil.rmtree(run, ignore_errors=True)
steps = 40
cfg_all = dict(cfg, steps={W.BASE + (f'+{k}' if k else ''): steps for k in W.MODES}, steps1={W.BASE + '+2S': 16})
for mode in W.MODES:
    j = dict(method=W.BASE + (f'+{mode}' if mode else ''), field='F4', noise=0.10, seed=0)
    r = W.run_job20(j, cfg_all, run, dev, log=lambda s: None)
    print(f'{j["method"]:16s} steps {r["steps"]} | k err {r["D_err"]:.3f} | rho net {r["rho_net_final"]:.2f} fwd {r["rho_fwd_final"]:.2f} '
          f'| lam {r["lam_final"]:.2e} a_u {r["alpha_u_final"]:.1e} | sweep {len(r["sweep"])} choice {r["sweep_choice"]}')
    assert np.isfinite(r['D_err'])
    if mode == '2S': assert len(r['sweep']) == len(W.DEFAULTS['s2_alphas']) and r['steps1'] == 16

# 6. resume inside stage 2 reproduces the stage and the sweep so far
j = dict(method=W.BASE + '+2S', field='F3', noise=0.05, seed=1)
ck = os.path.join(run, 'ck.pt')
tr = W.Trainer20(j['method'], 'F3', 0.05, 1, steps, {**W.DEFAULTS, **cfg}, dev, steps1=16)
for _ in range(30): tr.step()
torch.save(tr.state(1.0), ck)
tr2 = W.Trainer20(j['method'], 'F3', 0.05, 1, steps, {**W.DEFAULTS, **cfg}, dev, steps1=16)
tr2.load(torch.load(ck, weights_only=False))
assert tr2.stage == 2 and tr2.step_i == 30 and len(tr2.sweep) == len(tr.sweep)
for a, b in zip(tr.ema.dnet.parameters(), tr2.ema.dnet.parameters()): assert torch.equal(a, b)
for a, b in zip(tr.ema.unet.parameters(), tr2.ema.unet.parameters()): assert torch.equal(a, b)
while tr2.step_i < steps: tr2.step()
print('resume in stage 2 passed; sweep length after finishing:', len(tr2.sweep))
print('ALL TESTS PASSED')
