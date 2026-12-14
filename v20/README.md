# v20 — physics-informed networks for the Darcy problem (paper 2, Sections 3.2 and 5.6)

* `code/pikan_v20_darcy_lib.py` — Darcy version of the v19 methods (base `KANu16-MLPk`, `+L`, `+U`, `+2S`, `+LD`).
  One state network with two outputs (p1, p2; Dirichlet conditions exact, Neumann conditions as a loss term),
  one MLP for log k; PDE residual in divided form Δp + ∇log k·∇p; flow rates by 64-point Gauss–Legendre quadrature;
  data term = weighted misfit Φ/N_d of paper eq. (darcymisfit), N_d = 202. In the two-stage method the constant of log k,
  which the equation error does not see, is fitted to the two flow rates by least squares.
  Needs `pikan_v10_lib.py` (v17a, on Drive) in the same folder; `darcy.py` is the solver of `paper2/analysis/darcy`.
* `dev/test_cpu20.py` — analytic checks (residual, gradients, Neumann term, flow rates), the observations, a forward-misfit
  check, a short run of every method and a resume inside stage 2.

* `../PINN_KAN_PIKAN_v20_darcy_kaggle.ipynb` — Kaggle notebook (built by `dev/build_nb20.py` from `code/`): the library and the
  solver are embedded and checked by SHA-256; `pikan_v10_lib.py` comes from the Kaggle dataset of v19. Set `METHODS` to the
  methods that passed the advection-diffusion pilot. Same stop/resume scheme as the v19 Kaggle notebook.

Library tested on CPU on 10 Dec 2026; notebook tested end to end on CPU (quick test, stop at a deadline and resume) on
11 Dec 2026. Not yet run on a GPU.
