# Paper 1 — JCP preliminary review 2: R2-A/B closure report
**18 December 2026 | PIKAN coefficient identification | CPU validation**

## Decision
R2-A (forward-solver convergence) and R2-B (objective differentiation) pass the prescribed numerical validation for the tested configurations. These are preliminary internal review tasks, not a decision by an external journal reviewer. The full notebook executed in Google Colab on CPU (PyTorch 2.14.1+cpu, float64); no GPU was needed.

## R2-A — Forward discretization
The original v10 Douglas ADI / Crank–Nicolson diffusion and AB2 central-advection solver was tested with independent space/time refinement. Spatial grids: N = 40, 80, 160, 320 at dt = 0.001; temporal refinement: N = 80, dt = 0.004, 0.002, 0.001, 0.0005. Observations at t = 0.5 and 1. Constant diffusivity D = 0.5 provides an analytical reference; F1–F4 use self-convergence.

| Field | Observed spatial order at t = 1 | Observed temporal order at t = 1 |
|---|---:|---:|
| Constant D | 2.000 | 2.003 |
| F1 | 2.001 | 2.001 |
| F2 | 2.001 | 2.001 |
| F3 | 2.000 | 2.002 |
| F4 | 2.001 | 2.001 |

Eight coupled-refinement archive comparisons (N = 160, 320, dt = 0.16/N) reproduce the reference to a maximum absolute deviation of 4.4913e-17. **R2-A: PASS.** The optional N = 640 refinement was not run.

## R2-B — Differentiation of inverse objective
Original TorchADI and regularizer implementation, with data-only, H1 and smoothed TV2 objectives (alpha = 0.1, TV2 epsilon = 0.01). The original AD audit covers F2/F3, N = 16/32, two coefficient points, three directions and three objectives: 72 tests, each checked against central finite differences at six step sizes (10^-1 to 10^-6); pass criterion: minimum scaled relative error <= 1e-5 and evidence of quadratic Taylor remainder (order 1.7–2.3). Clean observations are taken from the archive; noise was regenerated reproducibly at 1%, not recovered from the original historical realization.

| Test | Passed | Worst minimum relative error |
|---|---:|---:|
| Original automatic differentiation | 72/72 | 3.9076822e-09 |
| Independent tangent audit (N = 16) | 36/36 | 4.5964108e-09 |

**R2-B: PASS.** The independent tangent check provides a second differentiation implementation. This does not establish inverse-optimizer convergence or accuracy at N = 80.

## Reproducibility and remaining work
- Notebook: `PIKAN_Paper1_JCP_R2_AB_CPU.ipynb` (executed in Colab; separate from Paper 2 v19/v20).
- Source solver: [v10 notebook](https://github.com/apester/PINN_KAN_PIKAN/blob/main/PINN_KAN_PIKAN_v10.ipynb); archived reference: [R3.12.1](https://doi.org/10.5281/zenodo.24889959).
- The run generated eight evidence files in the Colab runtime, including convergence CSVs/plot and full AD/tangent CSVs plus summaries. The saved notebook displays the final pass counts and errors. The full Colab ZIP was generated but its browser download did not complete; it should not be confused with the earlier local ZIP, whose original AD audit was skipped.
- Next: R2-C — classical H1/TV2 optimization convergence; R2-D — inverse mesh sensitivity. Do not claim these are closed based on the present results.
- No change to the Paper 2 notebooks, manuscript, or published Zenodo deposit.
