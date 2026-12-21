# Paper 1 — JCP preliminary Review 2: C5 disposition and R2-D design
21 December 2026 | Internal pre-submission work

**C5: closed as a completed, independently validated negative diagnostic. R2-C: qualified, not optimizer-converged. R2-D0: complete. R2-D1: prepared, not launched.**

## C5 disposition
All eight fixed-alpha additional-seed TV2 restarts passed evidence validation; all eight failed the practical sensitivity test. All four tested alpha pairs retained alpha=1 as the largest feasible tested member. At alpha=1 the coefficient errors decreased from 10.48% to 7.82% (F2 seed 1), 10.43% to 7.93% (F2 seed 2), 11.68% to 6.63% (F3 seed 1), and 12.59% to 7.09% (F3 seed 2). C5 does not establish convergence of the classical baseline. Do not infer neural superiority over an underoptimized baseline. Original equal-compute results are unchanged. C3/C4's seed-0 passes apply only to their respective stages. See ../R2-C5 for evidence and hashes.

## R2-D0 — fixed-coefficient forward control (executed on CPU)
Use archived seed-1 reconstructed noisy observations (1% RMS, the same regenerated noise arrays across grids), physical sensors and times. Compare N=40,80,160, common dt=0.002 and dt=0.001 as a time-step check. Both align exactly with all observation times. Use truth fields F2/F3 and the frozen N80 H1 120-budget and C5 TV2 extended anchors for seed 1; resample the *log* coefficient bilinearly before exponentiation. The solver is the independently verified NumPy/SciPy banded ADI implementation. Recompute the four archived N80 objective components before proceeding. All 36 predictions were finite and all four anchor checks passed (rtol 1e-10 / atol 1e-11). N160 is a comparison grid, not exact truth.

At dt=0.002, normalized prediction RMS differences from N160, in units of observation noise sigma:

| Frozen field | N40 vs N160 | N80 vs N160 | Time-step halving (max over grids) |
|---|---:|---:|---:|
| F2 truth | 0.21361 | 0.04702 | 0.00069 |
| F2 H1 | 0.21473 | 0.04672 | 0.00069 |
| F2 TV2 | 0.21957 | 0.04786 | 0.00069 |
| F3 truth | 0.15034 | 0.03156 | 0.00062 |
| F3 H1 | 0.14794 | 0.03081 | 0.00061 |
| F3 TV2 | 0.17332 | 0.03733 | 0.00063 |

The spatial forward differences exceed the tested temporal changes, and N80 is substantially closer to N160 than N40. The F2 H1 frozen coefficient crosses the chi-square=1 threshold at N40 (1.01962 versus 0.97248 at N80), indicating forward discretization can affect discrepancy feasibility even without a new inverse solve. This does not establish a converged inverse reconstruction. See forward_preflight.csv; full prediction differences are reported relative to sigma rather than as percentages.

## R2-D1 — proposed inverse pilot
- Start with F2 seed 1 H1 fixed alpha=1 at N40, then N80. F3 H1 alpha=0.316227766 from its original truth-free N80 selection. For TV2 use alpha=1 for both, with C5 extended anchors; do not compare H1 and TV2 as equal-budget trajectories.
- Use common physical initialization from each archived log-coefficient anchor, not identical nodal vectors at different mesh sizes; report resampling and initial metrics separately. Apply original H1/TV2 discrete scaling and TV epsilon 0.01; common dt=0.002 prevents observation-time rounding. Use log bounds and float64 as before.
- First verify GPU/CPU objective parity and directional derivative at each actual mesh. Record peak GPU memory. N160 is opt-in only after N40/N80 checks, and may require a memory-efficient solver or larger GPU. Do not auto-retry an out-of-memory job.
- Pilot stages: 40 then 120 additional L-BFGS iterations, independent history reset at stage boundaries; checkpoint after each stage. The last stage checks sensitivity using existing thresholds (1% objective, 1 percentage point error, 2% common-grid difference); compare final fields across meshes only with within-grid sensitivity reported alongside. A below-threshold stage is not proof of convergence; a flagged stage means comparison is confounded. Raw gradients are recorded, not compared as mesh-independent stationarity thresholds.
- Report discrepancy feasibility, coefficient errors whole/interior on 81x81 common grid, regularizer and field-to-field differences, time and closure counts. The fixed-alpha pilot does not reselect alpha; only after pilot review consider the N-specific next-higher/lower bracket and prespecified largest feasible tested alpha rule, never ground-truth error. Additional seeds and mesh refinement depend on pilot outcome.
- Initial notebook defaults to GPU disabled. No resource charge from the CPU checks. No reliable GPU runtime/credit estimate yet; time first case and review budget before authorizing more.

## Manuscript integration
See R2_C_qualified_manuscript_text.tex for proposed text, not yet integrated in Overleaf. R2-D0 may be reported as a forward consistency diagnostic, not as evidence of inverse mesh convergence. Do not change published Zenodo deposit or Paper 2. This is internal review, not external referee feedback.
