# Paper 1 — JCP Review 2C2 scientific evaluation
**21 December 2026 | Internal preliminary review | Decision: diagnostic complete; R2-C remains open**

## Protocol and evidence
N=80, 81×81 nodal log-diffusivity grid, float64, TV2 smoothing epsilon=0.01, regenerated 1% RMS noise, seed 0, F2 two anomalies and F3 sharp interface, alpha=1 (selected by the discrepancy rule in the previous pilot). Each of the two optimizer variants restarts from exactly the same field-specific pilot endpoint; L-BFGS memory resets. Each receives up to 240 additional iterations, history size 20, strong Wolfe line search and the original tolerances. The diagonal variant uses a fixed clipped coordinate scaling derived only from the TV penalty Hessian diagonal; it is not a full-objective preconditioner. All four stages ran on NVIDIA L4 with Torch 2.14.1+cu130.

Evidence: original endpoint CSV, four C2 and two C1 checkpoints, and executed Colab protocol retained in the private research workspace. This public copy omits private Drive and Colab URLs.

Independent audit downloaded all four NPZ and both source pilot NPZ, verified SHA256 links to the latter, protocol, row identity, finite shapes, and D=exp(clip(m)). Recomputed J, normalized chi-square and TV penalty using the independent NumPy/SciPy banded ADI forward solver, archived clean observations, deterministic noise and bilinear interpolation; recomputed whole-domain, interior and field-change errors. Reconciled CSV entries, flags, closure sequences and trace objective decomposition for all 985 closure evaluations. All assertions passed (CPU metric relative tolerance 1e-10, absolute 1e-11; array tolerance 1e-12). Raw gradient values and optimizer history/stationarity were not independently recomputed; gradient diagnostics come from checkpoint records. Closure trials are not necessarily accepted iterates. The audit is a consistency check of the discrete model, not an independent validation of the physical PDE or a proof of convergence.

## Endpoints
| Field | Method | J | chi² | Whole-domain error | Interior error | Grid change vs pilot | Gradient infinity norm | Closures | Seconds |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| F2 | Pilot | 1.517337 | 0.939498 | 7.7715% | 8.0982% | — | 0.0162183 | — | — |
| F2 | Ordinary | 1.510593 | 0.939369 | 6.6679% | 7.1689% | 2.0221% | 0.0064136 | 243 | 402.36 |
| F2 | TV diagonal | 1.514131 | 0.940482 | 7.5484% | 7.8812% | 1.1346% | 0.0129356 | 258 | 416.38 |
| F3 | Pilot | 1.424779 | 0.959829 | 7.1483% | 6.1872% | — | 0.0180068 | — | — |
| F3 | Ordinary | 1.404718 | 0.960341 | 5.7900% | 4.8426% | 2.4429% | 0.0088669 | 242 | 388.65 |
| F3 | TV diagonal | 1.411889 | 0.960588 | 6.0394% | 4.6736% | 2.7748% | 0.0092330 | 242 | 388.89 |

All four have zero clamp fraction, satisfy chi² <= 1, and reach 240 iterations. Total measured time 26.60 min, 985 closures. No evidence of nonfinite metrics. All final J decreased. Ordinary L-BFGS achieves lower objective, lower raw gradient norm and lower whole-domain error in both cases; scaled-coordinate variant yields slightly better F3 interior error (4.6736% vs 4.8426%), which must not be hidden. For F2 the diagonal variant uses 15 more closures and ~14 s more yet obtains a higher objective. F3 uses identical closures and nearly identical recorded time. Thus the tested diagonal scaling is not supported as a replacement by these fixed-start tests; this is not a general claim about preconditioners.

## Budget sensitivity and cumulative gains
| Field | Original 120-budget error | +240 pilot | +240 ordinary | Cumulative relative improvement |
|---|---:|---:|---:|---:|
| F2 | 10.7212% | 7.7715% | 6.6679% | 37.81% |
| F3 | 12.8206% | 7.1483% | 5.7900% | 54.84% |

These are successive fixed-alpha restarts, not an uninterrupted 600-iteration optimizer trajectory. Relative objective reductions in C2 are ordinary F2 0.4445%, F3 1.4080%; diagonal F2 0.2113%, F3 0.9047%. Whole-domain error reductions are ordinary 1.1037 and 1.3583 percentage points; diagonal 0.2231 and 1.1090 points. At equal starting point, raw gradient norm reduction is 60.45% and 50.76% for ordinary versus 20.24% and 48.72% for diagonal. Cross-method field differences relative to ordinary: F2 1.4887%, F3 1.7285%. Both satisfy the feasibility criterion at alpha=1; this fixed-alpha diagnostic does not reevaluate the largest feasible alpha over a jointly extended sweep.

Prespecified sensitivity flags (|relative J change|>1%, |D error change|>1 percentage point, D grid change>2%): ordinary F2 fails error and grid, ordinary F3 fails all three, diagonal F2 passes all three, diagonal F3 fails error and grid. The diagonal F2 pass alone is not evidence of convergence: smaller changes can reflect poorer optimizer progress. No run reaches gradient tolerance 1e-10; all exhaust the iteration cap. Feasibility is stable but reconstruction is not yet practically budget invariant.

## Decision and next steps
R2-C2 computational and evidence verification PASS. Original optimizer-budget sensitivity is confirmed at alpha=1; R2-C full scientific closure NOT MET. Ordinary L-BFGS is preferred for the next diagnostic based on lower objective and raw gradient norm, not truth-dependent selection. No claim is made that scaling never helps; only one scaling rule and one noise seed were tested. Do not mix extended diagnostic costs with original equal-compute results or claim classical asymptotic inferiority.

Recommended finite-budget staged confirmation (not yet run):
1. Two ordinary restarts from C2 seed-0 endpoints at alpha=1, up to 240 additional iterations each, using identical data/objective and checkpoint safety. Compare objective, gradient, coefficient grid and discrepancy feasibility; record closure counts and runtime. If material changes persist, assess conditioning/alternative optimizer or explicitly limit the claim rather than keep increasing budget indefinitely.
2. Replicate on seeds 1 and 2, using each original truth-free discrepancy-selected alpha. Include the next larger tested alpha to assess whether feasibility/selection changes with budget. Predefine practical stopping thresholds (existing sensitivity criteria; two consecutive stages below them as a proposed diagnostic, not a proof of stationarity). Report the distribution across seeds, not just favorable results. Truth-known error remains evaluation only. Keep the 40/120 and longer runs separately identified.
3. Proceed with R2-D mesh sensitivity after resolving or explicitly qualifying optimizer effects. Fix physical sensors, observation/noise arrays, regularization scaling, and truth-free alpha selection across meshes. Preserve the published Zenodo version; revise manuscript only after scientific review.

Source files for verifier: original_reference.py, PIKAN_Paper1_JCP_R2_C2_Conditioning.ipynb. For reproducibility, copy the endpoint CSV as endpoints.csv and the four C2 NPZ as F2_ord.npz, F3_ord.npz, F2_diag.npz, F3_diag.npz; the two pilot alpha02 NPZ as F2_pilot.npz and F3_pilot.npz. Run python R2_C2_verify_evidence.py <evidence directory>. No new GPU experiment was started by this evaluation.
