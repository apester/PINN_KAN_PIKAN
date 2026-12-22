# Paper 1 — JCP preliminary Review 2
## Consolidated scientific report: R2-A–D

**22 December 2026 | PIKAN R3.12.1 | Internal pre-submission assessment**

Manuscript: *Resolution matters: Kolmogorov–Arnold networks for coefficient identification in advection–diffusion at equal compute.*

Reference deposit: [Zenodo 10.5281/zenodo.24889959](https://doi.org/10.5281/zenodo.24889959). This report is a follow-up to the 7 December **simulated** JCP review, not an external referee report or acceptance decision. The published deposit, historical equal-compute results, Paper 2 and Overleaf manuscript are not modified by this consolidation.

## 1. Executive decision

| Stage | Scientific disposition | Key result |
|---|---|---|
| R2-A | Pass for tested configurations | Approximately second-order forward spatial and temporal refinement |
| R2-B | Pass for tested states and meshes | 72/72 AD and 36/36 independent tangent tests |
| R2-C (main sweep) | Complete; negative budget-sensitivity result | 110/132 comparisons flagged; selected H1 more stable than TV2 |
| R2-C1 (extension) | Complete; negative diagnostic | 8/8 fixed-alpha restart endpoints flagged |
| R2-C2 | Complete; comparative diagnostic | Ordinary L-BFGS preferred to tested TV-diagonal scaling |
| R2-C3 | Complete; mixed result | F2 seed 0 passes; F3 narrowly fails |
| R2-C4a | Complete; limited pass | F3 seed 0 passes one additional stage |
| R2-C5 | Complete; negative diagnostic | 8/8 additional-seed restarts flagged |
| R2-D0 | Pass for fixed-field forward control | Spatial differences dominate tested time-step differences |
| R2-D1 | Qualified closure of single-case pilot | Three meshes; adjacent field differences 0.604% and 0.160% |
| Overall R2-A–D | Evidence consolidated; **qualified scientific disposition** | No general optimizer convergence, general inverse mesh convergence or asymptotic superiority established |

**Recommendation:** conclude the current numerical-validation workstream with explicit limitations, retain the original study as a finite-budget comparison, and do not spend additional GPU units solely to obtain a favorable convergence result. This recommendation is conditional on the manuscript withdrawing any stronger claims. If fully optimized classical baselines are essential to the intended claim, the optimization issue remains open and requires a separately approved study. Additional F3/TV2 meshes, seeds, and mesh-specific alpha selection are deferred, not completed.

The original simulated review has additional cost, tuning/fairness, reproducibility and presentation requests; Section 7 distinguishes these from A–D. Readiness to edit is not readiness to submit.

## 2. R2-A — Forward solver refinement

**Concern:** quantify numerical reference error and separate spatial and temporal discretization effects.

The Douglas ADI / Crank–Nicolson diffusion and AB2 central-advection solver was tested in float64. Space refinement: N=40, 80, 160, 320 at dt=0.001. Time refinement: N=80 at dt=0.004, 0.002, 0.001, 0.0005. Evaluate at t=0.5 and 1. Constant diffusivity D=0.5 supplies an analytic reference; variable fields F1–F4 use self-convergence.

| Field | Final observed spatial order at t=1 | Final observed temporal order at t=1 |
|---|---:|---:|
| Constant D | 2.000 | 2.003 |
| F1 | 2.001 | 2.001 |
| F2 | 2.001 | 2.001 |
| F3 | 2.000 | 2.002 |
| F4 | 2.001 | 2.001 |

Eight archived coupled-refinement comparisons at N=160/320 and dt=0.16/N reproduced previously recorded differences to a maximum absolute deviation of 4.4913e-17. This deviation measures reproduction of archived statistics, not the PDE error. N640 was optional and not run. The data support approximately second-order forward behavior for these tested ranges; they do not prove the same order of inverse coefficient recovery. **Pass.**

Source: [A/B closure report](PIKAN_Paper1_JCP_R2_AB_Closure_Report.md).

## 3. R2-B — Verification of discrete objective derivatives

**Concern:** verify rather than assume the discrete-adjoint/automatic-differentiation calculations used in classical inverse optimization.

For log diffusivity m, the objective is J = chi² + alpha R, where chi² is the mean square standardized sensor residual and R is the discrete regularizer. Tests covered data-only, H1 and smoothed TV2 (alpha=0.1, epsilon=0.01 where applicable). F2/F3, N16/32, two coefficient states, three directions, six centered finite-difference step sizes (10^-1 through 10^-6). AD acceptance: minimum scaled relative difference <=1e-5 and evidence of a quadratic Taylor remainder (order 1.7–2.3).

| Method | Passed | Worst per-test minimum relative discrepancy |
|---|---:|---:|
| Original reverse-mode AD | 72/72 | 3.9076822e-9 |
| Independently implemented tangent sensitivity (N16) | 36/36 | 4.5964108e-9 |

Clean observations came from the archive and 1% RMS noise was regenerated deterministically; the historical noisy realization is not claimed to have been recovered. The independent tangent implementation complements finite differences. **Pass** for these tested discrete states and grids, not a proof of differentiation accuracy across all meshes or of optimizer convergence. Later D1 preflights check derivatives on the actual mesh of each pilot.

Archive qualification: the A/B closure report records an executed Colab notebook and eight runtime evidence files, but the complete Colab evidence ZIP download did not finish. An earlier local ZIP omitted the original AD audit. Do not equate that ZIP with a complete raw A/B archive. Retain the notebook outputs and independently archive missing AD trace/summary CSVs if available; otherwise disclose the missing files.

## 4. R2-C — Classical inverse optimization and budget sensitivity

**Concern:** iteration caps alone do not demonstrate convergence; test whether the original H1/TV2 comparator is adequately optimized, without replacing the historical equal-compute study.

### 4.1 Main sweep (R2-C)

N80; F2/F3; seeds 0–2; H1 and smoothed TV2 (epsilon=0.01); eleven descending alpha values from 10 to 0.0001; separate 40- and 120-iteration warm-start paths starting from log(0.5). Float64, reproducibly regenerated 1% RMS noise. All 264 stages finished on L4/A100 40 GB/A100 80 GB; device changes are not assumed bitwise equivalent. Independent audit reconciled 264 endpoints, 22,347 closure evaluations, 132 budget pairs and 12 discrepancy selections. All stages hit their caps.

Diagnostic flag if any of:
- absolute relative objective change >1%;
- absolute whole-domain coefficient error change >1 percentage point;
- relative coefficient-grid change >2%.

A truth-free selection uses the largest tested alpha having chi² <=1. Error against the synthetic truth is an evaluation metric, not a selection input.

| Field / penalty | Flagged pairs out of 33 | Median selected error, 40 | Median selected error, 120 | Alpha changes / 3 |
|---|---:|---:|---:|---:|
| F2 H1 | 22 | 9.014% | 8.376% | 0 |
| F2 TV2 | 33 | 14.866% | 10.483% | 0 |
| F3 H1 | 22 | 8.369% | 8.045% | 0 |
| F3 TV2 | 33 | 18.946% | 12.586% | 3 |

110/132 flagged. All 132 higher-budget objectives decreased (median 1.255%); the median field change was 7.312%. Truth error improved in 73 and worsened in 59. In an extreme weak-alpha F2 seed-0 TV2 case, error increased from 32.37% to 190.79% while J decreased. At the 120-budget selected alpha, all six H1 comparisons passed the diagnostic thresholds, while all six TV2 comparisons failed. None of the 264 endpoints attained the configured 1e-10 gradient tolerance. This is a material optimization effect, particularly for TV2, not evidence that the underlying PDE is unstable.

The original ZIP contains 259 of 264 checkpoints plus interim CSVs; the other five checkpoints and final CSVs are archived separately. Both checkpoint sets are needed. See [scientific audit](R2-C/PIKAN_Paper1_JCP_R2_C_Scientific_Audit_2026-12-21.md), [archive instructions](R2-C/README.md), and [budget comparison figure](R2-C/budget_comparison.png).

### 4.2 R2-C1 — Seed-0 extension pilot

Eight L4 fixed-alpha warm restarts (240 additional iterations, optimizer history reset), F2/F3, seed 0, TV2, at alpha=10, sqrt(10), 1 and 1/sqrt(10). The Drive endpoint CSV contains eight rows matching the eight checkpoint names. All eight hit the cap and flag at least one threshold; all J and coefficient errors decreased. The largest feasible tested alpha stays 1 for both fields within this four-alpha bracket. No feasibility flag changes. The consolidated copy of the CSV is [C1 endpoints](R2_C1_extension_pilot_endpoints.csv); this consolidation checked the recorded CSV, not a fresh independent replay of all eight NPZ files. C2's audit independently verifies the two alpha=1 source endpoints.

| Field | Alpha | Original error | Extended error | J decrease | Grid change | Final chi² |
|---|---:|---:|---:|---:|---:|---:|
| F2 | 10 | 16.535% | 13.485% | 19.825% | 6.872% | 1.66867 |
| F2 | 3.162 | 12.550% | 10.670% | 5.956% | 4.128% | 1.09435 |
| F2 | 1 | 10.721% | 7.772% | 2.036% | 4.458% | 0.93950 |
| F2 | 0.316 | 9.300% | 5.965% | 0.876% | 4.923% | 0.88985 |
| F3 | 10 | 23.455% | 15.441% | 22.686% | 10.212% | 1.58990 |
| F3 | 3.162 | 17.212% | 10.832% | 17.125% | 9.019% | 1.08012 |
| F3 | 1 | 12.821% | 7.148% | 8.156% | 7.391% | 0.95983 |
| F3 | 0.316 | 10.080% | 5.480% | 2.229% | 6.125% | 0.91973 |

**Disposition:** complete, negative sensitivity diagnostic. Smaller truth error at alpha=0.316 is not a reason to override discrepancy selection.

### 4.3 R2-C2 — Conditioning test

Same F2/F3 seed-0 alpha=1 source points, two variants with reset L-BFGS history and 240 iterations each. TV-diagonal coordinate scaling is a clipped approximation based on the penalty Hessian, not a full-objective preconditioner. Independent CPU ADI audit checked four endpoints plus two source endpoints and 985 closure trials.

| Field | Variant | Final J | Final whole error | Final interior error | Relative grid change | Flag |
|---|---|---:|---:|---:|---:|---|
| F2 | Ordinary | 1.510593 | 6.668% | 7.169% | 2.022% | Yes |
| F2 | TV diagonal | 1.514131 | 7.548% | 7.881% | 1.135% | No |
| F3 | Ordinary | 1.404718 | 5.790% | 4.843% | 2.443% | Yes |
| F3 | TV diagonal | 1.411889 | 6.039% | 4.674% | 2.775% | Yes |

All four retained discrepancy feasibility and zero clamp fraction; none met the gradient tolerance. Ordinary L-BFGS gave lower J and recorded raw gradient norms for both fields (not chosen using truth error). F3 diagonal gave slightly better interior error; this must not be hidden. A below-threshold change can result from slow progress. **Disposition:** ordinary L-BFGS preferred for the next diagnostic; no general conclusion about preconditioning. Source: [C2 evaluation](R2_C2_Scientific_Evaluation_public_copy.md).

### 4.4 R2-C3 and R2-C4a — Targeted confirmations

Each stage adds up to 240 ordinary L-BFGS iterations, independently reset, fixed alpha=1, seed 0. C3 audits both F2 and F3; C4a audits F3 alone. All hit cap, all remain feasible and independent CPU endpoint/trace audits pass (492 C3 and 249 C4 trials). Raw gradient values are recorded, not independently recomputed.

| Stage | Field | Initial error | Final error | J decrease | Grid change | Flag |
|---|---|---:|---:|---:|---:|---|
| C3 | F2 | 6.668% | 6.321% | 0.08273% | 0.86832% | No |
| C3 | F3 | 5.790% | 4.704% | 0.30803% | 1.85136% | Yes |
| C4a | F3 | 4.704% | 4.639% | 0.03916% | 0.53522% | No |

C3 F3 misses the 1-percentage-point error-change threshold by 0.0858 points. C4a then passes one stage; F2 passes C3 and was not extended in C4. Neither establishes two consecutive below-threshold stages for a stronger stopping rule, global optimality, or stationarity. Endpoints represent successive restarts, not uninterrupted 840/1080-iteration trajectories. Sources: [C3 validation](R2-C3/PIKAN_Paper1_JCP_R2_C3_Validation_2026-12-21.md), [C4 validation](R2-C4/PIKAN_Paper1_JCP_R2_C4_Validation_2026-12-21.md).

### 4.5 R2-C5 — Additional-seed replication

Eight 240-additional-iteration restarts from the original 120-budget endpoints, F2/F3, seeds 1/2, TV2, alpha=1 and sqrt(10), N80. Independent CPU check of 16 source/final endpoints and 1,936 closure trials; all evidence checks passed. All eight exceed **each** of the three diagnostic thresholds. All hit the iteration cap; none establishes stationarity.

| Field/seed | Alpha | Initial error | Extended error | J decrease | Grid change | Final chi² |
|---|---:|---:|---:|---:|---:|---:|
| F2/1 | 1 | 10.483% | 7.824% | 2.121% | 3.796% | 0.91623 |
| F2/1 | 3.162 | 12.428% | 10.760% | 5.801% | 4.017% | 1.05346 |
| F2/2 | 1 | 10.430% | 7.926% | 2.158% | 4.155% | 0.97157 |
| F2/2 | 3.162 | 12.346% | 10.431% | 6.206% | 4.462% | 1.11260 |
| F3/1 | 1 | 11.683% | 6.626% | 7.912% | 6.956% | 0.90170 |
| F3/1 | 3.162 | 16.805% | 10.528% | 17.402% | 9.217% | 1.01600 |
| F3/2 | 1 | 12.586% | 7.093% | 8.985% | 7.613% | 0.93162 |
| F3/2 | 3.162 | 17.175% | 10.703% | 17.843% | 9.128% | 1.05508 |

All four alpha=1 cases feasible, all four sqrt(10) infeasible; choice unchanged within tested pairs only. The late seed-0 passes do not generalize to these additional seeds at their earlier cumulative budgets. **C5 closes as a completed negative diagnostic; overall C is qualified, not optimizer-converged.** Source: [C5 validation](R2-C5/PIKAN_Paper1_JCP_R2_C5_Validation_2026-12-21.md).

## 5. R2-D — Separating forward discretization and inverse mesh effects

### 5.1 R2-D0: fixed-field forward control

36 CPU predictions: F2/F3 truth plus frozen H1 and TV2 seed-1 anchors, N40/80/160, dt=0.002 and 0.001, identical physical sensors and observations. Four N80 anchor checks independently passed. Resample log coefficients before exponentiation. The entries below are prediction RMS differences in units of observation noise sigma, not coefficient errors or percentages.

| Frozen field | N40 vs N160 | N80 vs N160 | Max time-step halving difference |
|---|---:|---:|---:|
| F2 truth | 0.21361 | 0.04702 | 0.00069 |
| F2 H1 | 0.21473 | 0.04672 | 0.00069 |
| F2 TV2 | 0.21957 | 0.04786 | 0.00069 |
| F3 truth | 0.15034 | 0.03156 | 0.00062 |
| F3 H1 | 0.14794 | 0.03081 | 0.00061 |
| F3 TV2 | 0.17332 | 0.03733 | 0.00063 |

Spatial differences dominate tested temporal changes; N80 is closer to N160. The frozen F2 H1 anchor crosses discrepancy threshold at N40 (chi²=1.01962 versus 0.97248 at N80), without an inverse solve. A finer mesh is not exact truth. **D0 passes this control.** Source: [D0 report and design](R2-D/R2_C_Closure_and_R2_D_Plan_2026-12-21.md), [forward predictions](R2-D/forward_preflight.csv).

### 5.2 R2-D1: single-case inverse pilot

F2 / H1 / seed 1; fixed alpha=1 selected previously at N80 using truth-free discrepancy rule; identical data, sensors and dt=0.002; float64. Initial log coefficient comes from the same optimized N80 physical anchor, bilinearly resampled. N40/80/160 denote intervals per coordinate; common physical evaluation grid 81×81. Two L-BFGS budgets, 40 and 120 additional iterations, fresh optimizer history.

All six endpoints passed independent CPU ADI replay of objectives, metrics, interpolation and checkpoint provenance. Actual-mesh GPU directional-derivative checks passed (N40 1.49e-9; N80 3.9723e-6; N160 8.3376e-9, threshold 1e-5). CPU endpoint replay does not independently recompute gradient or GPU derivative records.

| Final metric | N40 | N80 | N160 |
|---|---:|---:|---:|
| J | 1.530192944905 | 1.512904457581 | 1.513429385690 |
| Normalized misfit chi² | 0.988211951190 | 0.972482892098 | 0.971900988578 |
| H1 regularizer | 0.541980993715 | 0.540421565483 | 0.541528397112 |
| Whole relative error | 8.444693% | 8.430012% | 8.470817% |
| Interior relative error | 8.483508% | 8.594842% | 8.668255% |
| Final restart field change | 0.058661% | 0.000119% | 0.056097% |
| Final sensitivity flag | No | No | No |
| Actual iterations (stage 1 + 2) | 40 + 101 | 40 + 99 | 40 + 120 |
| Measured optimization seconds | 327.65 | 351.07 | 302.24 |

| Pair | Whole-grid difference, finer-estimate norm | Interior difference |
|---|---:|---:|
| N40 → N80 | 0.603840% | 0.532411% |
| N80 → N160 | 0.159701% | 0.154574% |
| N40 → N160 | 0.738097% | 0.665705% |

When both adjacent differences are normalized by the common truth norm, the fine/coarse ratio is 0.264255 (3.78-fold reduction). Adjacent differences shrink, but truth error remains around 8.43–8.47%; interior error rises slightly, and N160 J is slightly larger than N80. The comparison uses a fixed alpha, one seed, one field, a shared optimized anchor (explaining N80's tiny subsequent change), and a common grid that may not resolve finer features. The raw gradients are not mesh-independent stationarity measures. This is **practical single-case numerical consistency**, not an asymptotic convergence rate, independent-initialization test, or evidence that mesh size is irrelevant. No N320 solely on this evidence. F3/TV2 and N-specific alpha brackets were not run.

Sources: [N40](R2-D/N40-pilot/R2_D1_N40_Validation_2026-12-22.md), [N80](R2-D/N80-pilot/R2_D1_N80_Mesh_Comparison_2026-12-22.md), [N160 and final comparison](R2-D/N160-pilot/R2_D1_Three_Mesh_Validation_2026-12-22.md).

![Summary evidence: optimizer sensitivity and mesh consistency](R2_AD_summary.png)

*Figure 1. A: final observed forward convergence orders. B: seed-0 successive and reset TV2 restarts at alpha=1 (not equal-compute). C: C5 alpha=1 additional-seed errors. D: inverse whole-domain and interior errors on three meshes, with adjacent estimate differences shown separately. Plotted from the archived values above.*

## 6. Recommended manuscript changes (draft plan, not applied)

| Location | Proposed addition or correction | Supporting evidence |
|---|---|---|
| Methods / numerical model | Consolidated reference, inversion and evaluation discretization table; give N, dt, node versus interval convention, observations and regularizer scaling. Do not conflate spline grid with PDE mesh. | A, B, D0/D1; cross-check original reference settings in manuscript/deposit |
| Methods / numerical verification | Forward order table, derivative test design and pass counts, independent tangent audit; distinguish analytic reference and self-convergence. | A/B |
| Results / classical baseline | Preserve historical finite-budget comparator and report 40/120 differences, selected H1 vs TV2, and representative gradient diagnostics; report C1–C5 evidence separately including unfavorable results. | C |
| Results / mesh verification | Report D0 fixed-field forward sensitivity and D1 single-case inverse consistency separately; add compact N40/80/160 table and common-grid differences. | D |
| Discussion / limitations | State nonstationarity, missing historical noisy arrays, dependence on optimizer budget, single-case mesh scope, limited alpha bracket and regenerated noise. No claim against a fully converged classical solution. | A–D |
| Supplement / reproducibility | Link audit scripts, final CSVs and checkpoint hash manifests; include exact execution commands and missing-file inventory. | Section 8 |
| Abstract and conclusion | Preserve field- and architecture-dependent finite-budget conclusions. Remove any implication of universal neural superiority or identical realized compute. | C/D and historical comparisons |

### Suggested text for scientific integration

**Numerical verification.** The tested forward discretizations exhibit approximately second-order refinement in space and time over the investigated ranges. Discrete objective derivatives pass 72 reverse-mode finite-difference comparisons and 36 independent tangent comparisons in the tested cases. These checks support the numerical implementation but do not establish inverse optimization convergence.

**Finite-budget baseline.** Of 132 paired classical budget comparisons, 110 triggered at least one practical sensitivity threshold. At discrepancy-selected parameters the H1 results were substantially more robust than TV2; additional fixed-alpha TV2 restarts improved coefficient recovery but remained sensitive in all eight additional-seed cases. The original comparison is retained as a finite-budget study and the longer runs are distinct diagnostics, not substitutes at equal compute. No superiority over a converged classical solution is established.

**Mesh consistency.** In an F2 seed-1 H1 fixed-alpha pilot, adjacent reconstructed coefficient differences on a common 81×81 physical grid decreased from 0.604% to 0.160% as N increased from 40 to 80 to 160. Whole-domain errors remained 8.44%, 8.43% and 8.47%, respectively; both the discrepancy and the final finite-budget sensitivity screens passed at all three meshes. The shared-anchor single-case experiment supports practical consistency, not a general inverse mesh convergence rate.

## 7. Original simulated review: full concern-to-action map

The original 7 December JCP simulated review also addresses issues beyond the numerical workstream. The earlier saved revised-manuscript comparison already contains some edits to the abstract, resolution analysis, Holm-adjusted contrasts, realized computation cost and missing-data disclosure. Those changes are not assumed to be the latest Overleaf version and have not been independently reconciled line by line with it.

| Original concern (paraphrased) | Current response / remaining gate |
|---|---|
| Major 1: reference discretization, time/mesh sensitivity, directional derivative, termination | A/B pass; C gives negative/qualified evidence; D0/D1 limited pass. Add consolidated discretization table and state scope; retain caveats. |
| Major 2: separate calibrated steps from realized hardware costs; ensure v9 TV vs v10 TV2 distinction | Existing revised text distinguishes time-to-target from observed sessions. Still check a single cost ledger (hardware, budgets, actual time, error/fit, cohort). Same-device time-to-target curve optional if efficiency claims are limited. A–D diagnostics do not establish cross-model timing fairness. |
| Major 3: benchmark fairness and tuning provenance | Check primary vs exploratory families, selection chronology, equal tuning effort, learning-rate/Fourier sensitivity, seed counts, CIs and multiplicity. Seven wins alone do not establish Holm-adjusted significance. Do not mark as closed from A–D. |
| Major 4: independent reproduction | A–D add discrete replay and independent tangent checks; still verify raw-to-errors, saved-runs-to-table and inputs-to-figures routes for original study. List missing checkpoints/noisy arrays; no claim of full recovery. |
| Minor 1: consolidate timing narrative | Check current methods and supplemental ledger; eliminate repetition while preserving distinct cost metrics. |
| Minor 2: reconstruction montage | Check consistent color scale and retain an informative exception; avoid duplicate panels. |
| Minor 3: exploratory F2 result | Keep Holm-adjusted p=0.0625 adjacent to effect; distinguish exploratory from confirmatory. |
| Minor 4: license mapping and archive | Cite published DOI and check code/data license mapping against the frozen deposit; no new publication initiated. |

**Gate for Overleaf:** first approve this report's narrowed scientific claims. Then inspect and back up the live LaTeX; reconcile the old revised draft and each concern, add the evidence in Section 6, update references/figures and compile. Review all original cost/fairness/reproduction checks; perform independent language check only after scientific finalization. Current recommendation: ready to begin controlled manuscript integration after approval, not ready to declare all simulated-review concerns or submission closed.

## 8. Archive, provenance and reproducibility

This consolidated assessment reuses the already independent audits; it is not a new complete replay of every checkpoint. Original A/B raw evidence ZIP is incomplete as noted above; C1 recorded endpoint table checked, C2 independent evaluation retained; full checkpoint archives for early C1/C2 remain on Drive, not duplicated in this consolidated commit. No private Drive links or personal contact details included in the public report. Other stage archives are linked above.

- R2-C: reconstruct the seven-part original ZIP and include the five supplemental NPZ files before running the [verifier](R2-C/R2_C_verify_evidence.py) with NumPy and pandas from R2-C: `python R2_C_verify_evidence.py .`. Use the final top-level CSVs, not interim ZIP exports.
- C2: independent audit source in the evaluation; requires original reference, four C2 NPZ endpoints, two C1 source NPZ and endpoint CSV. Full audit not rerun here.
- C3–C5: in each corresponding directory run `sha256sum -c SHA256SUMS`, then `python R2_C3_verify_evidence.py checkpoints`, or corresponding C4/C5 verifier (NumPy/SciPy).
- D0: in R2-D run `python R2_D0_forward_preflight.py` with included reference inputs.
- D1: verify each N40/N80/N160 hash manifest and run its corresponding verifier from each pilot directory, preserving relative paths to reference solver, input files and sibling archives.
- All synthetic truth errors are evaluation only. Closure trials are line-search evaluations, not accepted iteration counts. Recorded times exclude some setup and GPU differences; they are not credit or same-device time-to-target estimates.
- Source snapshot: GitHub main commit c202911679d0eba9284e28d2a269a8015c892174 before this consolidation. The stage-specific earlier reports are preserved, including their superseded next-step recommendations.

**Final decision:** accept A and B within their tested scope; close C1–C5 as completed diagnostics, explicitly qualify unresolved TV2 optimizer sensitivity; accept D0 and close the single F2/H1 seed-1 D1 mesh pilot. Preserve the original benchmark, refrain from further GPU work unless separately justified, and proceed to controlled manuscript integration only after approval. No Overleaf change, GPU launch, DOI version change or submission occurred here.
