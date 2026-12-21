# Paper 1 — JCP preliminary Review 2: R2-C scientific audit
**21 December 2026 | Internal pre-submission review | Decision: OPEN (optimizer sensitivity)**

## 1. Scope and evidence integrity

The full N=80, float64 classical inverse optimization audit completed all 264 stages: F2 (two anomalies) and F3 (sharp interface), seeds 0–2, H1 and smoothed TV2 (epsilon 0.01), 11 descending alpha values (10 to 0.0001), and 40 versus 120 L-BFGS iterations per stage. Noise is reproducibly regenerated at 1% RMS, not asserted to reproduce the historical realization. Both budget paths start at log(0.5) and warm-start successive alphas independently. The 264 stages used L4 (66), A100 40 GB (113) and A100 80 GB (85) with recorded Torch 2.14.1+cu130; device changes are not assumed bitwise equivalent.

- Independently read 264 unique NPZ checkpoints and checked protocol, finite 81x81 arrays and correspondence between raw log coefficients and clipped exponentiated diffusivity.
- Independently reconciled 264 endpoint rows, 22,347 closure evaluations, 132 paired budget comparisons and 12 discrepancy-selection records with the checkpoint data. All matched within numerical comparison tolerances (1e-12 relative and absolute).
- All final objectives are nonincreasing from their respective stage initial objective. No mismatch between closure count and trace length. Closure evaluations are line-search trials, not accepted iterates. All 264 stages reached their iteration budget. Maximum clamp fraction 0.3353%.
- Archive correction: the source ZIP contains 259 NPZ files and two interim CSVs, because the notebook final archive cell encountered an unsupported Google Docs pause marker. The ZIP is byte-valid but not the complete experiment on its own. The last five F3/seed 2/TV2/120-budget stages (alpha06–10) were recovered directly from Drive. The final CSV exports are separate from the interim versions in the ZIP. GitHub now retains the original seven-part ZIP and separate supplemental NPZ files; use the final top-level CSVs.

## 2. Prespecified comparison criteria

A pair is flagged if absolute relative objective change exceeds 1%, absolute change in relative coefficient error exceeds 1 percentage point, or relative difference between reconstructed diffusivity grids exceeds 2%. Discrepancy selection uses the largest tested alpha with normalized misfit chi2 <= 1, without ground truth. These are diagnostic flags, not mathematical convergence proofs.

| Field / penalty | Flagged pairs / 33 | Objective flag | Error flag | Grid flag |
|---|---:|---:|---:|---:|
| F2 H1 | 22 | 6 | 19 | 22 |
| F2 TV2 | 33 | 27 | 32 | 33 |
| F3 H1 | 22 | 9 | 18 | 22 |
| F3 TV2 | 33 | 29 | 33 | 33 |
| Total | 110 / 132 | 71 | 102 | 110 |

Threshold counts overlap. Higher budget lowers the objective at all 132 comparisons (median 1.255% relative improvement, range 0.0246–28.10%). However, the median field change is 7.312%. Coefficient error improves in 73 comparisons and worsens in 59. Lower objective does not imply better coefficient identification. At alpha=0.0001 the F2 seed 0 TV2 relative coefficient error increases from 32.37% to 190.79% despite an objective decrease of 6.36%; the grid changes by 158.45%. This demonstrates strong weak-regularization sensitivity in this setting; it does not prove a global optimization mechanism or instability of the PDE.

## 3. Truth-free discrepancy-selected results

All 12 paths attain the criterion at both budgets. Selection is unchanged for all H1 and F2 TV2 paths; all three F3 TV2 paths shift from alpha=0.316228 to 1.0 at 120 iterations.

| Field / penalty | Median relative D error, 40 | Median relative D error, 120 | Selection changes / 3 |
|---|---:|---:|---:|
| F2 H1 | 9.014% | 8.376% | 0 |
| F2 TV2 | 14.866% | 10.483% | 0 |
| F3 H1 | 8.369% | 8.045% | 0 |
| F3 TV2 | 18.946% | 12.586% | 3 |

At the 120-budget discrepancy-selected alpha, all six H1 comparisons pass the prespecified sensitivity thresholds (relative objective changes 0.0265–0.1238%, coefficient field changes 0.794–1.261%). All six TV2 comparisons fail at least one threshold, with same-alpha objective improvements 11.24–21.70% and grid changes 6.46–11.46%. This limited H1 result does not close the full alpha sweep.

## 4. Stationarity and decision

Raw gradient infinity norm medians across the full sweep are 1.166e-3 (40) and 6.44e-4 (120). No endpoint meets the configured gradient tolerance 1e-10. At selected alphas, H1 gradient norms are approximately 3e-6 to 9e-6; TV2 approximately 0.0191 to 0.0203. The optimizer exhausted its budget in every stage; this is not evidence of stationarity. Raw gradient norms depend on discretization, objective scaling, and clamping; do not compare them across meshes as a universal convergence criterion.

**Decision:** computational completion and reproducibility PASS; full R2-C scientific closure NOT MET. H1 selected designs show promising practical robustness; TV2 requires further optimization investigation and potentially correction or explicit limitation of baseline claims. Do not present KAN superiority over a demonstrably underoptimized classical baseline. Do not retroactively change equal-compute results: separate convergence verification (unequal diagnostic budgets) from fixed-compute comparisons.

## 5. Next experiment and R2-D dependency

1. **R2-C extension pilot:** F2 and F3, seed 0, TV2, alpha=10, 3.16227766, 1, 0.31622777. Start each fixed-alpha diagnostic from its 120-budget raw log-coefficient checkpoint and restart L-BFGS for up to 240 additional iterations using the same N=80 float64 objective, alpha, smoothing, data and bounds. Record actual iterations, closures, GPU/device, objective, normalized misfit, gradient norm, clamp fraction, and coefficient change. This is a fixed-alpha warm restart with reset optimizer history, not equivalent to an uninterrupted 360-iteration continuation. Compare it to the original 120 stage using existing thresholds; monitor loss of discrepancy feasibility and objective increases. Restrict the first pilot to two fields before extending all seeds.
2. If material changes persist, investigate line search, objective scaling and conditioning, independent initialization and a fresh longer continuation path with fixed identical seeds. Extend the full set of material comparisons before declaring global R2-C closure; if weak-alpha regimes remain sensitive, explicitly document them and narrow conclusions only with justification. Never use ground-truth error to select alpha.
3. For budget planning, original 120-budget stages had median runtime 206.5 s across mixed GPUs. Eight additional 240-iteration stages would nominally take ~55 minutes at that historical rate, excluding overhead and device differences. This is not a GPU credit estimate or a guarantee. A100 is preferable if available; validate consistency and checkpoint after each alpha. No new GPU runtime was started by this audit.
4. **R2-D (inverse mesh sensitivity):** after resolving or explicitly limiting the optimizer issue, compare classical inverse solutions on aligned grids (candidate N=40,80,160; confirm resource feasibility) using the same physical sensor coordinates, noise arrays, truth-free alpha rule, consistent discrete regularizer scaling, and independently verified forward time stepping. Interpolate each solution to a common 81x81 evaluation grid and report whole-domain/interior coefficient errors, normalized misfit, selected alpha, gradient/optimizer diagnostics, and field-to-field differences. Keep optimization error and mesh effects distinct. This is a proposed design, not a completed run.

The manuscript and published Zenodo version are unchanged; add numerical validation text after the remaining experiments and scientific review. This is an internal JCP pre-submission review, not external peer review.
