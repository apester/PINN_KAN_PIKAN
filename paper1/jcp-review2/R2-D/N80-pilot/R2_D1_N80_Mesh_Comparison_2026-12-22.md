# Paper 1 — JCP preliminary Review 2: R2-D1 N80 validation and two-mesh comparison
22 December 2026 | Internal pre-submission work

**Disposition: The F2/H1 seed-1 N40 and N80 fixed-alpha pilots are complete and independently validated. Both final restarts pass practical within-grid sensitivity thresholds. This supports a qualified two-mesh consistency observation, not proof of inverse mesh convergence. No additional GPU run has been launched.**

## Controlled protocol
F2, seed 1, H1, alpha=1 (selected at N80 previously by the truth-free discrepancy rule), common dt=0.002, identical data and sensor coordinates, float64, common physical initialization from the archived N80 anchor (bilinear resampling of log coefficient), evaluation on 81×81 physical grid. Restarted L-BFGS budgets 40 and 120, independent optimizer history. NVIDIA L4. N80 initialization is already the optimized N80 anchor; therefore the near-zero restart improvement is expected and cannot be generalized to independent initializations. No equal-compute claim.

## N80 checkpoint validation
| Metric | Stage 1 | Stage 2 |
|---|---:|---:|
| J | 1.512904457742 | 1.512904457581 |
| chi² | 0.972482884831 | 0.972482892098 |
| H1 regularizer | 0.540421572911 | 0.540421565483 |
| Whole common-grid error | 8.430084% | 8.430012% |
| Interior error | 8.594890% | 8.594842% |
| Gradient infinity norm | 1.97806e-7 | 6.93558e-8 |
| Relative objective improvement | 1.07401e-8 | 1.06535e-10 |
| Error change (percentage points) | -0.00060841 | -0.00007227 |
| Relative field change | 0.00153619% | 0.00011916% |
| Sensitivity flag | false | false |
| Discrepancy feasible | yes | yes |
| Actual iterations / closure evals | 40 / 49 | 99 / 150 |
| Optimization seconds | 93.49 | 257.58 |
| Peak allocated GiB | 0.17974 | 0.17984 |

GPU preflight passed: directional derivative relative error 3.9723e-6 <= 1e-5; CPU/GPU objective parity required by the audited executable. The gradient and derivative records were not independently recomputed on CPU. No clamped nodes. Runtime 351.07 s excluding setup/preflight; no billing-unit inference.

Both Drive hashes matched bytes, NPZ CRC/finite arrays passed. CPU banded ADI independently regenerated data, verified original anchor and previous-state hash chain, checked full/interior errors and common-grid interpolation, recomputed all objective components and changes, flags, discrepancy feasibility and trace arithmetic. Maximum CPU-vs-recorded component absolute differences: 4.44e-16 and 3.33e-16. Both checkpoints passed. Run `python R2_D1_N80_verify_evidence.py` from this folder; it uses the parent R2-D reference solver, forward-preflight module and inputs, and sibling N40-pilot archive. Verify file hashes with `sha256sum -c SHA256SUMS`.

## Final two-mesh comparison
| Metric | N40 | N80 |
|---|---:|---:|
| J | 1.530192944905 | 1.512904457581 |
| chi² | 0.988211951190 | 0.972482892098 |
| H1 regularizer | 0.541980993715 | 0.540421565483 |
| Whole relative coefficient error | 8.444693% | 8.430012% |
| Interior relative coefficient error | 8.483508% | 8.594842% |
| Final restart field change | 0.058661% | 0.000119% |
| Final restart sensitivity flag | false | false |

The relative common-grid field difference ||D40-D80||₂/||D80||₂ is 0.603840%; interior difference with the analogous normalization is 0.532411%. Relative to truth norm, full-grid difference is 0.603132%. Whole coefficient error decreased by 0.014681 percentage points while interior error increased by 0.111333 percentage points. Both discrepancy values are below 1. A lower discretized objective at N80 is not evidence that the underlying continuous inverse problem is solved more accurately. The two meshes yield similar reconstructions under this single fixed-alpha, shared-anchor configuration; no monotonic interior improvement, global optimum, robustness to seeds, or asymptotic convergence is established.

D0 forward checks indicate N80 is closer to N160 than N40 (for the frozen F2 H1 field, forward differences normalized by observation noise were 0.04672 vs 0.21473). D1 inverse comparison is not equivalent to D0 forward comparison. A third mesh would permit a more informative refinement check; N160 is not approved by this closure and requires a separate actual-mesh GPU preflight and resource authorization. Alpha-bracket and seed replication are also separate decisions. Preserve original Zenodo deposit and Paper 2.

## Proposed manuscript wording (qualified, not inserted)
For the F2 seed-1 H1 fixed-alpha pilot, the N=40 and N=80 reconstructed coefficients, evaluated on the same 81×81 grid, differed by 0.60% relative to the N=80 estimate. The full-grid relative errors were 8.44% and 8.43%, respectively, while both normalized discrepancies were below unity. Additional L-BFGS restarts produced below-threshold changes on both meshes. These results suggest practical two-mesh consistency for this particular shared-anchor configuration, not general inverse mesh convergence or equal-compute performance.
