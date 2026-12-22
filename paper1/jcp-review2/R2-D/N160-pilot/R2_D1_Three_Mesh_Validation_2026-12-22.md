# Paper 1 — JCP preliminary Review 2: R2-D1 three-mesh validation
22 December 2026 | Internal pre-submission work

**Disposition: The F2/H1 seed-1 fixed-alpha inverse pilot at N=40, 80 and 160 is computationally complete; all six stage endpoints independently validated. The final restart passes the pre-specified practical sensitivity screen at each level. The adjacent-grid coefficient difference decreases under refinement. Close this single-case mesh diagnostic as qualified evidence; no general inverse mesh convergence or equal-compute claim.**

## Protocol and N160 evidence
F2, seed 1, H1, alpha=1 (selected previously at N80 by truth-free discrepancy rule), identical noisy observations and physical sensors, common dt=0.002, float64, initialization from the same N80 optimized anchor, resampled in log-coefficient space. Evaluation grid 81×81. Independent L-BFGS restart histories, budgets 40 and 120. NVIDIA L4. No automatic sweep.

| Metric | Stage 1 | Stage 2 |
|---|---:|---:|
| J | 1.513439399661 | 1.513429385690 |
| chi² | 0.971819420796 | 0.971900988578 |
| H1 regularizer | 0.541619978864 | 0.541528397112 |
| Whole relative coefficient error | 8.474032% | 8.470817% |
| Interior error | 8.662170% | 8.668255% |
| Gradient infinity norm | 5.58170e-5 | 1.39165e-6 |
| Relative objective improvement | 0.172615% | 0.00066167% |
| Coefficient error change (percentage points) | +0.0433391 | -0.00321531 |
| Relative common-grid change | 0.134753% | 0.056097% |
| Sensitivity flag | false | false |
| Discrepancy feasible | yes | yes |
| Actual iterations / closure evals | 40 / 42 | 120 / 127 |
| Optimization seconds | 77.67 | 224.57 |
| Peak allocated GiB | 0.76531 | 0.77346 |

N160 actual-mesh GPU preflight passed: directional derivative relative error 8.3376e-9 (tolerance 1e-5), peak allocation 0.75580 GiB. CPU/GPU parity required by the executable. No clamped nodes. Final stage used the full 120-iteration budget; below-threshold change is not a stationarity or global-convergence guarantee. Runtime 302.24 s excluding mount, setup and preflight; not a billing estimate.

Both checkpoint SHA-256 values matched Drive metadata, ZIP CRC and finite arrays passed. CPU NumPy/SciPy banded ADI independently regenerated data and checked source anchor, previous-state hash chain, key, budget, common-grid interpolation, objective components and changes, coefficient errors, feasibility, sensitivity flags, clamp fraction, and trace arithmetic. Maximum CPU-vs-recorded component absolute differences: 8.88e-16 and 4.44e-16. Both checkpoints passed. GPU gradient norms and derivative test are recorded from the run, not independently recomputed on CPU. Run `python R2_D1_N160_verify_evidence.py` from this folder; it uses the parent R2-D reference solver, forward-preflight module and inputs, and sibling N40-pilot/N80-pilot archives. Run `sha256sum -c SHA256SUMS`.

## Final three-mesh comparison
| Metric | N40 | N80 | N160 |
|---|---:|---:|---:|
| J | 1.530192944905 | 1.512904457581 | 1.513429385690 |
| chi² | 0.988211951190 | 0.972482892098 | 0.971900988578 |
| Regularizer | 0.541980993715 | 0.540421565483 | 0.541528397112 |
| Whole relative error | 8.444693% | 8.430012% | 8.470817% |
| Interior relative error | 8.483508% | 8.594842% | 8.668255% |
| Final restart field change | 0.058661% | 0.000119% | 0.056097% |
| Discrepancy feasible | yes | yes | yes |
| Final sensitivity flag | false | false | false |

Pairwise common-grid relative estimate difference ||Da-Db||₂/||Db||₂:
| Pair | Full grid | Interior | Full normalized by truth norm |
|---|---:|---:|---:|
| N40 → N80 | 0.603840% | 0.532411% | 0.603132% |
| N80 → N160 | 0.159701% | 0.154574% | 0.159381% |
| N40 → N160 | 0.738097% | 0.665705% | 0.736616% |

The truth-norm-normalized successive difference ratio is 0.264255, i.e. a 3.78-fold reduction for one mesh halving pair. This is compatible with improved mesh consistency, not sufficient to estimate a reliable asymptotic convergence order. The common evaluation grid does not resolve all fine-grid features. Whole coefficient error remains around 8.43–8.47%, while interior error increases from 8.48% to 8.67%. The N160 objective is slightly larger than N80, and the final N160 gradient is not directly comparable across mesh dimensions. No monotonic truth-error improvement is established. A shared, previously optimized N80 initialization and fixed alpha favor similar estimates; no independent initializations, different regularization strengths, or seeds were tested in D1. These results do not demonstrate that mesh resolution is irrelevant, nor do they establish global optimality, a mesh-independent stationarity criterion, or superiority of the neural method. D0 forward controls are distinct and independently support forward spatial sensitivity; fixed dt is justified only by tested temporal changes.

## Scientific decision
Close R2-D1 as a successful finite-budget, fixed-alpha, three-mesh diagnostic for F2/H1 seed 1. No N320 run is recommended solely from this evidence. Evaluate the remaining journal-review gaps before spending GPU units on alpha brackets or other fields/seeds. Preserve original equal-compute results, published Zenodo deposit, and Paper 2. No manuscript edit or new journal submission performed.

## Proposed manuscript text
For the F2 seed-1 H1 fixed-alpha inverse pilot, the N=40, 80 and 160 reconstructions were evaluated on the same 81×81 physical grid. The relative adjacent-grid differences, normalized by the finer-grid estimate, decreased from 0.604% to 0.160%. Full-domain coefficient errors remained 8.44%, 8.43% and 8.47%, respectively; normalized discrepancies remained below unity. The additional L-BFGS restarts produced below-threshold changes on all three grids. These findings support practical mesh consistency for this particular finite-budget shared-anchor configuration, but do not establish general inverse mesh convergence or a convergence rate.
