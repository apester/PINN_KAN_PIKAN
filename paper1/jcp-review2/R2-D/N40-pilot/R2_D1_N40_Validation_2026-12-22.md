# Paper 1 — JCP preliminary Review 2: R2-D1 N40 pilot validation
22 December 2026 | Internal pre-submission work

**Disposition: N40 completed and independently verified; final restart below the pre-specified sensitivity thresholds. Recommend one N80 F2/H1/seed1 pilot with unchanged alpha/dt/initialization protocol, after explicit GPU authorization. N160, other fields and alpha brackets remain deferred.**

## Protocol and evidence
F2, seed 1, H1, N=40 (41×41 nodes), common evaluation grid 81×81, fixed N80-selected alpha=1, dt=0.002, float64, restarted L-BFGS budgets 40 and 120, independent optimizer history. NVIDIA L4. Actual iteration counts 40 and 101 (closure evaluations 41 and 151). Notebook GPU preflight passed, directional derivative relative error 1.49e-9, below 1e-5 tolerance. Peak allocated memory 0.0538 GiB; optimization times 75.77 and 251.88 s (327.65 s total, excluding connection and preflight; not a billing estimate).

| Metric | Stage 1 | Stage 2 |
|---|---:|---:|
| Objective J | 1.5301977080 | 1.5301929449 |
| Normalized discrepancy chi² | 0.9881052970 | 0.9882119512 |
| H1 regularizer | 0.5420924110 | 0.5419809937 |
| Whole common-grid relative coefficient error | 8.400809% | 8.444693% |
| Interior relative coefficient error | 8.454027% | 8.483508% |
| Gradient infinity norm | 1.33622e-4 | 1.63067e-7 |
| Objective improvement relative to stage start | 1.336192% | 0.0003113% |
| Coefficient error change vs stage start (percentage points) | -0.060322 | +0.043884 |
| Relative common-grid change vs stage start | 0.603857% | 0.058661% |
| Discrepancy feasible (chi² <= 1) | yes | yes |
| Sensitivity flag | true | false |
| Clamped-node fraction | 0 | 0 |

## Independent evidence validation
Both Drive checkpoint SHA-256 values match downloaded bytes; ZIP CRC checks passed. The CPU NumPy/SciPy banded ADI solver independently regenerated seed-1 data, verified original N80 anchor SHA-256, resampled the physical anchor, verified both previous-state hashes, key and budget, finite arrays, common-grid interpolation, objective components, errors, sensitivity flags, discrepancy feasibility and trace arithmetic. Maximum absolute CPU vs recorded objective-component deltas: 8.88e-16 and 5.55e-16. Both stages passed. GPU gradient norms and derivative test are recorded from the run, not independently recomputed in this CPU replay. Run `python R2_D1_verify_evidence.py` from this archive (requires the parent R2-D reference solver, forward-preflight module and inputs). Verify file hashes with `sha256sum -c SHA256SUMS`.

## Interpretation and next gate
The first-stage sensitivity flag was true because objective reduction exceeded 1%; the second-stage flag is false because objective reduction, change in coefficient error and field difference are all below 1%, 1 percentage point and 2%, respectively. The final gradient norm is about 819 times smaller than stage 1. The slight increase in truth error is not an optimization failure: truth error was not the objective or alpha-selection criterion. The frozen initial discrepancy (1.019623) crossed to a feasible value at N40 after optimization. This is a practical within-grid sensitivity pass, not an inverse mesh-convergence demonstration, not proof of global convergence, and not an equal-compute benchmark. Do not select alpha from truth error or claim neural superiority. Preserve original Zenodo deposit and Paper 2. Compare N80 final common-grid field and errors with N40 only after the N80 preflight and both stages pass validation; report within-grid sensitivity separately. No automatic sweep.
