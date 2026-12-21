# Paper 1 — JCP R2-C5 independent scientific validation
21 December 2026 | Internal preliminary review

**Computational completion 8/8; evidence audit PASS; practical budget-sensitivity diagnostic FAIL (8/8 flagged); R2-C scientific closure remains open or must be explicitly qualified.**

## Protocol and evidence
Eight ordinary L-BFGS fixed-alpha warm restarts with history reset, N=80, float64, TV2 epsilon=0.01, noise seeds 1 and 2, fields F2/F3, 240 additional iterations after the original 120-budget checkpoint. All C5 runs were on NVIDIA L4 (Torch 2.14.1+cu130); this is not an uninterrupted 360-iteration trajectory or an equal-compute benchmark. All eight original source archives and eight extended archives and both CSVs were downloaded from Drive. Colab showed completion and disconnected runtime.

Independent NumPy/SciPy banded ADI recomputation checked all 16 endpoints, objective J, normalized chi-square, TV2 penalty, logarithmic diffusivity mapping, error and interior error, clamp fraction, source SHA256 linkage, protocol, baseline constants, CSVs, all 1936 C5 closure trials, and all four pair selection rows. Scalar tolerances rtol 1e-10 / atol 1e-11; arrays 1e-12. Recorded gradient norms not independently recomputed; closure trials are not necessarily accepted iterations.

## Results
| Field | Seed | Alpha | Original error % | Extended error % | J decrease % | Grid change % | Final chi-square | Flag |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| F2 | 1 | 1 | 10.483 | 7.824 | 2.121 | 3.796 | 0.916228 | True |
| F2 | 1 | 3.162 | 12.428 | 10.760 | 5.801 | 4.017 | 1.053458 | True |
| F2 | 2 | 1 | 10.430 | 7.926 | 2.158 | 4.155 | 0.971568 | True |
| F2 | 2 | 3.162 | 12.346 | 10.431 | 6.206 | 4.462 | 1.112601 | True |
| F3 | 1 | 1 | 11.683 | 6.626 | 7.912 | 6.956 | 0.901698 | True |
| F3 | 1 | 3.162 | 16.805 | 10.528 | 17.402 | 9.217 | 1.015996 | True |
| F3 | 2 | 1 | 12.586 | 7.093 | 8.985 | 7.613 | 0.931615 | True |
| F3 | 2 | 3.162 | 17.175 | 10.703 | 17.843 | 9.128 | 1.055077 | True |

All eight cases hit the iteration cap and all three sensitivity thresholds individually: objective improvement >1%, whole-domain coefficient error change >1 percentage point and relative grid change >2%. All eight decreased J and truth error, but final raw gradient infinity norms remain far above 1e-10. No clamp activation. All four alpha=1 cases remain discrepancy-feasible; all four alpha=sqrt(10) cases remain infeasible. The selected alpha is unchanged **within the tested pair only**; other alpha values were not extended. Selection did not use truth error.

## Interpretation and recommendation
C3/F2 and C4/F3 seed-0 single-stage passes do not generalize to the additional seeds at this earlier budget. C5 documents a persistent finite-budget optimizer effect, particularly for the sharp-interface F3. Avoid an optimizer-convergence claim or using extended results as an equal-compute replacement. Recommend closing C5 as a completed diagnostic with negative sensitivity result; keep overall R2-C convergence open, or explicitly qualify the finite-budget result in the manuscript before proceeding to R2-D mesh sensitivity. Further GPU work requires a separately defined stopping rule and authorization rather than open-ended restarts. Paper 2 and published Zenodo deposit unchanged.

## Reproducibility
Run from the archive directory: `sha256sum -c SHA256SUMS` then `python R2_C5_verify_evidence.py checkpoints` (NumPy/SciPy). Source hashes are contained in the extended NPZ records; SHA256SUMS covers all archived files except itself.
