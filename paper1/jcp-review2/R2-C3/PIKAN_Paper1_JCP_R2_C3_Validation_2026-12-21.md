# Paper 1 — JCP R2-C3 independent validation
21 December 2026 | Internal preliminary review

**Evidence audit: PASS. Scientific closure: NOT MET.**

Two ordinary L-BFGS restart stages (F2/F3, seed 0, TV2 alpha=1, N=80, float64, 240 additional iterations, reset history) completed on NVIDIA L4, torch 2.14.1+cu130. This is a staged finite-budget diagnostic, not an uninterrupted 840-iteration trajectory or an equal-compute comparison.

## Independent checks
Both C3 endpoint archives and both C2 source archives were downloaded from Drive. The independent NumPy/SciPy banded ADI solver recomputed objective, normalized residual and TV2 penalty at all four endpoints with the archived clean observations and deterministic 1% RMS noise, bilinear interpolation, and the same discrete objective. Verified exact checkpoint SHA256 provenance against the notebook's expected source hashes; identity, 81x81 finite arrays, recovered diffusivity exp(clipped log diffusivity), coefficient errors, grid change, clamp fraction, CSV reconciliation, 492 closure trials (sequential, finite, objective decomposition, initial/final consistency), iteration counts, sensitivity and discrepancy flags. Relative scalar tolerance 1e-10, absolute 1e-11; array tolerance 1e-12. No failed assertions. Raw gradient values and optimization history were not independently recomputed; gradient reductions use recorded diagnostics. Closure trials are not necessarily accepted iterates. No new GPU experiment was started for the audit.

## Results
| Quantity | F2 | F3 |
|---|---:|---:|
| Initial J | 1.510592931051 | 1.404717922033 |
| Final J (CPU) | 1.509343172616 | 1.400390929971 |
| Final normalized chi-square (CPU) | 0.937229904273 | 0.955518449681 |
| Final TV2 penalty | 0.572113268343 | 0.444872480290 |
| Initial whole-domain error | 6.66785% | 5.79004% |
| Final whole-domain error | 6.32093% | 4.70424% |
| Error reduction (percentage points) | 0.34693 | 1.08580 |
| Final interior error | 6.88273% | 3.57325% |
| Relative objective reduction | 0.08273% | 0.30803% |
| Relative grid change | 0.86832% | 1.85136% |
| Initial raw gradient infinity norm | 0.00641360 | 0.00886695 |
| Final raw gradient infinity norm | 0.00192972 | 0.00585633 |
| Clamp fraction | 0 | 0 |
| Iterations | 240 | 240 |
| Closure evaluations | 249 | 243 |
| Wall time (s) | 398.96 | 379.44 |
| Prespecified sensitivity flag | False | True |

F2 passes all thresholds (objective change <=1%, error change <=1 percentage point, grid change <=2%); F3 exceeds the error threshold by 0.0858 percentage points only. Both remain discrepancy feasible (chi-square <=1). Both reached iteration cap and neither approaches the specified 1e-10 gradient tolerance. One F2 stage passing is not proof of convergence; F3 remains budget-sensitive. Cumulative F2 and F3 error reductions from original 120-budget results (10.7212% and 12.8206%) are roughly 41.0% and 63.3%, respectively; these are not equal-compute results.

## Recommendation
One targeted additional ordinary 240-iteration confirmation for F3 seed 0; consider F2 as well if requiring two consecutive stages below thresholds. Replicate on seeds 1 and 2 at truth-free discrepancy-selected alpha and next larger tested alpha, with predeclared stopping rules or explicit finite-budget qualifications. Do not select alpha based on truth error. R2-D mesh sensitivity follows after the optimizer effect is resolved or clearly qualified. Preserve original published results; do not claim convergence or rewrite the original comparisons.

## Provenance
- F2 source SHA256: d69ef54dc34d12c9ce3aa3bfbb196193fd4152ca466ad9a71b1b934655834a96
- F2 C3 SHA256: 44557b93f9af347f96e5e70e1d05301d22891aa83aecd924799fa5f75e381fb3
- F3 source SHA256: a0c9d052bbffe757d29d1910f8d34e2e050785fd8e92ab0093b30c1a05f0c750
- F3 C3 SHA256: c6acf585a7e4bd4f979310f66ac85b934aed831d1f31c3d2f73e26b6e3011aa5
- Reproduce with R2_C3_verify_evidence.py, original_reference.py and PIKAN_Paper1_JCP_R2_C3_Confirmation.ipynb in the working directory; pass a directory containing both C2 and both C3 NPZ files (original names) and confirmation_endpoints.csv.
