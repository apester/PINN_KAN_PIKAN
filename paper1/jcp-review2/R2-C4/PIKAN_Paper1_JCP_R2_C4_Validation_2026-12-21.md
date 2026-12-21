# Paper 1 — JCP R2-C4 independent scientific validation
21 December 2026 | Internal preliminary review

**R2-C4a evidence audit: PASS. F3 seed-0 practical budget-sensitivity confirmation: PASS for this single stage. R2-C scientific closure: OPEN.**

One ordinary L-BFGS restart (F3, seed 0, TV2 alpha=1, N=80, float64, 240 additional iterations, reset history) completed on NVIDIA L4 with Torch 2.14.1+cu130. This is a staged finite-budget diagnostic, not an uninterrupted 1080-iteration trajectory or an equal-compute benchmark. F2 was not rerun.

## Independent validation
The actual C4 endpoint and CSV were downloaded from Google Drive; the exact previously audited C3 source was reused. The independent NumPy/SciPy banded ADI forward solver recomputed objective, normalized residual and TV2 penalty at both endpoints with archived clean observations, deterministic 1% RMS noise, bilinear interpolation and the same discrete objective. Verified the expected source SHA256, protocols, field/seed/alpha/method identity, 81x81 finite arrays, diffusivity exp(clipped log diffusivity), coefficient errors, grid change, clamp fraction, CSV reconciliation, 249 closure trials (sequential, finite, objective decomposition and initial/final consistency), iteration counts, sensitivity and discrepancy flags. Relative scalar tolerance 1e-10, absolute 1e-11; array tolerance 1e-12. All assertions passed. Raw gradients and optimizer history were not independently recomputed; gradient reductions use recorded diagnostics. Closure trials are not necessarily accepted iterates. No new GPU experiment was started by this audit.

## Results
| Quantity | C3 baseline | C4 endpoint |
|---|---:|---:|
| J (CPU) | 1.400390929971 | 1.399842511839 |
| Normalized chi-square | 0.955518449681 | 0.955210344089 |
| TV2 penalty | 0.444872480290 | 0.444632167750 |
| Whole-domain coefficient error | 4.70423748% | 4.63889008% |
| Interior error | 3.57325351% | 3.44169741% |
| Raw gradient infinity norm | 0.0058563273 | 0.0012788373 |
| Clamp fraction | 0 | 0 |

Additional iterations: 240; closure evaluations: 249; recorded optimization wall time: 406.0736 s (6.77 min).
Objective reduction: 0.03916% (threshold 1%); coefficient error reduction: 0.06535 percentage points (threshold 1 point); relative grid change: 0.53522% (threshold 2%). All three predefined sensitivity criteria pass. Discrepancy feasibility remains unchanged (chi-square <=1). Raw gradient norm decreased by about 78.16%; the iteration cap was reached, not the gradient tolerance 1e-10.

## Interpretation and decision
F3 seed-0 now passes the single-stage practical budget-sensitivity diagnostic after failing the coefficient error criterion in C3. F2 seed-0 passed C3. This demonstrates reduced stage-to-stage sensitivity in these examples, not convergence, uniqueness, asymptotic stationarity or robust performance across seeds. If requiring two consecutive below-threshold stages, neither case currently establishes that stronger requirement.

Recommend moving to the prespecified R2-C5 seed-1/2 replication at truth-free discrepancy-selected alpha and next larger tested alpha, with finite budget, fixed observations and checkpoints. No more seed-0 extensions at this time unless the stronger two-stage criterion is adopted. Keep extended runs separate from original equal-compute comparisons. R2-D mesh sensitivity follows once the optimizer effect is resolved or clearly qualified. Do not select alpha using truth error. The published Zenodo deposit and Paper 2 remain unchanged.

## Provenance
- C3 source SHA256: c6acf585a7e4bd4f979310f66ac85b934aed831d1f31c3d2f73e26b6e3011aa5
- C4 endpoint SHA256: 9e4dcacd8e84e0d41093a62c27d0c0368e28b01e47b246fb28dacb49b30607e9
- CSV SHA256: ddf364a72a74437d126421968eae032809090b0aacb827938b75f314f42c8bd4
- Reproduce with R2_C4_verify_evidence.py, original_reference.py and PIKAN_Paper1_JCP_R2_C4_F3_Confirmation.ipynb in the working directory. Pass the directory containing the C3 and C4 NPZ archives with their original filenames and confirmation_endpoints.csv.
