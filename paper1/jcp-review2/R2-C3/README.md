# Paper 1 — JCP preliminary review, R2-C3

**Computational completion: 2/2; independent CPU evidence audit: PASS; scientific convergence assessment: OPEN.** F2 passes the prespecified budget-sensitivity thresholds; F3 exceeds the coefficient-error-change threshold (1.086 percentage points versus 1.0). Both retain discrepancy feasibility. Neither run establishes stationarity.

The two C3 checkpoints and the two exact C2 source checkpoints, plus the endpoint CSV, are under `checkpoints/`. The notebook is the runnable protocol (clean, without cell outputs); the actual executed results are preserved in the original endpoint archives and CSV. See the [validation report](PIKAN_Paper1_JCP_R2_C3_Validation_2026-12-21.md).

## Reproduce the independent audit

Install NumPy and SciPy, then from this directory run:

```sh
sha256sum -c SHA256SUMS
python R2_C3_verify_evidence.py checkpoints
```

The independent CPU banded ADI solver checks the archived results, objective decomposition, coefficient errors and checkpoint provenance. It does not independently recompute gradient norms or prove convergence. No new GPU experiment is needed for the audit. R2-C4 and seed replication remain separate decisions. The original Zenodo deposit and Paper 2 remain unchanged.

This is an internal preliminary-review diagnostic, not an uninterrupted 840-iteration trajectory or an equal-compute benchmark. The archive is public; private Drive links have been omitted from the report copy.
