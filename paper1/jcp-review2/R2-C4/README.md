# Paper 1 — JCP preliminary review, R2-C4

Computational completion 1/1; independent CPU audit PASS; all three single-stage sensitivity thresholds PASS for F3 seed 0. Overall R2-C remains open for replication.

The clean runnable notebook and actual original C4 endpoint and CSV are archived together with the exact C3 source checkpoint. See the [validation report](PIKAN_Paper1_JCP_R2_C4_Validation_2026-12-21.md).

## Reproduce the audit

With NumPy and SciPy installed, from this directory run:

```sh
sha256sum -c SHA256SUMS
python R2_C4_verify_evidence.py checkpoints
```

No GPU needed. The audit does not independently recompute gradients or prove convergence. R2-C5 replication and R2-D remain subsequent steps. This diagnostic is not an uninterrupted optimizer trajectory or equal-compute comparison. Earlier results and the Zenodo deposit are unchanged.
