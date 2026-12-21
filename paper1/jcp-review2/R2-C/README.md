# Paper 1 — JCP preliminary review, R2-C

Completed experiment export (20 December 2026). The Drive checkpoint inventory contained 264 of 264 checkpoint files. This is computational completion, not a claim that the numerical results have passed scientific review.

## Files

- `PIKAN_Paper1_JCP_R2_C_Completed_2026-12-20.ipynb` — 214,729 bytes
- `closure_trials.csv` — 1,918,506 bytes
- `optimizer_endpoints.csv` — 59,872 bytes
- `budget_comparison.png` — 94,521 bytes
- `discrepancy_selection.csv` — 1,622 bytes
- `paired_budget_sensitivity.csv` — 27,657 bytes


## Full raw checkpoint archive

The original `JCP_R2_C_full_checkpoints_v1.zip` (27,198,826 bytes) is stored here as seven consecutive binary parts in `checkpoints/` because the transfer interface limits single request sizes. The source ZIP was tested successfully, and each Git blob SHA matched the corresponding local part. The original ZIP also remains on Google Drive.

To restore the byte-identical archive on Linux/macOS, from this directory run:

```sh
cat checkpoints/JCP_R2_C_full_checkpoints_v1.zip.part* > JCP_R2_C_full_checkpoints_v1.zip
sha256sum JCP_R2_C_full_checkpoints_v1.zip
unzip -t JCP_R2_C_full_checkpoints_v1.zip
```

Expected SHA-256: `0bc0cd44bcf8594c9d67cdc69ae37a9fa19c7d92f0c25800f459a63e90c3db10` (on macOS, use `shasum -a 256` if needed).

Paper 2 is unaffected.
