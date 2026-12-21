# Paper 1 — JCP preliminary review, R2-C

**Computational completion: 264/264. Scientific decision (21 December 2026): OPEN.** 110/132 paired budget comparisons triggered at least one prespecified diagnostic threshold. See the [scientific audit](PIKAN_Paper1_JCP_R2_C_Scientific_Audit_2026-12-21.md) and [extension pilot notebook](PIKAN_Paper1_JCP_R2_C_TV2_Extension_Pilot.ipynb) (prepared, not GPU executed).

The completed notebook and final CSVs/plot in this directory are the authoritative experiment exports. `R2_C_verify_evidence.py` independently reconciles all 264 checkpoints and 22,347 closure evaluations, 132 paired comparisons and 12 discrepancy-selection records. Run `python R2_C_verify_evidence.py .` here with NumPy and pandas installed.

## Checkpoints

The original Drive ZIP (27,198,826 bytes) is stored as seven consecutive binary parts in `checkpoints/`. It is byte-valid but contains only 259 of 264 NPZ files and two interim CSVs. The final five NPZ files are stored separately under `checkpoints/supplemental/`. Both are required for the complete 264-stage archive. Do not mistake the interim CSVs inside the ZIP for the final top-level CSVs.

Reconstruct the original ZIP on Linux/macOS:

```sh
cat checkpoints/JCP_R2_C_full_checkpoints_v1.zip.part* > JCP_R2_C_full_checkpoints_v1.zip
sha256sum JCP_R2_C_full_checkpoints_v1.zip
unzip -t JCP_R2_C_full_checkpoints_v1.zip
```

Expected SHA-256: `0bc0cd44bcf8594c9d67cdc69ae37a9fa19c7d92f0c25800f459a63e90c3db10` (use `shasum -a 256` on macOS if necessary). Extract into a separate directory and combine its NPZ files with the supplemental NPZ files. The audit script can also read the parts directly without reconstruction. Paper 2 and the published Zenodo version are unchanged.
