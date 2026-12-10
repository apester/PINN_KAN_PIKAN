# Paper 2 — Discrepancy-controlled training of physics-informed KANs for inverse problems at high noise

Authors: A. Pester (BUE), M. Muttardi (AUC), F. Andrès (NII). Working draft; the live version is the Overleaf project
"Paper 2 – Discrepancy-controlled PIKANs at high noise".

## manuscript/
`main.tex`, `references.bib` and the two images used in Figure fig:fields, exported from Overleaf on 10 Dec 2026
(identical to the Overleaf files at that time, checked by SHA-256). Class: `elsarticle`; needs `pgfplots` (groupplots).
Sections 1–5 drafted; Sections 6–8 wait for the v19 runs.

## outline/
The paper outline (Word export of the Claude doc).

## analysis/  (CPU only, no new training)
The scripts read the saved results of the companion study from `Colab/Pikan/v10/results` and find that folder themselves
(`pikan_paths.py`): by default it is the `Colab/Pikan` folder that contains this `paper2` folder, so they run unchanged from
Google Drive on the Mac or in Colab (`python paper2/analysis/early_stopping/stop2.py "range(7)"`). From a GitHub clone set
`PIKAN_ROOT` to your `Colab/Pikan` folder. Outputs (`*.json`, images) are written next to each script. The `darcy` scripts need
no data.

| Folder | What | Used in |
|---|---|---|
| `early_stopping/stop2.py` | Discrepancy-based early stopping on the saved histories (trailing median of 3, tau = 1); reproduces the v14 3-seed table exactly, then all 7 seeds | Sec. 4.2, Table tab:stopping |
| `early_stopping/full.py` | Paired comparisons of the stopped KAN with H1 (7 seeds) | Sec. 4.2 |
| `early_stopping/pen.py` | v15 penalty on log D: weight trajectory, cap hits, misfit at the cap | Sec. 4.3 |
| `forward_misfit/` | Forward solves (N = 160) with the 42 recovered coefficients; misfit ratio of the state network vs. the forward solution (`rho_rows.json`) | Sec. 4.4, Figure fig:rho |
| `darcy/darcy.py` | Cell-centred second-order FV solver for -div(k grad p) = 0, two pressure-drop experiments, flow rates | Sec. 3.2 |
| `darcy/checks.py` | Grid convergence (80–640) and angle between grad p1 and grad p2 (`checks.json`) | Sec. 3.2 |
| `darcy/data.py` | Noisy data, flow-rate noise 1 %, misfit at the true permeability (`data_check.json`) | Sec. 3.2 |
| `darcy/make_field_pngs.py` | The two colour maps of Figure fig:fields | Sec. 3.1 |

`forward_misfit/libnp.py` is the numpy part of `pikan_v10_lib.py` (v17a), unchanged, without the torch parts.
