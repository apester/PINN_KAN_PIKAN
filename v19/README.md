# v19 — regularising the u-fit (paper 2, Section 5)

* `../PINN_KAN_PIKAN_v19.ipynb` — the Colab notebook (pilot: F3, F4 × 1/5/10 % noise × seeds 0–2 × methods +L, +U, +2S = 54 runs).
  It expects `Colab/Pikan/v17a` (validated v17 inputs) and `Colab/Pikan/v19/code/pikan_v19_lib.py` on Google Drive and checks
  all of them by SHA-256.
* `code/pikan_v19_lib.py` — the methods; extends the unchanged `pikan_v10_lib.py` of v17a:
  * `+L`  data weight steered by the discrepancy controller instead of gradient-norm balancing
  * `+U`  H1 penalty on the state network, weight steered by the controller
  * `+2S` stage 1 as +U; stage 2: u frozen, log D refitted from the equation error, penalty weight chosen by the discrepancy principle on forward solves
  * `+LD` optional: +L plus a fixed penalty on log D
* `dev/` — `build_nb.py` (generates the notebook), `test_cpu.py` (all methods, 60 steps on CPU), `test_resume.py`
  (interrupt and resume, also inside stage 2), `run_nb.py` (runs the notebook cells in QUICK_TEST mode).
  The tests find `Colab/Pikan` themselves (the folder containing `v19`); from a GitHub clone set `PIKAN_ROOT`.

Tested on CPU on 10 Dec 2026 (all four methods, resume, notebook end to end, configuration guard). Not yet run on a GPU.
