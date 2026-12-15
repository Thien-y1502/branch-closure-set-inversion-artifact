# Branch- and Closure-Aware Set Inversion for Nonlinear Fold-Bifurcation Thermal Systems

Public reproducibility code, benchmark datasets, and vector figure pipelines for **Branch- and Closure-Aware Set Inversion (BCSI)** across one-dimensional Bratu, two-dimensional planar Bratu, and cylindrical 18650 lithium-ion thermal-runaway boundary-value problems.

## Quick CPU Start (scikit-learn / NumPy / SciPy — No PyTorch Required)

Run the fast (< 5 s) CPU-only verification, `scikit-learn` fold-manifold diagnostic, and summary plot generator using only `numpy`, `scipy`, `scikit-learn`, and `matplotlib`:

```bash
pip install -r requirements_cpu.txt
python run_sklearn_repro.py
```

Generated plots are written to `outputs_cpu/bcsi_sklearn_repro.{pdf,png}`.

## Quick Start (`q1_upgrade/`)

Install the Python dependencies (tested with Python 3.12):

```bash
pip install -r requirements.txt
```

Run the full matched-budget comparative benchmark suite (`N_eval = 80` PDE solves per regime, `12` independent noise seeds, `384`–`576` cases per operating cell):

```bash
python q1_upgrade/experiments/run_q1_benchmark_suite.py
```

Regenerate all seven publication vector figures (`7.16 in` native IEEEtran width, `imgs = 0`):

```bash
python q1_upgrade/figures/generate_q1_figures.py
```

## What Is Included in `q1_upgrade/`

- `q1_upgrade/experiments/solvers_core.py` — Exact 1D Bratu solver (cross-checked via `scipy.integrate.solve_bvp`), $L^2$-normalized pseudo-arc-length continuation for 2D planar Bratu ($n \in \{23, 47, 71\} \to \lambda_c = 6.80812$) and cylindrical 18650 lithium-ion thermal runaway (published Hatchard et al. 2001 / Kim et al. 2007 SEI constants across $\mathrm{Bi} \in \{1, 4, 10\}$, cross-checked by IVP shooting), plus matched-budget implementations of:
  - Orthogonal Legendre Polynomial Chaos Expansion (`PCE`)
  - Branch-Blind Interval Branch-and-Bound (`SIVIA_Blind`)
  - Bayesian MAP with Laplace Approximation (`Bayes_Laplace`)
  - Adaptive Metropolis MCMC (`Adaptive_MCMC`, Haario et al. 2001)
  - Proposed Exact Segment-Box Branch- and Closure-Aware Set Inversion (`BCSI`)
- `q1_upgrade/experiments/run_q1_benchmark_suite.py` — End-to-end deterministic benchmark runner covering 1D Bratu, 2D Bratu, cylindrical 18650 (core-sensed, non-invasive hidden-core BMS casing sensing, $\mathrm{Bi} \in \{1, 4, 10\}$, and joint 3D multi-parameter $(\theta, \kappa, \mathrm{Bi})$), Theorem 4 fold-sensitivity Hausdorff scaling verification, heavy-tailed noise stress tests (Gaussian, Laplace, Student-$t_3$), out-of-catalog closure sweeps ($\kappa_* \in [0.82, 1.18]$), and dimensionality scaling ($d_p = 1$–$4$).
- `q1_upgrade/experiments/results/` — Raw per-case CSV outputs, aggregated summary statistics with Wilson 95% CIs, paired 95% bootstrap CIs, paired Wilcoxon signed-rank tests, and `q1_master_summary.json`.
- `q1_upgrade/figures/` — `generate_q1_figures.py` and the seven exact vector PDF figures (`fig1.pdf`–`fig7.pdf`) compiled into the manuscript.
- `q1_upgrade/SHA256SUMS.txt` — SHA-256 digests verifying exact byte-level correspondence between archived data, scripts, and manuscript figures.

## Legacy Baseline Directories

- `experiments/`, `reproducibility/`, and `figures_studio/` preserve the original earlier-round 1D/2D Bratu and slab artifacts untouched for full historical traceability.

## License

Released under the [MIT License](LICENSE).
