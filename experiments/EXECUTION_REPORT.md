# Tier-2 Execution Report: `12_J45_Branch_Closure_Bratu`

- **Status:** `EXECUTED_LOCALLY_VERIFIED`
- **Decoupling Verification:** All 1D confirmatory CSVs (`confirmatory_case_rows.csv`, `confirmatory_method_rows.csv`, `confirmatory_summary.json`) are stored locally inside `reproducibility/frozen_1d_bratu/` and verified with zero dependencies on `/mnt/data` or `C007`.
- **Environment:** Python `3.12.10` (`py -3.12`), `numpy 2.2.6`, `pandas 3.1.0`, `scipy 1.18.1`.
- **Independent Statistical Units:**
  - Frozen 1D Bratu benchmark: `120` independently seeded cases (`2` closures $\times$ `2` branches $\times$ `6` $\theta$ levels $\times$ `5` seeds).
  - Extension 1 (2D Elliptic Bratu BVP): `120` independently seeded 2D cases (`2` closures $\times$ `2` branches $\times$ `6` $\theta \in \{3.6, 4.0, 4.4, 4.8, 5.2, 5.6\}$ $\times$ `5` seeds; master RNG `20261208`).
  - Extension 2A (Noise & Tolerance Sweep): `120` independent cases per `(dimension, sweep_mode, sigma_eps)` row (`24` rows total; master RNG `20261209`).
  - Extension 2B (Out-of-Catalog Misspecified Closure): `120` independent cases per `(eta_obs, dimension, kappa_star)` row (`36` rows total across $\kappa_* \in [0.82, 1.18]$ and $\eta_{\mathrm{obs}} \in \{0.012, 0.050\}$).

## Summary of Executed Results

1. **Frozen 1D Bratu Verification (`reproducibility/frozen_1d_bratu`):**
   - Coverage `120/120` (`1.0000`, Wilson 95% CI `[0.9690, 1.0000]`); `75` singletons, `45` same-branch doubletons across closures, `0` cross-branch ambiguities (minimum catalog cross-branch $L_\infty$ separation `1.2175`).
   - Safety violations: `proposed_robust` `0/120` (`mean_d = 0.31875`), `oracle` `0/120` (`mean_d = 0.31875`), `closure_aware_low` `0/120` (`mean_d = 0.50000`), `single_closure_point` `60/120` (`50.0%`, all `60` upper-branch cases; `mean_d = 0.00000`).

2. **Extension 1 — 2D Nonlinear Elliptic Bratu BVP (`-\Delta u = \lambda e^u` on `[0,1]^2`):**
   - Pseudo-arc-length continuation + damped Newton polishing recovers both lower and upper branches across the 2D fold bifurcation: $\lambda_*^{(2D)} = 6.80542$ ($n=23$), $6.80747$ ($n=47$), $6.80780$ ($n=71$).
   - Fixed-$\lambda$ Newton residuals $\le 1.81 \times 10^{-11}$; $n=23$ vs. $n=71$ refinement discrepancy at $\lambda \in \{3.6, 4.8, 6.0\}$ is $\le 4.05 \times 10^{-3}$ in peak and $\le 5.71 \times 10^{-3}$ at sensors.
   - Minimum catalog cross-branch $L_\infty$ separation across 3 diagonal interior sensors $(0.25,0.25), (0.50,0.50), (0.75,0.75)$ is `1.2788`.
   - Over `120` balanced 2D cases ($\sigma_\varepsilon = 0.004$, $\eta_{\mathrm{obs}} = 0.012$):
     - Catalog coverage: `119/120` (`0.9917`, Wilson 95% CI `[0.9543, 0.9985]`; `71` singletons, `48` cross-closure doubletons, `1` empty-set safe fallback, `0` cross-branch ambiguities).
     - `proposed_robust`: `0/120` violations (`mean_d = 0.34625`, paired gap vs. oracle `+0.00250` driven by the single empty-set fallback case).
     - `oracle`: `0/120` violations (`mean_d = 0.34375`).
     - `closure_aware_low`: `0/120` violations (`mean_d = 0.50000`).
     - `single_closure_point`: `60/120` violations (`50.0%`, Wilson 95% CI `[0.4119, 0.5881]`; `0/60` low branch, `60/60` high branch; `mean_d = 0.00000`).

3. **Extension 2 — Sensor Noise & Out-of-Catalog Misspecified Closure Stress Tests:**
   - **Fixed-$\eta=0.012$ noise sweep:** As $\sigma_\varepsilon$ rises from `0.002` to `0.035`, empirical coverage follows $[2\Phi(\eta/\sigma_\varepsilon)-1]^3$ down to `0.033` (1D) and `0.008` (2D), while empty-set fallback rises to `0.950`–`0.975`. At $\sigma_\varepsilon=0.008$ in 1D, non-empty containment misses cause `2/120` (`0.0167`) safety violations.
   - **Matched-3$\sigma$ ($\eta=3\sigma_\varepsilon$) sweep:** Coverage stays `0.9833`–`1.0000` with `0/120` violations across all six noise levels ($\sigma_\varepsilon \in [0.002, 0.050]$) in both 1D and 2D, and mean oracle gap remains $\le 0.01625$, strictly below Theorem 5's $2\eta/L + h$ bound.
   - **Out-of-catalog closure ($\kappa_* \in [0.82, 1.18] \setminus \{0.90, 1.10\}$):**
     - At $\eta_{\mathrm{obs}} = 0.012$, out-of-catalog closures trigger `25.0%`–`66.7%` (1D) and `30.8%`–`79.2%` (2D) empty-set fallbacks ($d=1$), maintaining `0/120` violations at elevated mean action (`0.450`–`0.796`).
     - Relaxing to $\eta_{\mathrm{obs}} = 0.050$ absorbs intermediate closures ($\kappa_* \in [0.95, 1.05]$) back to `0.0%`–`9.2%` empty fallbacks (`mean_d` `0.308`–`0.382`), but exposes an unbuffered out-of-catalog violation of `10/120` (`8.33%`) in 1D at $\kappa_* = 1.05$; applying Theorem 3's off-catalog peak margin $\delta_P = 2\eta_{\mathrm{obs}}$ eliminates those violations (`0/120`) at `+0.0125` mean action (`0.3208`).
     - At 2D $\kappa_* = 1.18$, `single_closure_point` violations climb to `70/120` (`58.33%`) as high-loading lower-branch solutions also exceed $L=1.0$.

## Output Artifacts & Provenance
All outputs reside in `experiments/results/` with SHA-256 digests recorded in `experiments/results/manifest.json`.
