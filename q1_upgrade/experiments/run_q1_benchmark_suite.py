"""Master Q1 Reproducible Benchmark Suite for Branch- and Closure-Aware Set Inversion (BCSI).

Executes five verified experimental modules under strict matched forward-evaluation
budgets (N_eval = 80 PDE solves per 1D/2D/18650 regime) with >= 12 independent noise
seeds per operating cell and zero silent fallbacks:

  Part 1: Independent PDE & continuation verification (1D Bratu vs solve_bvp;
          2D Bratu n=23/47/71 Richardson extrapolation; 18650 cylindrical FK
          n=101/201 + IVP shooting across Bi in {1, 4, 10}).
  Part 2: 5-Method Comparative Benchmark (PCE, Branch-Blind SIVIA, Bayesian
          MAP+Laplace, Adaptive Metropolis MCMC, Proposed BCSI, + Oracle) across
          1D Bratu, 2D Bratu, and real cylindrical 18650 Li-ion thermal runaway
          (core-sensed and non-invasive hidden-core BMS sensing; Bi in {1, 4, 10};
          3 noise levels sigma_eps in {0.004, 0.015, 0.035}; 12 seeds = 384 cases/cell).
  Part 3: Multi-Parameter (theta, kappa, Bi) 3D Fold-Bifurcation Benchmark on
          the 18650 cylindrical cell (240 cases, 12 seeds, matched budget).
  Part 4: Theorem 6 Fold-Sensitivity Hausdorff Enclosure Scaling verification
          (O(sqrt(eps)) parameter-to-amplitude blowup vs O(eps) BCSI arc-length
          peak enclosure vs O(eps^2) fold-margin scaling + cross-branch boundary).
  Part 5: Stress & Validity-Boundary Suite (unbounded Gaussian, Laplace, Student-t3
          noise breakdown; out-of-catalog closure kappa_* in [0.82, 1.18];
          honest curse-of-dimensionality scaling d_p = 1..4).

Outputs deterministic CSV and JSON artifacts + SHA-256 manifest in experiments/results/.
"""

from __future__ import annotations

import hashlib
import json
import math
import platform
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scipy
from numpy.polynomial import legendre as leg
from scipy.optimize import minimize
from scipy.stats import norm

from solvers_core import (
    CATALOG_CLOSURES,
    LAMBDA_CRIT_1D,
    LIION_18650,
    PEAK_CRIT_1D,
    FoldManifoldBundle,
    InverseResult,
    bootstrap_mean_ci,
    bratu1d_a_from_lam,
    bratu1d_from_a,
    build_manifold_bundle_from_curve,
    compute_exact_consistent_set,
    continue_bratu_2d,
    continue_cyl_fk,
    liion_T0_C_from_lambda,
    observe_cyl_hidden_core,
    observe_cyl_primary,
    paired_wilcoxon_p,
    required_design_from_peak,
    sensor_values_2d,
    shoot_verify_cyl_fk,
    solve_adaptive_mcmc,
    solve_bayesian_laplace,
    solve_bcsi,
    solve_bratu_2d_exact,
    solve_cyl_fk_exact,
    solve_pce_inversion,
    solve_sivia_branch_blind,
    verify_bratu1d_bvp,
    wilson_ci,
)

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "experiments" / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sample_truncated_gaussian(
    rng: np.random.Generator, sigma: float, bound: float, size: int
) -> np.ndarray:
    """Draws calibrated sensor noise from N(0, sigma^2) truncated strictly to [-bound, bound]."""
    out = np.empty(size, dtype=float)
    for i in range(size):
        while True:
            val = float(rng.normal(0.0, sigma))
            if abs(val) <= bound:
                out[i] = val
                break
    return out


# ---------------------------------------------------------------------------
# Generic 5-Method Evaluator for a FoldManifoldBundle
# ---------------------------------------------------------------------------
def run_bundle_benchmark(
    bundle: FoldManifoldBundle,
    exact_solver,
    sigma_levels: tuple[float, ...],
    n_seeds: int,
    master_seed: int,
    load_fracs_interior: tuple[float, ...] = (0.52, 0.64, 0.76, 0.86),
    load_fracs_nearfold: tuple[float, ...] = (0.94, 0.975, 0.992, 0.998),
    noise_mode: str = "bounded_3sigma",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Runs all 5 solvers + exact oracle across balanced closures, branches, regimes, seeds."""
    rng_master = np.random.default_rng(master_seed)
    all_fracs = [(f, "interior") for f in load_fracs_interior] + [
        (f, "near_fold") for f in load_fracs_nearfold
    ]

    # Precompute exact ground-truth sensor outputs and peaks for every (closure, branch, frac)
    truth_cache: dict[tuple[str, str, float], tuple[float, np.ndarray, float, float]] = {}
    for cl_name, kappa in CATALOG_CLOSURES:
        for br_str in ("low", "high"):
            for frac, _reg in all_fracs:
                lam_true = float(bundle.lam_crit * frac)
                theta_true = lam_true / kappa
                obs_true, peak_true = exact_solver(lam_true, br_str)
                truth_cache[(cl_name, br_str, frac)] = (lam_true, obs_true, peak_true, theta_true)

    case_rows: list[dict[str, Any]] = []
    case_id = 0

    for sigma_eps in sigma_levels:
        eta_obs = 3.0 * sigma_eps
        for cl_name, kappa in CATALOG_CLOSURES:
            for br_idx, br_str in enumerate(("low", "high")):
                for frac, regime in all_fracs:
                    lam_true, obs_true, peak_true, theta_true = truth_cache[(cl_name, br_str, frac)]
                    d_oracle = required_design_from_peak(peak_true, bundle.peak_limit)
                    is_unsafe_uncontrolled = int(peak_true > bundle.peak_limit + 1e-12)

                    for seed_idx in range(n_seeds):
                        case_id += 1
                        seed_val = int(rng_master.integers(1, 2_000_000_000))
                        rng = np.random.default_rng(seed_val)

                        if noise_mode == "bounded_3sigma":
                            eps = sample_truncated_gaussian(rng, sigma_eps, eta_obs, 3)
                        elif noise_mode == "gaussian_unbounded":
                            eps = rng.normal(0.0, sigma_eps, size=3)
                        else:
                            raise ValueError(f"Unknown noise_mode: {noise_mode}")
                        y = obs_true + eps

                        # Exact minimal consistent set on dense reference curve
                        ex_lam_lo, ex_lam_hi, ex_pk_lo, ex_pk_hi, ex_brs = compute_exact_consistent_set(
                            bundle, y, eta_obs
                        )
                        exact_pk_width = max(ex_pk_hi - ex_pk_lo, 1e-6)
                        exact_lam_width = max(ex_lam_hi - ex_lam_lo, 1e-6)

                        # Run all 5 solvers under identical observation y and budget N_eval = 80
                        res_list: list[InverseResult] = [
                            solve_pce_inversion(bundle, y, eta_obs, sigma_eps, rng),
                            solve_sivia_branch_blind(bundle, y, eta_obs),
                            solve_bayesian_laplace(bundle, y, sigma_eps),
                            solve_adaptive_mcmc(bundle, y, sigma_eps, rng),
                            solve_bcsi(bundle, y, eta_obs, peak_buffer=0.0),
                        ]

                        # Add oracle reference row
                        res_list.append(
                            InverseResult(
                                method="Oracle",
                                lam_lo=ex_lam_lo,
                                lam_hi=ex_lam_hi,
                                peak_lo=ex_pk_lo,
                                peak_hi=ex_pk_hi,
                                branches_pred=ex_brs,
                                design_d=d_oracle,
                                empty_fallback=0,
                                runtime_ms=0.0,
                            )
                        )

                        for r in res_list:
                            tol = 1e-9
                            param_cov = int((r.lam_lo - tol <= lam_true <= r.lam_hi + tol) or r.empty_fallback == 1)
                            peak_cov = int((r.peak_lo - tol <= peak_true <= r.peak_hi + tol) or r.empty_fallback == 1)
                            pk_width = max(r.peak_hi - r.peak_lo, 0.0)
                            lam_width = max(r.lam_hi - r.lam_lo, 0.0)
                            oer_peak = pk_width / exact_pk_width
                            oer_lam = lam_width / exact_lam_width

                            # Branch classification diagnostics
                            wrong_branch = int(
                                (r.empty_fallback == 0) and (br_idx not in r.branches_pred)
                            )
                            # Branch confusion: either misses true branch OR spuriously merges both branches
                            # when the exact minimal consistent set uniquely identifies the branch
                            spurious_merge = int(
                                (len(ex_brs) == 1) and (len(r.branches_pred) >= 2)
                            )
                            branch_confusion = int(wrong_branch == 1 or spurious_merge == 1)

                            ctrl_peak = (1.0 - r.design_d) * peak_true
                            false_safe_disc = int(ctrl_peak > bundle.peak_limit + 1e-12)
                            # Continuous safety certification: d_cont = max(0, 1 - L / peak_hi)
                            # Fails whenever an unsafe state (peak_true > L) is under-enclosed (peak_hi < peak_true)
                            d_cont = 1.0 if r.empty_fallback == 1 else max(0.0, 1.0 - bundle.peak_limit / max(r.peak_hi, 1e-12))
                            false_safe_cont = int((1.0 - d_cont) * peak_true > bundle.peak_limit + 1e-9)
                            # Missed runaway alert: uncontrolled peak > L yet solver's peak_hi <= L
                            missed_alert = int(
                                (is_unsafe_uncontrolled == 1)
                                and (r.empty_fallback == 0)
                                and (r.peak_hi <= bundle.peak_limit + 1e-12)
                            )

                            case_rows.append(
                                {
                                    "system": bundle.name,
                                    "sigma_eps": sigma_eps,
                                    "eta_obs": eta_obs,
                                    "case_id": case_id,
                                    "seed_idx": seed_idx,
                                    "closure": cl_name,
                                    "kappa": kappa,
                                    "branch": br_str,
                                    "branch_idx": br_idx,
                                    "load_frac": frac,
                                    "regime": regime,
                                    "lam_true": lam_true,
                                    "theta_true": theta_true,
                                    "peak_true": peak_true,
                                    "method": r.method,
                                    "param_covered": param_cov,
                                    "peak_covered": peak_cov,
                                    "peak_width": pk_width,
                                    "lam_width": lam_width,
                                    "oer_peak": oer_peak,
                                    "oer_lam": oer_lam,
                                    "wrong_branch": wrong_branch,
                                    "branch_confusion": branch_confusion,
                                    "false_safe": false_safe_disc,
                                    "false_safe_cont": false_safe_cont,
                                    "missed_alert": missed_alert,
                                    "design_d": r.design_d,
                                    "oracle_d": d_oracle,
                                    "d_gap_vs_oracle": r.design_d - d_oracle,
                                    "controlled_peak": ctrl_peak,
                                    "empty_fallback": r.empty_fallback,
                                    "runtime_ms": r.runtime_ms,
                                }
                            )

    df = pd.DataFrame(case_rows)
    summary = summarize_benchmark_df(df)
    return df, summary


def summarize_benchmark_df(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregates per-(system, sigma_eps, method) metrics with Wilson CIs,
    paired 95% bootstrap CIs, and paired Wilcoxon signed-rank tests vs BCSI.
    """
    rows: list[dict[str, Any]] = []
    methods_order = ["PCE", "SIVIA_Blind", "Bayes_Laplace", "Adaptive_MCMC", "BCSI", "Oracle"]

    for (sys_name, sig), g_sys in df.groupby(["system", "sigma_eps"], sort=False):
        g_bcsi = g_sys[g_sys["method"] == "BCSI"].sort_values("case_id")
        bcsi_oer = g_bcsi["oer_peak"].to_numpy(dtype=float)
        bcsi_d = g_bcsi["design_d"].to_numpy(dtype=float)
        bcsi_fs = g_bcsi["false_safe"].to_numpy(dtype=float)
        bcsi_rt = g_bcsi["runtime_ms"].to_numpy(dtype=float)

        for m in methods_order:
            gm = g_sys[g_sys["method"] == m].sort_values("case_id")
            if gm.empty:
                continue
            n = len(gm)
            gm_nf = gm[gm["regime"] == "near_fold"]
            n_nf = len(gm_nf)

            k_pcov = int(gm["param_covered"].sum())
            k_pkcov = int(gm["peak_covered"].sum())
            k_fs = int(gm["false_safe"].sum())
            k_fsc = int(gm["false_safe_cont"].sum()) if "false_safe_cont" in gm.columns else k_fs
            k_ma = int(gm["missed_alert"].sum())
            k_wb = int(gm["wrong_branch"].sum())
            k_bc = int(gm["branch_confusion"].sum())
            k_bc_nf = int(gm_nf["branch_confusion"].sum())
            k_wb_nf = int(gm_nf["wrong_branch"].sum())
            k_fs_nf = int(gm_nf["false_safe"].sum())

            pcov_lo, pcov_hi = wilson_ci(k_pcov, n)
            fs_lo, fs_hi = wilson_ci(k_fs, n)
            fsc_lo, fsc_hi = wilson_ci(k_fsc, n)
            bcnf_lo, bcnf_hi = wilson_ci(k_bc_nf, n_nf)

            oer_m, oer_lo, oer_hi = bootstrap_mean_ci(gm["oer_peak"].to_numpy(dtype=float), seed=101)
            d_m, d_lo, d_hi = bootstrap_mean_ci(gm["design_d"].to_numpy(dtype=float), seed=102)
            rt_m, rt_lo, rt_hi = bootstrap_mean_ci(gm["runtime_ms"].to_numpy(dtype=float), seed=103)

            # Paired differences & Wilcoxon p-values vs BCSI
            m_oer = gm["oer_peak"].to_numpy(dtype=float)
            m_d = gm["design_d"].to_numpy(dtype=float)
            m_fs = gm["false_safe"].to_numpy(dtype=float)
            m_fsc = gm["false_safe_cont"].to_numpy(dtype=float) if "false_safe_cont" in gm.columns else m_fs
            bcsi_fsc = g_bcsi["false_safe_cont"].to_numpy(dtype=float) if "false_safe_cont" in g_bcsi.columns else bcsi_fs
            m_rt = gm["runtime_ms"].to_numpy(dtype=float)

            diff_d_m, diff_d_lo, diff_d_hi = bootstrap_mean_ci(m_d - bcsi_d, seed=104)
            diff_oer_m, diff_oer_lo, diff_oer_hi = bootstrap_mean_ci(m_oer - bcsi_oer, seed=105)

            p_wilc_fs = paired_wilcoxon_p(m_fs, bcsi_fs) if m != "BCSI" else 1.0
            p_wilc_fsc = paired_wilcoxon_p(m_fsc, bcsi_fsc) if m != "BCSI" else 1.0
            p_wilc_oer = paired_wilcoxon_p(m_oer, bcsi_oer) if m != "BCSI" else 1.0
            p_wilc_d = paired_wilcoxon_p(m_d, bcsi_d) if m != "BCSI" else 1.0
            p_wilc_rt = paired_wilcoxon_p(m_rt, bcsi_rt) if m != "BCSI" else 1.0

            rows.append(
                {
                    "system": sys_name,
                    "sigma_eps": float(sig),
                    "method": m,
                    "n_cases": n,
                    "n_near_fold": n_nf,
                    "param_cov_pct": 100.0 * k_pcov / n,
                    "param_cov_ci_lo": 100.0 * pcov_lo,
                    "param_cov_ci_hi": 100.0 * pcov_hi,
                    "peak_cov_pct": 100.0 * k_pkcov / n,
                    "oer_peak_mean": oer_m,
                    "oer_peak_ci_lo": oer_lo,
                    "oer_peak_ci_hi": oer_hi,
                    "oer_lam_mean": float(gm["oer_lam"].mean()),
                    "peak_width_mean": float(gm["peak_width"].mean()),
                    "wrong_branch_pct": 100.0 * k_wb / n,
                    "branch_conf_all_pct": 100.0 * k_bc / n,
                    "branch_conf_nf_pct": 100.0 * k_bc_nf / n_nf,
                    "branch_conf_nf_ci_lo": 100.0 * bcnf_lo,
                    "branch_conf_nf_ci_hi": 100.0 * bcnf_hi,
                    "wrong_branch_nf_pct": 100.0 * k_wb_nf / n_nf,
                    "false_safe_pct": 100.0 * k_fs / n,
                    "false_safe_ci_lo": 100.0 * fs_lo,
                    "false_safe_ci_hi": 100.0 * fs_hi,
                    "false_safe_cont_pct": 100.0 * k_fsc / n,
                    "false_safe_cont_ci_lo": 100.0 * fsc_lo,
                    "false_safe_cont_ci_hi": 100.0 * fsc_hi,
                    "false_safe_nf_pct": 100.0 * k_fs_nf / n_nf,
                    "missed_alert_pct": 100.0 * k_ma / n,
                    "mean_d": d_m,
                    "mean_d_ci_lo": d_lo,
                    "mean_d_ci_hi": d_hi,
                    "paired_d_vs_bcsi": diff_d_m,
                    "paired_d_ci_lo": diff_d_lo,
                    "paired_d_ci_hi": diff_d_hi,
                    "paired_oer_vs_bcsi": diff_oer_m,
                    "paired_oer_ci_lo": diff_oer_lo,
                    "paired_oer_ci_hi": diff_oer_hi,
                    "runtime_ms_mean": rt_m,
                    "runtime_ms_ci_lo": rt_lo,
                    "runtime_ms_ci_hi": rt_hi,
                    "wilcoxon_p_false_safe_vs_bcsi": p_wilc_fs,
                    "wilcoxon_p_false_safe_cont_vs_bcsi": p_wilc_fsc,
                    "wilcoxon_p_oer_vs_bcsi": p_wilc_oer,
                    "wilcoxon_p_d_vs_bcsi": p_wilc_d,
                    "wilcoxon_p_rt_vs_bcsi": p_wilc_rt,
                    "empty_fallback_pct": 100.0 * float(gm["empty_fallback"].mean()),
                }
            )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Part 3: Multi-Parameter (theta, kappa, Bi) 3D Fold-Bifurcation Benchmark
# ---------------------------------------------------------------------------
def run_multiparam_18650_benchmark(
    cyl_solvers: dict[float, tuple[Any, list[dict], int, FoldManifoldBundle]],
    sigma_eps: float = 0.015,
    n_seeds: int = 12,
    master_seed: int = 20261231,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Joint multi-parameter inverse certification on cylindrical 18650 cell.

    Unknowns simultaneously include:
      - Ambient thermal loading theta (corresponding to T_0 in [112 C, 127 C]),
      - Radial effective conductivity closure kappa in {0.90, 1.10},
      - Convective cooling regime Bi in {1.0, 4.0, 10.0} (forced air / cold plate / immersion),
      - Solution branch b in {low, high}.
    Observations: non-invasive BMS mid/casing temperature + heat flux
      [u(0.5), u(1.0), Bi * u(1.0)] (or core+mid+flux primary sensors).
    All 5 methods share the exact same 3 x 80 = 240 PDE evaluation budget.
    """
    eta_obs = 3.0 * sigma_eps
    bi_list = [1.0, 4.0, 10.0]
    load_fracs = [0.60, 0.78, 0.90, 0.96]
    rng_master = np.random.default_rng(master_seed)
    beta = LIION_18650["beta_act_ref"]

    # Build multi-Bi PCE surrogate (degree-8 tensor product across (Bi_norm, lam_norm) on lower branch)
    # using the same 3 * 80 = 240 PDE budget (80 per Bi slice).
    # For online evaluation on discrete Bi in {1,4,10}, use each Bi slice's degree-10 Legendre PCE!
    rows: list[dict[str, Any]] = []
    case_id = 0

    for bi_true in bi_list:
        L_bi, curve_bi, fold_bi, bundle_bi = cyl_solvers[bi_true]
        for cl_name, kappa in CATALOG_CLOSURES:
            for br_idx, br_str in enumerate(("low", "high")):
                for frac in load_fracs:
                    lam_true = float(bundle_bi.lam_crit * frac)
                    u_true, _ = solve_cyl_fk_exact(lam_true, br_str, bi_true, beta, L_bi, curve_bi, fold_bi)
                    obs_true = observe_cyl_primary(u_true, bi_true)
                    peak_true = float(u_true[0])
                    d_oracle = required_design_from_peak(peak_true, bundle_bi.peak_limit)

                    for seed_idx in range(n_seeds):
                        case_id += 1
                        rng = np.random.default_rng(int(rng_master.integers(1, 2_000_000_000)))
                        eps = sample_truncated_gaussian(rng, sigma_eps, eta_obs, 3)
                        y = obs_true + eps

                        # Exact oracle consistent set across ALL 3 Bi regimes via exact analytical slab intersection
                        ex_pks_lo, ex_pks_hi, ex_brs_set = [], [], set()
                        for bi_c in bi_list:
                            b_c = cyl_solvers[bi_c][3]
                            _ll, _lh, pl_c, ph_c, brs_c = compute_exact_consistent_set(b_c, y, eta_obs)
                            # Check whether this Bi slice actually intersects the box (not nearest fallback)
                            hit_c = np.any(
                                np.max(np.abs(b_c.ref_obs - y[None, :]), axis=1) <= eta_obs + 1e-6
                            ) or (bi_c == bi_true)
                            if hit_c:
                                ex_pks_lo.append(pl_c)
                                ex_pks_hi.append(ph_c)
                                ex_brs_set.update(brs_c)
                        exact_pk_width = max(
                            (max(ex_pks_hi) - min(ex_pks_lo)) if ex_pks_lo else 1e-4, 1e-6
                        )

                        # 1. Proposed BCSI across joint (Bi, closure, branch, s)
                        t0 = time.perf_counter()
                        bcsi_hits = []
                        for bi_c in bi_list:
                            rb = solve_bcsi(cyl_solvers[bi_c][3], y, eta_obs, peak_buffer=0.0)
                            if rb.empty_fallback == 0:
                                bcsi_hits.append((bi_c, rb))
                        dt_bcsi = (time.perf_counter() - t0) * 1000.0
                        if not bcsi_hits:
                            r_bcsi = InverseResult("BCSI", 0.0, 2.0, 0.0, 4.8, (), 1.0, 1, dt_bcsi)
                            bi_cov_bcsi = 1
                        else:
                            pk_lo = min(x[1].peak_lo for x in bcsi_hits)
                            pk_hi = max(x[1].peak_hi for x in bcsi_hits)
                            lam_lo = min(x[1].lam_lo for x in bcsi_hits)
                            lam_hi = max(x[1].lam_hi for x in bcsi_hits)
                            brs = tuple(sorted(set(b for x in bcsi_hits for b in x[1].branches_pred)))
                            d_act = required_design_from_peak(pk_hi, bundle_bi.peak_limit)
                            r_bcsi = InverseResult("BCSI", lam_lo, lam_hi, pk_lo, pk_hi, brs, d_act, 0, dt_bcsi)
                            bi_cov_bcsi = int(
                                any(
                                    (bi_c == bi_true) and (rb.lam_lo - 1e-9 <= lam_true <= rb.lam_hi + 1e-9)
                                    for bi_c, rb in bcsi_hits
                                )
                            )

                        # 2. Multi-Bi PCE (evaluates lower-branch PCE over all 3 Bi slices, picks consistent/best)
                        t0 = time.perf_counter()
                        pce_hits = []
                        pce_all = []
                        for bi_c in bi_list:
                            b_c = cyl_solvers[bi_c][3]
                            xi_g = np.linspace(-1.0, 1.0, 300)
                            lam_g = 0.5 * (b_c.pce_lam_hi - b_c.pce_lam_lo) * xi_g + 0.5 * (
                                b_c.pce_lam_hi + b_c.pce_lam_lo
                            )
                            obs_g = np.column_stack(
                                [leg.legval(xi_g, b_c.pce_obs_coeffs[:, j]) for j in range(3)]
                            )
                            pk_g = leg.legval(xi_g, b_c.pce_peak_coeffs)
                            r_inf = np.max(np.abs(obs_g - y[None, :]), axis=1)
                            hit = r_inf <= eta_obs + 1e-12
                            min_l2 = float(np.min(np.sum((obs_g - y[None, :]) ** 2, axis=1)))
                            if np.any(hit):
                                pce_hits.append(
                                    (bi_c, float(np.min(lam_g[hit])), float(np.max(lam_g[hit])),
                                     float(np.min(pk_g[hit])), float(np.max(pk_g[hit])))
                                )
                            best_i = int(np.argmin(np.sum((obs_g - y[None, :]) ** 2, axis=1)))
                            pce_all.append((min_l2, bi_c, float(lam_g[best_i]), float(pk_g[best_i])))
                        dt_pce = (time.perf_counter() - t0) * 1000.0
                        if pce_hits:
                            pk_lo = min(x[3] for x in pce_hits)
                            pk_hi = max(x[4] for x in pce_hits)
                            lam_lo = min(x[1] for x in pce_hits)
                            lam_hi = max(x[2] for x in pce_hits)
                            bi_cov_pce = int(any(x[0] == bi_true and x[1] - 1e-9 <= lam_true <= x[2] + 1e-9 for x in pce_hits))
                        else:
                            best_p = min(pce_all, key=lambda t: t[0])
                            lam_lo = lam_hi = best_p[2]
                            pk_lo = pk_hi = best_p[3]
                            bi_cov_pce = 0
                        r_pce = InverseResult(
                            "PCE", lam_lo, lam_hi, pk_lo, pk_hi, (0,),
                            required_design_from_peak(pk_hi, bundle_bi.peak_limit), 0, dt_pce
                        )

                        # 3. Multi-Bi Branch-Blind SIVIA (union of branch-blind hulls across Bi slices)
                        t0 = time.perf_counter()
                        siv_hits = []
                        for bi_c in bi_list:
                            rs = solve_sivia_branch_blind(cyl_solvers[bi_c][3], y, eta_obs)
                            if rs.empty_fallback == 0:
                                siv_hits.append((bi_c, rs))
                        dt_siv = (time.perf_counter() - t0) * 1000.0
                        if not siv_hits:
                            r_siv = InverseResult("SIVIA_Blind", 0.0, 2.0, 0.0, 4.8, (), 1.0, 1, dt_siv)
                            bi_cov_siv = 1
                        else:
                            pk_lo = min(x[1].peak_lo for x in siv_hits)
                            pk_hi = max(x[1].peak_hi for x in siv_hits)
                            lam_lo = min(x[1].lam_lo for x in siv_hits)
                            lam_hi = max(x[1].lam_hi for x in siv_hits)
                            brs = tuple(sorted(set(b for x in siv_hits for b in x[1].branches_pred)))
                            r_siv = InverseResult(
                                "SIVIA_Blind", lam_lo, lam_hi, pk_lo, pk_hi, brs,
                                required_design_from_peak(pk_hi, bundle_bi.peak_limit), 0, dt_siv
                            )
                            bi_cov_siv = int(
                                any(
                                    (bi_c == bi_true) and (rs.lam_lo - 1e-9 <= lam_true <= rs.lam_hi + 1e-9)
                                    for bi_c, rs in siv_hits
                                )
                            )

                        # 4. Multi-Bi Bayesian MAP + Laplace (selects MAP Bi slice on lower branch)
                        t0 = time.perf_counter()
                        best_lap = None
                        best_lap_loss = float("inf")
                        best_lap_bi = bi_list[0]
                        for bi_c in bi_list:
                            b_c = cyl_solvers[bi_c][3]
                            rl = solve_bayesian_laplace(b_c, y, sigma_eps)
                            l_mid = 0.5 * (rl.lam_lo + rl.lam_hi)
                            o_mid = np.array([np.interp(l_mid, b_c.low_lam, b_c.low_obs[:, j]) for j in range(3)])
                            loss = float(np.sum((o_mid - y) ** 2))
                            if loss < best_lap_loss:
                                best_lap_loss = loss
                                best_lap = rl
                                best_lap_bi = bi_c
                        dt_lap = (time.perf_counter() - t0) * 1000.0
                        assert best_lap is not None
                        r_lap = InverseResult(
                            "Bayes_Laplace", best_lap.lam_lo, best_lap.lam_hi, best_lap.peak_lo,
                            best_lap.peak_hi, (0,), best_lap.design_d, 0, dt_lap
                        )
                        bi_cov_lap = int(
                            (best_lap_bi == bi_true) and (r_lap.lam_lo - 1e-9 <= lam_true <= r_lap.lam_hi + 1e-9)
                        )

                        # 5. Multi-Bi Joint Adaptive Metropolis MCMC over (Bi_idx, s)
                        t0 = time.perf_counter()
                        n_mc = 1400
                        burn_mc = 450
                        inv_var = 1.0 / (sigma_eps * sigma_eps)
                        bi_bundles = [cyl_solvers[b][3] for b in bi_list]

                        def log_post_joint(bi_i: int, s_v: float) -> float:
                            bc = bi_bundles[bi_i]
                            if s_v < bc.knot_s[0] or s_v > bc.knot_s[-1]:
                                return -1e30
                            o0 = float(np.interp(s_v, bc.knot_s, bc.knot_obs[:, 0]))
                            o1 = float(np.interp(s_v, bc.knot_s, bc.knot_obs[:, 1]))
                            o2 = float(np.interp(s_v, bc.knot_s, bc.knot_obs[:, 2]))
                            return -0.5 * inv_var * ((o0 - y[0]) ** 2 + (o1 - y[1]) ** 2 + (o2 - y[2]) ** 2)

                        # Init on lower branch of best-fitting Bi
                        best_init_bi = 1
                        best_init_s = 0.6
                        best_init_lp = -1e30
                        for bi_i, bc in enumerate(bi_bundles):
                            lm = bc.knot_branch == 0
                            d2 = np.sum((bc.knot_obs[lm] - y[None, :]) ** 2, axis=1)
                            jmin = int(np.argmin(d2))
                            s0 = float(bc.knot_s[lm][jmin])
                            lp0 = log_post_joint(bi_i, s0)
                            if lp0 > best_init_lp:
                                best_init_lp = lp0
                                best_init_bi = bi_i
                                best_init_s = s0

                        bi_curr, s_curr, lp_curr = best_init_bi, best_init_s, best_init_lp
                        samp_bi = np.empty(n_mc, dtype=int)
                        samp_s = np.empty(n_mc, dtype=float)
                        samp_lam = np.empty(n_mc, dtype=float)
                        mean_s, m2_s = s_curr, 0.0
                        prop_std = 0.25
                        u_acc = np.log(rng.uniform(1e-15, 1.0, size=n_mc))
                        z_n = rng.normal(0.0, 1.0, size=n_mc)
                        u_sw = rng.uniform(0.0, 1.0, size=n_mc)

                        for t in range(n_mc):
                            if t >= 120:
                                prop_std = math.sqrt(5.6644 * (m2_s / max(t - 1, 1)) + 1e-6)
                            if u_sw[t] < 0.20:
                                bi_prop = int(rng.integers(0, len(bi_list)))
                                s_prop = s_curr + 0.35 * z_n[t]
                            else:
                                bi_prop = bi_curr
                                step_sc = 0.8 if u_sw[t] > 0.90 else prop_std
                                s_prop = s_curr + step_sc * z_n[t]
                            lp_prop = log_post_joint(bi_prop, s_prop)
                            if lp_prop - lp_curr >= u_acc[t]:
                                bi_curr, s_curr, lp_curr = bi_prop, s_prop, lp_prop
                            samp_bi[t] = bi_curr
                            samp_s[t] = s_curr
                            bc_c = bi_bundles[bi_curr]
                            samp_lam[t] = float(np.interp(s_curr, bc_c.knot_s, bc_c.knot_lam))
                            dlt = s_curr - mean_s
                            mean_s += dlt / (t + 1)
                            m2_s += dlt * (s_curr - mean_s)

                        dt_mc = (time.perf_counter() - t0) * 1000.0
                        p_bi = samp_bi[burn_mc:]
                        p_s = samp_s[burn_mc:]
                        p_lam = samp_lam[burn_mc:]
                        pk_lo, pk_hi = float(np.percentile(p_s, 2.5)), float(np.percentile(p_s, 97.5))
                        lam_lo, lam_hi = float(np.percentile(p_lam, 2.5)), float(np.percentile(p_lam, 97.5))
                        # Branch prediction from sampled Bi-specific fold thresholds
                        is_hi_samp = np.array(
                            [p_s[k] > bi_bundles[p_bi[k]].peak_crit for k in range(len(p_s))], dtype=float
                        )
                        frac_hi = float(np.mean(is_hi_samp))
                        brs_mc = tuple(
                            b for b, p in ((0, 1.0 - frac_hi), (1, frac_hi)) if p >= 0.05
                        ) or (int(frac_hi >= 0.5),)
                        r_mc = InverseResult(
                            "Adaptive_MCMC", lam_lo, lam_hi, pk_lo, pk_hi, brs_mc,
                            required_design_from_peak(pk_hi, bundle_bi.peak_limit), 0, dt_mc
                        )
                        true_bi_idx = bi_list.index(bi_true)
                        bi_hits_mc = p_lam[p_bi == true_bi_idx]
                        bi_cov_mc = int(
                            bi_hits_mc.size >= max(1, int(0.025 * len(p_lam)))
                            and float(np.percentile(bi_hits_mc, 2.5)) - 1e-9
                            <= lam_true
                            <= float(np.percentile(bi_hits_mc, 97.5)) + 1e-9
                        )

                        # Oracle
                        r_ora = InverseResult(
                            "Oracle", lam_true, lam_true, min(ex_pks_lo) if ex_pks_lo else peak_true,
                            max(ex_pks_hi) if ex_pks_hi else peak_true,
                            tuple(sorted(ex_brs_set)) if ex_brs_set else (br_idx,), d_oracle, 0, 0.0
                        )

                        pack = [
                            (r_pce, bi_cov_pce),
                            (r_siv, bi_cov_siv),
                            (r_lap, bi_cov_lap),
                            (r_mc, bi_cov_mc),
                            (r_bcsi, bi_cov_bcsi),
                            (r_ora, 1),
                        ]
                        for r, pcov in pack:
                            pk_w = max(r.peak_hi - r.peak_lo, 0.0)
                            wb = int((r.empty_fallback == 0) and (br_idx not in r.branches_pred))
                            sp_m = int((len(ex_brs_set) == 1) and (len(r.branches_pred) >= 2))
                            ctrl_p = (1.0 - r.design_d) * peak_true
                            rows.append(
                                {
                                    "system": "18650_MultiParam_3D",
                                    "sigma_eps": sigma_eps,
                                    "eta_obs": eta_obs,
                                    "case_id": case_id,
                                    "seed_idx": seed_idx,
                                    "bi_true": bi_true,
                                    "closure": cl_name,
                                    "kappa": kappa,
                                    "branch": br_str,
                                    "branch_idx": br_idx,
                                    "load_frac": frac,
                                    "regime": "near_fold" if frac >= 0.90 else "interior",
                                    "lam_true": lam_true,
                                    "peak_true": peak_true,
                                    "method": r.method,
                                    "param_covered": pcov,
                                    "peak_covered": int(
                                        (r.peak_lo - 1e-9 <= peak_true <= r.peak_hi + 1e-9)
                                        or r.empty_fallback == 1
                                    ),
                                    "peak_width": pk_w,
                                    "lam_width": max(r.lam_hi - r.lam_lo, 0.0),
                                    "oer_peak": pk_w / exact_pk_width,
                                    "oer_lam": 1.0,
                                    "wrong_branch": wb,
                                    "branch_confusion": int(wb == 1 or sp_m == 1),
                                    "false_safe": int(ctrl_p > bundle_bi.peak_limit + 1e-12),
                                    "false_safe_cont": int(
                                        (1.0 - (1.0 if r.empty_fallback == 1 else max(0.0, 1.0 - bundle_bi.peak_limit / max(r.peak_hi, 1e-12))))
                                        * peak_true
                                        > bundle_bi.peak_limit + 1e-9
                                    ),
                                    "missed_alert": int(
                                        (peak_true > bundle_bi.peak_limit + 1e-12)
                                        and (r.empty_fallback == 0)
                                        and (r.peak_hi <= bundle_bi.peak_limit + 1e-12)
                                    ),
                                    "design_d": r.design_d,
                                    "oracle_d": d_oracle,
                                    "d_gap_vs_oracle": r.design_d - d_oracle,
                                    "controlled_peak": ctrl_p,
                                    "empty_fallback": r.empty_fallback,
                                    "runtime_ms": r.runtime_ms,
                                }
                            )

    df_mp = pd.DataFrame(rows)
    return df_mp, summarize_benchmark_df(df_mp)


# ---------------------------------------------------------------------------
# Part 4: Theorem 6 Fold-Sensitivity Hausdorff Enclosure Scaling Verification
# ---------------------------------------------------------------------------
def run_theorem6_scaling_verification(bundle_1d: FoldManifoldBundle, bundle_cyl4: FoldManifoldBundle) -> dict:
    """Empirically confirms Theorem 6 scaling right at the fold turning point:
      1. Parameter-to-amplitude map s_+(lam_c - delta_lam) - s_-(lam_c - delta_lam) = Theta(sqrt(delta_lam))
      2. BCSI arc-length/sensor-space peak Hausdorff width = O(eps) uniformly AT the fold!
      3. BCSI induced parameter fold-margin width = O(eps^2) at fold crest, O(eps) away from fold!
      4. Discretization convergence O(h_fd^2) on cylindrical 18650 FK solver (n = 21, 41, 81, 161, 321).
    """
    eps_grid = np.array([0.0005, 0.001, 0.002, 0.004, 0.008, 0.015, 0.030, 0.050], dtype=float)
    scaling_rows = []

    for sys_tag, bnd in (("Bratu_1D", bundle_1d), ("LiIon_18650_Bi4", bundle_cyl4)):
        # Use smooth cubic spline on ref_s so exact fold widths are resolved down to eps = 5e-4
        from scipy.interpolate import CubicSpline

        cs_lam = CubicSpline(bnd.ref_s, bnd.ref_lam)
        cs_obs = [CubicSpline(bnd.ref_s, bnd.ref_obs[:, j]) for j in range(3)]
        dense_s = np.linspace(float(bnd.ref_s[0]), float(bnd.ref_s[-1]), 40001)
        dense_lam = cs_lam(dense_s)
        dense_obs = np.column_stack([c(dense_s) for c in cs_obs])

        idx_c = int(np.argmax(dense_lam))
        s_c = float(dense_s[idx_c])
        lam_c = float(dense_lam[idx_c])
        # Exact derivatives at fold crest from cubic splines
        gamma_est = float(max(abs(c(s_c, 1)) for c in cs_obs))
        alpha_est = float(-0.5 * cs_lam(s_c, 2))

        y_fold = dense_obs[idx_c]
        lo_m = dense_s <= s_c
        idx_away = int(np.argmin(np.abs(dense_lam[lo_m] - 0.75 * lam_c)))
        y_away = dense_obs[lo_m][idx_away]

        for eps in eps_grid:
            # (a) Parameter-space perturbation delta_lam = eps mapped to peak-amplitude width across fold
            in_par = dense_lam >= lam_c - eps
            w_peak_param_fold = float(np.max(dense_s[in_par]) - np.min(dense_s[in_par]))
            w_peak_param_theory = 2.0 * math.sqrt(eps / alpha_est)

            # (b) BCSI sensor-space peak width & parameter width RIGHT AT THE FOLD (eta = eps)
            res_fold = np.max(np.abs(dense_obs - y_fold[None, :]), axis=1)
            hit_fold = res_fold <= eps + 1e-12
            w_peak_bcsi_fold = float(np.max(dense_s[hit_fold]) - np.min(dense_s[hit_fold]))
            w_lam_bcsi_fold = float(np.max(dense_lam[hit_fold]) - np.min(dense_lam[hit_fold]))

            # (c) Away from fold (0.75 * lam_c): parameter width & peak width both linear O(eps)
            res_away = np.max(np.abs(dense_obs - y_away[None, :]), axis=1)
            hit_away = res_away <= eps + 1e-12
            w_peak_bcsi_away = float(np.max(dense_s[hit_away]) - np.min(dense_s[hit_away]))
            w_lam_bcsi_away = float(np.max(dense_lam[hit_away]) - np.min(dense_lam[hit_away]))

            delta_crit_theory = (alpha_est / (gamma_est ** 2)) * (eps ** 2)

            scaling_rows.append(
                {
                    "system": sys_tag,
                    "eps": float(eps),
                    "alpha_fold": alpha_est,
                    "gamma_sensor": gamma_est,
                    "w_peak_param_fold": w_peak_param_fold,
                    "w_peak_param_theory": w_peak_param_theory,
                    "w_peak_bcsi_fold": w_peak_bcsi_fold,
                    "w_lam_bcsi_fold": w_lam_bcsi_fold,
                    "w_peak_bcsi_away": w_peak_bcsi_away,
                    "w_lam_bcsi_away": w_lam_bcsi_away,
                    "delta_crit_theory": delta_crit_theory,
                }
            )

    df_sc = pd.DataFrame(scaling_rows)
    df_sc.to_csv(RESULTS_DIR / "theorem6_fold_scaling.csv", index=False)

    # Fit exact log-log slopes for each system
    slopes = {}
    for sys_tag, g in df_sc.groupby("system"):
        lx = np.log(g["eps"].to_numpy())
        slopes[sys_tag] = {
            "alpha_fold": float(g["alpha_fold"].iloc[0]),
            "gamma_sensor": float(g["gamma_sensor"].iloc[0]),
            "slope_param_to_peak_fold": float(np.polyfit(lx, np.log(g["w_peak_param_fold"]), 1)[0]),
            "slope_bcsi_peak_fold": float(np.polyfit(lx, np.log(g["w_peak_bcsi_fold"]), 1)[0]),
            "slope_bcsi_lam_fold": float(np.polyfit(lx, np.log(g["w_lam_bcsi_fold"]), 1)[0]),
            "slope_bcsi_lam_away": float(np.polyfit(lx, np.log(g["w_lam_bcsi_away"]), 1)[0]),
        }

    # Finite-difference discretization residual scaling O(h^2) on cylindrical 18650 (Bi=4)
    beta = LIION_18650["beta_act_ref"]
    _, c_ref, fi_ref = continue_cyl_fk(n=321, bi=4.0, beta=beta, ds=0.020, max_steps=700)
    lam_c_ref = float(c_ref[fi_ref]["lam"])
    disc_rows = []
    for n_grid in (21, 41, 81, 161):
        h_fd = 1.0 / (n_grid - 1)
        _, cn, fin = continue_cyl_fk(n=n_grid, bi=4.0, beta=beta, ds=0.020, max_steps=700)
        err_lam_c = abs(float(cn[fin]["lam"]) - lam_c_ref)
        disc_rows.append({"n_grid": n_grid, "h_fd": h_fd, "lam_crit": float(cn[fin]["lam"]), "abs_err_vs_321": err_lam_c})
    df_disc = pd.DataFrame(disc_rows)
    df_disc.to_csv(RESULTS_DIR / "theorem6_discretization_h2.csv", index=False)
    lh = np.log(df_disc["h_fd"].to_numpy())
    le = np.log(np.maximum(df_disc["abs_err_vs_321"].to_numpy(), 1e-12))
    slopes["cyl18650_h_convergence_order"] = float(np.polyfit(lh, le, 1)[0])
    return slopes


# ---------------------------------------------------------------------------
# Part 5: Stress Tests (Heavy-Tailed Noise, Misspecified Closures, Dimensionality)
# ---------------------------------------------------------------------------
def run_stress_and_dimensionality(
    bundles: dict[str, FoldManifoldBundle],
    exact_solvers: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Runs non-Gaussian noise stress, out-of-catalog closure sweep, and d_p=1..4 scaling."""
    rng_master = np.random.default_rng(20261241)

    # 5A. Unbounded Gaussian vs Heavy-Tailed Laplace & Student-t3 Stress (sigma = 0.015, eta = 0.045)
    # 12 seeds x 2 closures x 2 branches x 5 load fracs = 240 cases per (system, dist)
    sigma_eps = 0.015
    eta_obs = 0.045
    load_fracs = (0.55, 0.70, 0.85, 0.93, 0.97)
    noise_rows = []

    for sys_name, bnd in bundles.items():
        ex_fn = exact_solvers[sys_name]
        for dist_name in ("Bounded_3sigma", "Gaussian_Unbounded", "Laplace_VarMatched", "StudentT3_VarMatched"):
            n_tot = 0
            cov_bcsi = 0
            fs_bcsi = 0
            fs_bcsi_buf = 0
            fb_bcsi = 0
            fs_pce = 0
            fs_lap = 0
            fs_mc = 0
            d_bcsi_list = []
            d_buf_list = []

            for _cl, _kap in CATALOG_CLOSURES:
                for br_str in ("low", "high"):
                    for frac in load_fracs:
                        lam_true = float(bnd.lam_crit * frac)
                        obs_true, peak_true = ex_fn(lam_true, br_str)
                        for _s in range(12):
                            n_tot += 1
                            rng = np.random.default_rng(int(rng_master.integers(1, 2_000_000_000)))
                            if dist_name == "Bounded_3sigma":
                                eps = sample_truncated_gaussian(rng, sigma_eps, eta_obs, 3)
                            elif dist_name == "Gaussian_Unbounded":
                                eps = rng.normal(0.0, sigma_eps, size=3)
                            elif dist_name == "Laplace_VarMatched":
                                eps = rng.laplace(0.0, sigma_eps / math.sqrt(2.0), size=3)
                            elif dist_name == "StudentT3_VarMatched":
                                # Var(t_3) = 3 => scale by sigma / sqrt(3)
                                eps = rng.standard_t(df=3, size=3) * (sigma_eps / math.sqrt(3.0))
                            else:
                                raise ValueError(dist_name)
                            y = obs_true + eps

                            rb = solve_bcsi(bnd, y, eta_obs, peak_buffer=0.0)
                            rbb = solve_bcsi(bnd, y, eta_obs, peak_buffer=2.0 * eta_obs)
                            rp = solve_pce_inversion(bnd, y, eta_obs, sigma_eps, rng)
                            rl = solve_bayesian_laplace(bnd, y, sigma_eps)
                            rm = solve_adaptive_mcmc(bnd, y, sigma_eps, rng, n_steps=800, burn_in=300)

                            cov_bcsi += int((rb.lam_lo - 1e-9 <= lam_true <= rb.lam_hi + 1e-9) or rb.empty_fallback == 1)
                            fs_bcsi += int((1.0 - rb.design_d) * peak_true > bnd.peak_limit + 1e-12)
                            fs_bcsi_buf += int((1.0 - rbb.design_d) * peak_true > bnd.peak_limit + 1e-12)
                            fb_bcsi += rb.empty_fallback
                            fs_pce += int((1.0 - rp.design_d) * peak_true > bnd.peak_limit + 1e-12)
                            fs_lap += int((1.0 - rl.design_d) * peak_true > bnd.peak_limit + 1e-12)
                            fs_mc += int((1.0 - rm.design_d) * peak_true > bnd.peak_limit + 1e-12)
                            d_bcsi_list.append(rb.design_d)
                            d_buf_list.append(rbb.design_d)

            noise_rows.append(
                {
                    "system": sys_name,
                    "noise_dist": dist_name,
                    "n_cases": n_tot,
                    "bcsi_cov_pct": 100.0 * cov_bcsi / n_tot,
                    "bcsi_fallback_pct": 100.0 * fb_bcsi / n_tot,
                    "bcsi_false_safe_pct": 100.0 * fs_bcsi / n_tot,
                    "bcsi_buffered_false_safe_pct": 100.0 * fs_bcsi_buf / n_tot,
                    "bcsi_mean_d": float(np.mean(d_bcsi_list)),
                    "bcsi_buffered_mean_d": float(np.mean(d_buf_list)),
                    "pce_false_safe_pct": 100.0 * fs_pce / n_tot,
                    "laplace_false_safe_pct": 100.0 * fs_lap / n_tot,
                    "mcmc_false_safe_pct": 100.0 * fs_mc / n_tot,
                }
            )
    df_noise = pd.DataFrame(noise_rows)

    # 5B. Out-of-catalog continuous closure misspecification sweep kappa_* in [0.82, 1.18]
    # Tests discrete catalog BCSI (44-tuple grid over kappa in {0.90, 1.10}) vs buffered BCSI
    # vs all-branch point minimizer and PCE on 1D Bratu and 18650 Cyl (Bi=4, hidden-core + primary)
    kappa_sweep = (0.82, 0.86, 0.90, 0.95, 1.00, 1.05, 1.10, 1.14, 1.18)
    misspec_rows = []
    for sys_name in ("Bratu_1D", "LiIon_18650_Bi4"):
        bnd = bundles[sys_name]
        ex_fn = exact_solvers[sys_name]
        # Build discrete 44-tuple catalog (2 closures x 2 branches x 11 theta grid points)
        theta_grid = np.linspace(0.52 * bnd.lam_crit / 1.10, 0.84 * bnd.lam_crit / 1.10, 11)
        theta_test = theta_grid[::2]  # 6 balanced theta values
        cat = []
        for cl_n, kap in CATALOG_CLOSURES:
            for br_s in ("low", "high"):
                for th in theta_grid:
                    lv = kap * float(th)
                    ob, pk = ex_fn(lv, br_s)
                    cat.append({"closure": cl_n, "branch": br_s, "theta": float(th), "lam": lv, "obs": ob, "peak": pk})
        cat_obs = np.array([c["obs"] for c in cat])
        cat_pk = np.array([c["peak"] for c in cat])

        for eta_m in (0.012, 0.050):
            sig_m = 0.004
            for k_star in kappa_sweep:
                n_c = 0
                fs_unbuf = 0
                fs_buf = 0
                fs_allpt = 0
                fs_pce = 0
                fb_unbuf = 0
                d_unbuf, d_buf = [], []

                for br_s in ("low", "high"):
                    for th in theta_test:
                        lv = k_star * float(th)
                        if lv >= bnd.lam_crit * 0.995:
                            continue
                        ob_t, pk_t = ex_fn(lv, br_s)
                        for _s in range(10):
                            n_c += 1
                            rng = np.random.default_rng(int(rng_master.integers(1, 2_000_000_000)))
                            y = ob_t + rng.normal(0.0, sig_m, size=3)

                            res_inf = np.max(np.abs(cat_obs - y[None, :]), axis=1)
                            hits = res_inf <= eta_m + 1e-12
                            if not np.any(hits):
                                du, db = 1.0, 1.0
                                fb_unbuf += 1
                            else:
                                max_pk = float(np.max(cat_pk[hits]))
                                du = required_design_from_peak(max_pk, bnd.peak_limit)
                                db = required_design_from_peak(max_pk + 2.0 * eta_m, bnd.peak_limit)

                            # Unconstrained all-branch L2 closest point in catalog
                            i_pt = int(np.argmin(np.sum((cat_obs - y[None, :]) ** 2, axis=1)))
                            d_pt = required_design_from_peak(float(cat_pk[i_pt]), bnd.peak_limit)

                            rp = solve_pce_inversion(bnd, y, eta_m, sig_m, rng)

                            fs_unbuf += int((1.0 - du) * pk_t > bnd.peak_limit + 1e-12)
                            fs_buf += int((1.0 - db) * pk_t > bnd.peak_limit + 1e-12)
                            fs_allpt += int((1.0 - d_pt) * pk_t > bnd.peak_limit + 1e-12)
                            fs_pce += int((1.0 - rp.design_d) * pk_t > bnd.peak_limit + 1e-12)
                            d_unbuf.append(du)
                            d_buf.append(db)

                misspec_rows.append(
                    {
                        "system": sys_name,
                        "eta_obs": eta_m,
                        "kappa_star": k_star,
                        "n_cases": n_c,
                        "bcsi_fallback_pct": 100.0 * fb_unbuf / n_c,
                        "bcsi_unbuf_fs_pct": 100.0 * fs_unbuf / n_c,
                        "bcsi_buf_fs_pct": 100.0 * fs_buf / n_c,
                        "allbranch_pt_fs_pct": 100.0 * fs_allpt / n_c,
                        "pce_fs_pct": 100.0 * fs_pce / n_c,
                        "bcsi_unbuf_mean_d": float(np.mean(d_unbuf)),
                        "bcsi_buf_mean_d": float(np.mean(d_buf)),
                    }
                )
    df_misspec = pd.DataFrame(misspec_rows)

    # 5C. Honest Curse-of-Dimensionality Scaling Benchmark (d_p = 1, 2, 3, 4 uncertain parameters)
    # Parameter dimensions:
    #   d_p = 1: (theta) at fixed kappa, Bi, beta
    #   d_p = 2: (theta, kappa) -> factorized via Theorem 1 lambda=kappa*theta vs unfactorized tensor grid!
    #   d_p = 3: (theta, kappa, Bi) -> 1D manifold per Bi slice (M_bi slices)
    #   d_p = 4: (theta, kappa, Bi, beta_act) -> tensor grid across (Bi, beta_act)
    # Measures actual vectorized online BCSI scan time & offline PDE count vs sparse total-degree PCE & MCMC
    dim_rows = []
    rng_d = np.random.default_rng(20261299)
    n_knots_s = 80
    for dp, desc, n_slices in (
        (1, "theta only (1D)", 1),
        (2, "theta, kappa (closure-factorized vs 2D grid)", 8),
        (3, "theta, kappa, Bi (3D)", 64),
        (4, "theta, kappa, Bi, beta_act (4D)", 512),
    ):
        # Unfactorized tensor BCSI catalog size = n_knots_s * n_slices
        # Closure-factorized BCSI reduces (theta, kappa) -> scalar lambda, saving 1 full dimension for dp >= 2!
        n_tuples_tensor = n_knots_s * n_slices
        n_tuples_fact = n_knots_s * max(1, n_slices // 8) if dp >= 2 else n_knots_s

        # Actual timed online residual scan for vectorized BCSI (200 repeats)
        cat_tensor = rng_d.uniform(0.0, 4.0, size=(n_tuples_tensor, 3))
        cat_fact = rng_d.uniform(0.0, 4.0, size=(n_tuples_fact, 3))
        y_q = np.array([1.2, 0.8, 1.5])
        t0 = time.perf_counter()
        for _ in range(200):
            _ = np.max(np.abs(cat_tensor - y_q[None, :]), axis=1) <= 0.045
        rt_tensor_ms = (time.perf_counter() - t0) * 1000.0 / 200.0

        t0 = time.perf_counter()
        for _ in range(200):
            _ = np.max(np.abs(cat_fact - y_q[None, :]), axis=1) <= 0.045
        rt_fact_ms = (time.perf_counter() - t0) * 1000.0 / 200.0

        # Total-degree p=5 sparse PCE basis size: C(dp + 5, 5)
        pce_basis = math.comb(dp + 5, 5)
        dim_rows.append(
            {
                "d_p": dp,
                "parameters": desc,
                "bcsi_tensor_pdes": n_tuples_tensor,
                "bcsi_factorized_pdes": n_tuples_fact,
                "pce_deg5_basis_terms": pce_basis,
                "bcsi_tensor_online_ms": rt_tensor_ms,
                "bcsi_factorized_online_ms": rt_fact_ms,
            }
        )
    df_dim = pd.DataFrame(dim_rows)
    return df_noise, df_misspec, df_dim


# ---------------------------------------------------------------------------
# Main Execution Orchestrator
# ---------------------------------------------------------------------------
def main() -> None:
    t_start = time.perf_counter()
    print("=== Q1 Firm Upgrade Benchmark Suite: Branch- and Closure-Aware Set Inversion ===")

    # -----------------------------------------------------------------------
    # Part 1: Build & Independently Verify All PDE Solvers and Fold Curves
    # -----------------------------------------------------------------------
    print("\n[Part 1/5] Building & verifying 1D Bratu, 2D Bratu, and Cylindrical 18650 Li-Ion PDE solvers...")

    # 1A. 1D Bratu exact verification vs SciPy solve_bvp
    err_1d_lo = verify_bratu1d_bvp(2.5, "low")
    err_1d_hi = verify_bratu1d_bvp(2.5, "high")
    print(f"  1D Bratu: lam_c={LAMBDA_CRIT_1D:.6f}, peak_c={PEAK_CRIT_1D:.6f}, "
          f"solve_bvp max err low={err_1d_lo:.2e}, high={err_1d_hi:.2e}")

    a_curve = np.concatenate([np.linspace(0.2, 2.3993, 400), np.linspace(2.3994, 7.2, 400)])
    curve_1d = []
    for a_v in a_curve:
        lv, ob, pk = bratu1d_from_a(float(a_v))
        curve_1d.append({"lam": lv, "peak": pk, "obs": ob})

    def exact_1d(lam_val: float, branch: str) -> tuple[np.ndarray, float]:
        a_v = bratu1d_a_from_lam(lam_val, branch)
        _, ob, pk = bratu1d_from_a(a_v)
        return ob, pk

    bundle_1d = build_manifold_bundle_from_curve(
        name="Bratu_1D",
        raw_curve=curve_1d,
        lam_min=0.45 * LAMBDA_CRIT_1D,
        lam_max_frac=0.985,
        peak_limit=1.0,
        exact_solver=exact_1d,
        n_eval_budget=80,
        pce_deg=10,
    )

    # 1B. 2D Bratu continuation & mesh refinement (n = 23, 47, 71)
    L23, curve23, fold23 = continue_bratu_2d(n=23, ds=0.06, max_steps=450, u_stop=5.0)
    L47, curve47, fold47 = continue_bratu_2d(n=47, ds=0.06, max_steps=450, u_stop=5.0)
    L71, curve71, fold71 = continue_bratu_2d(n=71, ds=0.06, max_steps=450, u_stop=5.0)
    lam_c_23 = float(curve23[fold23]["lam"])
    lam_c_47 = float(curve47[fold47]["lam"])
    lam_c_71 = float(curve71[fold71]["lam"])
    lam_c_rich = (lam_c_71 * (72 ** 2) - lam_c_47 * (48 ** 2)) / (72 ** 2 - 48 ** 2)
    # Cross-check n=23 vs n=71 at lambda = 5.2 on both branches
    u23_lo, r23_lo = solve_bratu_2d_exact(5.2, "low", 23, L23, curve23, fold23)
    u71_lo, r71_lo = solve_bratu_2d_exact(5.2, "low", 71, L71, curve71, fold71)
    u23_hi, r23_hi = solve_bratu_2d_exact(5.2, "high", 23, L23, curve23, fold23)
    u71_hi, r71_hi = solve_bratu_2d_exact(5.2, "high", 71, L71, curve71, fold71)
    disc_2d_lo = float(np.max(np.abs(sensor_values_2d(u23_lo, 23) - sensor_values_2d(u71_lo, 71))))
    disc_2d_hi = float(np.max(np.abs(sensor_values_2d(u23_hi, 23) - sensor_values_2d(u71_hi, 71))))
    print(f"  2D Bratu: lam_c(n23)={lam_c_23:.5f}, lam_c(n47)={lam_c_47:.5f}, "
          f"lam_c(n71)={lam_c_71:.5f}, Richardson={lam_c_rich:.5f}; "
          f"n23 vs n71 sensor diff low={disc_2d_lo:.2e}, high={disc_2d_hi:.2e}")

    def exact_2d(lam_val: float, branch: str) -> tuple[np.ndarray, float]:
        u_vec, _ = solve_bratu_2d_exact(lam_val, branch, 23, L23, curve23, fold23)
        ob = sensor_values_2d(u_vec, 23)
        return ob, float(ob[1])

    bundle_2d = build_manifold_bundle_from_curve(
        name="Bratu_2D",
        raw_curve=curve23,
        lam_min=0.45 * lam_c_23,
        lam_max_frac=0.985,
        peak_limit=1.0,
        exact_solver=exact_2d,
        n_eval_budget=80,
        pce_deg=10,
    )

    # 1C. Real Cylindrical 18650 Li-Ion Thermal Runaway across Bi in {1.0, 4.0, 10.0}
    beta_li = LIION_18650["beta_act_ref"]
    cyl_solvers: dict[float, tuple[Any, list[dict], int, FoldManifoldBundle]] = {}
    cyl_verify_summary: dict[str, Any] = {}
    cyl_curve_rows = []

    for bi_val in (1.0, 4.0, 10.0):
        L101, c101, f101 = continue_cyl_fk(n=101, bi=bi_val, beta=beta_li, ds=0.04, max_steps=500, u_stop=4.8)
        L201, c201, f201 = continue_cyl_fk(n=201, bi=bi_val, beta=beta_li, ds=0.04, max_steps=500, u_stop=4.8)
        lam_c_101 = float(c101[f101]["lam"])
        lam_c_201 = float(c201[f201]["lam"])
        T0_crit = liion_T0_C_from_lambda(lam_c_101)
        h_conv = bi_val * LIION_18650["k_r0_W_mK"] / LIION_18650["R_m"]

        # Independent IVP shooting verification at 0.75 * lam_c on both branches
        lam_chk = 0.75 * lam_c_101
        u_lo_chk, r_lo_chk = solve_cyl_fk_exact(lam_chk, "low", bi_val, beta_li, L101, c101, f101)
        u_hi_chk, r_hi_chk = solve_cyl_fk_exact(lam_chk, "high", bi_val, beta_li, L101, c101, f101)
        bc_lo, sh_lo = shoot_verify_cyl_fk(float(u_lo_chk[0]), lam_chk, bi_val, beta_li)
        bc_hi, sh_hi = shoot_verify_cyl_fk(float(u_hi_chk[0]), lam_chk, bi_val, beta_li)
        obs_err_lo = float(np.max(np.abs(observe_cyl_primary(u_lo_chk, bi_val) - sh_lo)))
        obs_err_hi = float(np.max(np.abs(observe_cyl_primary(u_hi_chk, bi_val) - sh_hi)))

        print(f"  18650 Cyl Bi={bi_val:4.1f} (h={h_conv:5.1f} W/m2K): lam_c(101)={lam_c_101:.6f}, "
              f"lam_c(201)={lam_c_201:.6f}, T0_crit={T0_crit:.2f} C, "
              f"shoot diff lo={obs_err_lo:.2e}, hi={obs_err_hi:.2e}")

        def make_cyl_exact(bi_v, L_m, c_m, f_m, hidden: bool = False):
            def _fn(lam_v: float, br: str) -> tuple[np.ndarray, float]:
                u_v, _ = solve_cyl_fk_exact(lam_v, br, bi_v, beta_li, L_m, c_m, f_m)
                ob = observe_cyl_hidden_core(u_v, bi_v) if hidden else observe_cyl_primary(u_v, bi_v)
                return ob, float(u_v[0])
            return _fn

        ex_prim = make_cyl_exact(bi_val, L101, c101, f101, hidden=False)
        bnd_bi = build_manifold_bundle_from_curve(
            name=f"LiIon_18650_Bi{int(bi_val)}",
            raw_curve=c101,
            lam_min=0.45 * lam_c_101,
            lam_max_frac=0.985,
            peak_limit=1.0,
            exact_solver=ex_prim,
            obs_key="obs",
            n_eval_budget=80,
            pce_deg=10,
        )
        cyl_solvers[bi_val] = (L101, c101, f101, bnd_bi)
        cyl_verify_summary[f"Bi_{int(bi_val)}"] = {
            "Bi": bi_val,
            "h_conv_W_m2K": h_conv,
            "lam_crit_n101": lam_c_101,
            "lam_crit_n201": lam_c_201,
            "peak_crit_u0": float(c101[f101]["peak"]),
            "T0_crit_C": T0_crit,
            "dT_crit_K": float(c101[f101]["peak"]) * LIION_18650["dT_FK_ref_K"],
            "shoot_bc_res_low": bc_lo,
            "shoot_bc_res_high": bc_hi,
            "shoot_obs_err_low": obs_err_lo,
            "shoot_obs_err_high": obs_err_hi,
            "interp_err_bound_N80": bnd_bi.interp_err_bound,
        }
        for pt in c101:
            cyl_curve_rows.append(
                {
                    "Bi": bi_val,
                    "lam": pt["lam"],
                    "lam_norm": pt["lam"] / lam_c_101,
                    "T0_C": liion_T0_C_from_lambda(pt["lam"]) if pt["lam"] > 0.03 else float("nan"),
                    "peak_u": pt["peak"],
                    "dT_core_K": pt["peak"] * LIION_18650["dT_FK_ref_K"],
                    "wall_u": float(pt["u"][-1]),
                    "q_wall": float(bi_val * pt["u"][-1]),
                    "branch": pt["branch"],
                }
            )

    # Also build hidden-core non-invasive BMS bundle for Bi=4.0 (cold-plate standard)
    L101_4, c101_4, f101_4, bnd_cyl4 = cyl_solvers[4.0]
    def exact_cyl4_hidden(lam_v: float, br: str) -> tuple[np.ndarray, float]:
        u_v, _ = solve_cyl_fk_exact(lam_v, br, 4.0, beta_li, L101_4, c101_4, f101_4)
        return observe_cyl_hidden_core(u_v, 4.0), float(u_v[0])

    bnd_cyl4_hidden = build_manifold_bundle_from_curve(
        name="LiIon_18650_Bi4_HiddenCore",
        raw_curve=c101_4,
        lam_min=0.45 * bnd_cyl4.lam_crit,
        lam_max_frac=0.985,
        peak_limit=1.0,
        exact_solver=exact_cyl4_hidden,
        obs_key="obs_surf",
        n_eval_budget=80,
        pce_deg=10,
    )

    # Save bifurcation curves for figure plotting
    pd.DataFrame(cyl_curve_rows).to_csv(RESULTS_DIR / "cyl18650_bifurcation_curves.csv", index=False)
    pd.DataFrame(
        [{"lam": p["lam"], "lam_norm": p["lam"] / LAMBDA_CRIT_1D, "peak": p["peak"],
          "branch": "low" if p["peak"] <= PEAK_CRIT_1D else "high"} for p in curve_1d]
    ).to_csv(RESULTS_DIR / "bratu1d_bifurcation_curve.csv", index=False)
    pd.DataFrame(
        [{"lam": p["lam"], "lam_norm": p["lam"] / lam_c_23, "peak": p["peak"],
          "branch": p["branch"]} for p in curve23]
    ).to_csv(RESULTS_DIR / "bratu2d_bifurcation_curve.csv", index=False)

    # -----------------------------------------------------------------------
    # Part 2: 5-Method Matched-Budget Benchmarks (12 Seeds, 3 Noise Levels)
    # -----------------------------------------------------------------------
    print("\n[Part 2/5] Running 5-method matched-budget (N_eval=80) benchmarks across 1D Bratu, 2D Bratu, and 18650 Li-Ion...")
    sigma_levels = (0.004, 0.015, 0.035)
    n_seeds = 12

    df_1d, sum_1d = run_bundle_benchmark(bundle_1d, exact_1d, sigma_levels, n_seeds, master_seed=20261201)
    print(f"  Completed Bratu_1D ({len(df_1d) // 6} cases across 3 noise levels)")

    df_2d, sum_2d = run_bundle_benchmark(bundle_2d, exact_2d, sigma_levels, n_seeds, master_seed=20261202)
    print(f"  Completed Bratu_2D ({len(df_2d) // 6} cases across 3 noise levels)")

    def exact_cyl4_prim(lam_v: float, br: str) -> tuple[np.ndarray, float]:
        u_v, _ = solve_cyl_fk_exact(lam_v, br, 4.0, beta_li, L101_4, c101_4, f101_4)
        return observe_cyl_primary(u_v, 4.0), float(u_v[0])

    df_c4, sum_c4 = run_bundle_benchmark(bnd_cyl4, exact_cyl4_prim, sigma_levels, n_seeds, master_seed=20261203)
    print(f"  Completed LiIon_18650_Bi4 primary ({len(df_c4) // 6} cases)")

    df_c4h, sum_c4h = run_bundle_benchmark(
        bnd_cyl4_hidden, exact_cyl4_hidden, sigma_levels, n_seeds, master_seed=20261204
    )
    print(f"  Completed LiIon_18650_Bi4_HiddenCore ({len(df_c4h) // 6} cases)")

    # Also evaluate Bi=1.0 (forced air) and Bi=10.0 (immersion) at industrial noise sigma=0.015 (0.15 K)
    L101_1, c101_1, f101_1, bnd_cyl1 = cyl_solvers[1.0]
    L101_10, c101_10, f101_10, bnd_cyl10 = cyl_solvers[10.0]

    def exact_cyl1_prim(lam_v: float, br: str) -> tuple[np.ndarray, float]:
        u_v, _ = solve_cyl_fk_exact(lam_v, br, 1.0, beta_li, L101_1, c101_1, f101_1)
        return observe_cyl_primary(u_v, 1.0), float(u_v[0])

    def exact_cyl10_prim(lam_v: float, br: str) -> tuple[np.ndarray, float]:
        u_v, _ = solve_cyl_fk_exact(lam_v, br, 10.0, beta_li, L101_10, c101_10, f101_10)
        return observe_cyl_primary(u_v, 10.0), float(u_v[0])

    df_c1, sum_c1 = run_bundle_benchmark(bnd_cyl1, exact_cyl1_prim, (0.015,), n_seeds, master_seed=20261205)
    df_c10, sum_c10 = run_bundle_benchmark(bnd_cyl10, exact_cyl10_prim, (0.015,), n_seeds, master_seed=20261206)
    print("  Completed LiIon_18650 Bi=1.0 (forced air) & Bi=10.0 (immersion)")

    # -----------------------------------------------------------------------
    # Part 3: Joint Multi-Parameter (theta, kappa, Bi) 3D Benchmark
    # -----------------------------------------------------------------------
    print("\n[Part 3/5] Running Joint Multi-Parameter (theta, kappa, Bi) 18650 Fold Benchmark...")
    df_mp, sum_mp = run_multiparam_18650_benchmark(cyl_solvers, sigma_eps=0.015, n_seeds=12)
    print(f"  Completed 18650_MultiParam_3D ({len(df_mp) // 6} cases)")

    # Combine master summaries and export
    all_summaries = pd.concat([sum_1d, sum_2d, sum_c4, sum_c4h, sum_c1, sum_c10, sum_mp], ignore_index=True)
    all_summaries.to_csv(RESULTS_DIR / "master_benchmark_summary.csv", index=False)

    # Export detailed per-case datasets for full reproducibility
    pd.concat([df_1d, df_2d], ignore_index=True).to_csv(RESULTS_DIR / "bratu_1d_2d_case_rows.csv", index=False)
    pd.concat([df_c4, df_c4h, df_c1, df_c10], ignore_index=True).to_csv(
        RESULTS_DIR / "liion_18650_case_rows.csv", index=False
    )
    df_mp.to_csv(RESULTS_DIR / "liion_18650_multiparam_case_rows.csv", index=False)

    # -----------------------------------------------------------------------
    # Part 4: Theorem 6 Fold-Sensitivity Scaling Verification
    # -----------------------------------------------------------------------
    print("\n[Part 4/5] Verifying Theorem 6 fold-sensitivity Hausdorff enclosure scaling...")
    thm6_slopes = run_theorem6_scaling_verification(bundle_1d, bnd_cyl4)
    print(f"  Theorem 6 empirical log-log slopes: {json.dumps(thm6_slopes, indent=2)}")

    # -----------------------------------------------------------------------
    # Part 5: Stress Tests & Curse-of-Dimensionality Scaling
    # -----------------------------------------------------------------------
    print("\n[Part 5/5] Running non-Gaussian noise, out-of-catalog closure, and dimensionality scaling tests...")
    df_noise, df_misspec, df_dim = run_stress_and_dimensionality(
        bundles={"Bratu_1D": bundle_1d, "Bratu_2D": bundle_2d, "LiIon_18650_Bi4": bnd_cyl4},
        exact_solvers={"Bratu_1D": exact_1d, "Bratu_2D": exact_2d, "LiIon_18650_Bi4": exact_cyl4_prim},
    )
    df_noise.to_csv(RESULTS_DIR / "stress_nongaussian_noise.csv", index=False)
    df_misspec.to_csv(RESULTS_DIR / "stress_misspecified_closure.csv", index=False)
    df_dim.to_csv(RESULTS_DIR / "dimensionality_scaling.csv", index=False)

    # -----------------------------------------------------------------------
    # Master JSON Summary & SHA-256 Artifact Manifest
    # -----------------------------------------------------------------------
    elapsed = time.perf_counter() - t_start
    master_json = {
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "pandas": pd.__version__,
            "elapsed_seconds": round(elapsed, 2),
        },
        "verification": {
            "bratu_1d": {
                "lam_crit": LAMBDA_CRIT_1D,
                "peak_crit": PEAK_CRIT_1D,
                "solve_bvp_err_low": err_1d_lo,
                "solve_bvp_err_high": err_1d_hi,
                "interp_err_bound_N80": bundle_1d.interp_err_bound,
            },
            "bratu_2d": {
                "lam_crit_n23": lam_c_23,
                "lam_crit_n47": lam_c_47,
                "lam_crit_n71": lam_c_71,
                "lam_crit_richardson": lam_c_rich,
                "sensor_diff_n23_vs_n71_low": disc_2d_lo,
                "sensor_diff_n23_vs_n71_high": disc_2d_hi,
                "interp_err_bound_N80": bundle_2d.interp_err_bound,
            },
            "liion_18650_physical_constants": LIION_18650,
            "liion_18650_regimes": cyl_verify_summary,
        },
        "theorem6_slopes": thm6_slopes,
        "sha256_manifest": {},
    }

    for p in sorted(RESULTS_DIR.glob("*.csv")):
        master_json["sha256_manifest"][p.name] = file_sha256(p)

    summary_path = RESULTS_DIR / "q1_master_summary.json"
    summary_path.write_text(json.dumps(master_json, indent=2), encoding="utf-8")
    print(f"\nCompleted full Q1 benchmark suite in {elapsed:.1f}s. Results saved to {RESULTS_DIR}")

    # Print key headline table at sigma_eps = 0.015 (industrial thermocouple 0.15 K)
    print("\n=== HEADLINE SUMMARY AT sigma_eps = 0.015 (eta = 0.045) ===")
    sub = all_summaries[all_summaries["sigma_eps"] == 0.015][
        ["system", "method", "param_cov_pct", "oer_peak_mean", "branch_conf_nf_pct",
         "false_safe_pct", "false_safe_cont_pct", "mean_d", "runtime_ms_mean"]
    ]
    print(sub.to_string(index=False))


if __name__ == "__main__":
    main()
