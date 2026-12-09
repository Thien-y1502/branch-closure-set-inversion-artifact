#!/usr/bin/env python3
"""Stage-4 CPU Non-Gaussian Noise Stress & Independent BVP Fold Verification for 12_J45_Branch_Closure_Bratu.

Executes:
  1. Heavy-tailed non-Gaussian sensor noise stress tests (Laplace and Student-t(df=3) with matched
     sigma_eps = 0.004) across 1D Bratu, 2D Bratu, and Frank-Kamenetskii thermal runaway (n=120 cases
     each) to test containment & fail-closed safety beyond Theorem 2's Gaussian assumption.
  2. Independent scipy.integrate.solve_bvp verification of 1D Bratu and Frank-Kamenetskii fold points.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
from scipy.integrate import solve_bvp

from run_local_upgrades import (
    CATALOG_CLOSURES as BRATU_CLOSURES,
    bratu_1d_peak,
    bratu_1d_profile,
    continue_bratu_2d,
    evaluate_set_inversion,
    sensor_values_2d,
    solve_bratu_2d_exact,
    wilson_ci,
)
from run_cstr_thermal_fold import (
    BETA_ACT,
    BIOT,
    CATALOG_CLOSURES as FK_CLOSURES,
    continue_fk_1d,
    evaluate_fk_methods,
    observe_fk_primary,
    solve_fk_1d_exact,
)
from scipy.interpolate import CubicSpline

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sample_noise(rng: np.random.Generator, kind: str, sigma: float, size: tuple[int, ...]) -> np.ndarray:
    if kind == "gaussian":
        return rng.normal(0.0, sigma, size=size)
    if kind == "laplace":
        # Variance of Laplace(0, b) is 2*b^2 -> b = sigma / sqrt(2)
        return rng.laplace(0.0, sigma / math.sqrt(2.0), size=size)
    if kind == "student_t3":
        # Variance of t(df=3) is 3/(3-2) = 3 -> scale by sigma / sqrt(3)
        return rng.standard_t(3.0, size=size) * (sigma / math.sqrt(3.0))
    raise ValueError(kind)


def run_non_gaussian_suite() -> tuple[list[dict], dict]:
    sigma = 0.004
    eta = 0.012
    seeds = (0, 1, 2, 3, 4)

    # --- 1D Bratu catalog ---
    thetas_1d = [round(1.8 + 0.1 * k, 10) for k in range(11)]
    test_thetas_1d = [round(1.8 + 0.2 * k, 10) for k in range(6)]
    xs_1d = np.array([0.25, 0.50, 0.75])
    cat_1d = []
    for cl in BRATU_CLOSURES:
        for br in ("low", "high"):
            for th in thetas_1d:
                lam = cl.scale * th
                cat_1d.append({
                    "closure": cl.name, "branch": br, "theta": th, "lam": lam,
                    "obs": bratu_1d_profile(xs_1d, lam, br), "peak": bratu_1d_peak(lam, br),
                })
    cat_1d_map = {(c["closure"], c["branch"], round(c["theta"], 10)): c for c in cat_1d}

    # --- 2D Bratu catalog (n=23 FD) ---
    L23, curve23, fold23 = continue_bratu_2d(n=23, ds=0.25, max_steps=260, u_stop=5.5)
    thetas_2d = [round(3.6 + 0.2 * k, 10) for k in range(11)]
    test_thetas_2d = [round(3.6 + 0.4 * k, 10) for k in range(6)]
    cat_2d = []
    for cl in BRATU_CLOSURES:
        for br in ("low", "high"):
            for th in thetas_2d:
                lam = cl.scale * th
                u23, _ = solve_bratu_2d_exact(lam, br, 23, L23, curve23, fold23)
                cat_2d.append({
                    "closure": cl.name, "branch": br, "theta": th, "lam": lam,
                    "obs": sensor_values_2d(u23, 23), "peak": float(np.max(u23)),
                })
    cat_2d_map = {(c["closure"], c["branch"], round(c["theta"], 10)): c for c in cat_2d}

    # --- FK Thermal catalog (n=101 FD) ---
    L101, curve101, fold101 = continue_fk_1d(n=101, ds=0.05, max_steps=400, u_stop=4.5)
    lam_crit_fk = float(curve101[fold101]["lam"])
    thetas_fk = [round(0.28 + 0.02 * k, 10) for k in range(11)]
    test_thetas_fk = [round(0.28 + 0.04 * k, 10) for k in range(6)]
    cat_fk = []
    for cl in FK_CLOSURES:
        for br in ("low", "high"):
            for th in thetas_fk:
                lam = cl.scale * th
                u101, _ = solve_fk_1d_exact(lam, br, 101, L101, curve101, fold101)
                cat_fk.append({
                    "closure": cl.name, "branch": br, "theta": th, "lam": lam,
                    "obs": observe_fk_primary(u101), "peak": float(u101[0]),
                })
    cat_fk_map = {(c["closure"], c["branch"], round(c["theta"], 10)): c for c in cat_fk}
    low_pts = sorted(curve101[: fold101 + 1], key=lambda pt: pt["lam"])
    sp_lams = np.array([pt["lam"] for pt in low_pts])
    sp_obs = np.array([observe_fk_primary(pt["u"]) for pt in low_pts])
    sp_pk = np.array([pt["peak"] for pt in low_pts])
    obs_cs = [CubicSpline(sp_lams, sp_obs[:, j]) for j in range(3)]
    pk_cs = CubicSpline(sp_lams, sp_pk)
    def low_spline_fn(lam: float):
        return np.array([float(cs(lam)) for cs in obs_cs]), float(pk_cs(lam))

    rows = []
    for noise_kind in ("gaussian", "laplace", "student_t3"):
        for sys_name, closures, test_thetas, cat, cat_map, is_fk in [
            ("1D_Bratu", BRATU_CLOSURES, test_thetas_1d, cat_1d, cat_1d_map, False),
            ("2D_Bratu", BRATU_CLOSURES, test_thetas_2d, cat_2d, cat_2d_map, False),
            ("FK_Thermal", FK_CLOSURES, test_thetas_fk, cat_fk, cat_fk_map, True),
        ]:
            rng = np.random.default_rng(20261209 + hash((noise_kind, sys_name)) % 100000)
            cov_cnt, empty_cnt, viol_rob, viol_buf, viol_pt = 0, 0, 0, 0, 0
            designs_rob, designs_buf = [], []
            for cl in closures:
                for br in ("low", "high"):
                    for th in test_thetas:
                        for _ in seeds:
                            key = (cl.name, br, round(th, 10))
                            truth = cat_map[key]
                            y = truth["obs"] + sample_noise(rng, noise_kind, sigma, (3,))
                            if is_fk:
                                out = evaluate_fk_methods(
                                    y, cat, eta, truth["peak"], key, low_spline_fn, lam_crit_fk,
                                    buffer_delta_p=2.0 * eta,
                                )
                            else:
                                out = evaluate_set_inversion(
                                    y, cat, eta, truth["peak"], key,
                                    low_point_closure_name="maxwell_effective",
                                    buffer_delta_p=2.0 * eta,
                                )
                            cov_cnt += out["coverage"]
                            empty_cnt += out["empty_set"]
                            viol_rob += out["actions"]["proposed_robust"]["violation"]
                            viol_buf += out["actions"]["proposed_buffered"]["violation"]
                            viol_pt += out["actions"]["single_closure_point"]["violation"]
                            designs_rob.append(out["actions"]["proposed_robust"]["design"])
                            designs_buf.append(out["actions"]["proposed_buffered"]["design"])
            n_tot = 120
            ci_cov = wilson_ci(cov_cnt, n_tot)
            ci_vrob = wilson_ci(viol_rob, n_tot)
            rows.append({
                "system": sys_name,
                "noise_family": noise_kind,
                "n": n_tot,
                "coverage_count": cov_cnt,
                "coverage_rate": cov_cnt / n_tot,
                "coverage_ci_lo": ci_cov[0],
                "coverage_ci_hi": ci_cov[1],
                "empty_fallback_count": empty_cnt,
                "empty_fallback_rate": empty_cnt / n_tot,
                "robust_violations": viol_rob,
                "robust_viol_ci_hi": ci_vrob[1],
                "buffered_violations": viol_buf,
                "single_point_violations": viol_pt,
                "mean_design_robust": float(np.mean(designs_rob)),
                "mean_design_buffered": float(np.mean(designs_buf)),
            })

    # Independent solve_bvp cross-check of 1D Bratu and FK thermal branches at representative loadings
    x_bvp = np.linspace(0.0, 1.0, 101)
    # 1D Bratu at lam=2.5 (low & high)
    bratu_bvp_errs = {}
    for br, init_amp in [("low", 0.4), ("high", 2.5)]:
        y0 = np.vstack([init_amp * np.sin(np.pi * x_bvp), init_amp * np.pi * np.cos(np.pi * x_bvp)])
        sol = solve_bvp(
            lambda _x, y: np.vstack([y[1], -2.5 * np.exp(y[0])]),
            lambda ya, yb: np.array([ya[0], yb[0]]),
            x_bvp, y0, tol=1e-10, max_nodes=5000,
        )
        assert sol.success
        peak_bvp = float(sol.sol(0.5)[0])
        bratu_bvp_errs[br] = abs(peak_bvp - bratu_1d_peak(2.5, br))

    # FK Thermal at lam=0.45 (low & high)
    fk_bvp_errs = {}
    for br in ("low", "high"):
        u101, _ = solve_fk_1d_exact(0.45, br, 101, L101, curve101, fold101)
        du101 = np.gradient(u101, x_bvp)
        sol = solve_bvp(
            lambda _x, y: np.vstack([y[1], -0.45 * np.exp(y[0] / (1.0 + BETA_ACT * y[0]))]),
            lambda ya, yb: np.array([ya[1], yb[1] + BIOT * yb[0]]),
            x_bvp, np.vstack([u101, du101]), tol=1e-10, max_nodes=5000,
        )
        assert sol.success
        fk_bvp_errs[br] = abs(float(sol.y[0, 0]) - float(u101[0]))

    bvp_audit = {
        "bratu_1d_lam2p5_peak_diff_vs_solve_bvp": bratu_bvp_errs,
        "fk_thermal_lam0p45_peak_diff_vs_solve_bvp": fk_bvp_errs,
    }
    return rows, bvp_audit


def main() -> None:
    t0 = time.perf_counter()
    rows, bvp_audit = run_non_gaussian_suite()
    csv_path = RESULTS / "non_gaussian_stress_table.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    summary = {
        "status": "EXECUTED_NON_GAUSSIAN_AND_SOLVE_BVP_VERIFIED",
        "elapsed_s": time.perf_counter() - t0,
        "sigma_eps": 0.004,
        "eta_obs": 0.012,
        "buffer_delta_p": 0.024,
        "rows": rows,
        "solve_bvp_cross_check": bvp_audit,
    }
    (RESULTS / "non_gaussian_stress_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    manifest = {
        p.name: sha256_file(p)
        for p in sorted(RESULTS.glob("*"))
        if p.is_file() and p.name != "manifest_sha256.json"
    }
    (RESULTS / "manifest_sha256.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
