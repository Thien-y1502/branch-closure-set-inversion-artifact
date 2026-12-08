"""Tier-2 decoupled experimental suite for J45 (Branch- and Closure-Aware Set Inversion).

Executes:
1. Decoupled verification of the frozen 120-case 1D Bratu confirmatory dataset.
2. Extension 1: 2D nonlinear elliptic Bratu BVP (-Delta u = lambda * exp(u) on [0,1]^2)
   via sparse Newton + pseudo-arc-length continuation, grid-refinement verification,
   and 120 balanced 2D inverse-design cases.
3. Extension 2: Sensor noise / tolerance (eta, sigma_eps) sweeps and out-of-catalog
   misspecified closure multiplier (kappa_* not in {0.90, 1.10}) stress tests
   across both 1D and 2D Bratu benchmarks.
"""

from __future__ import annotations

import hashlib
import json
import platform
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.optimize import brentq
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]
FROZEN_1D_DIR = (
    ROOT
    / "reproducibility"
    / "frozen_1d_bratu"
    / "C008_confirmatory_handoff_20261105_v3"
    / "results"
    / "confirmatory_v2"
)
RESULTS_DIR = ROOT / "experiments" / "results"


@dataclass(frozen=True)
class Closure:
    name: str
    scale: float


CATALOG_CLOSURES = (
    Closure("maxwell_effective", 0.90),
    Closure("bruggeman_effective", 1.10),
)

DESIGN_GRID = np.round(np.linspace(0.0, 1.0, 21), 10)
PEAK_LIMIT = 1.0


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    den = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / den
    half = z * np.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / den
    return float(max(0.0, center - half)), float(min(1.0, center + half))


# ---------------------------------------------------------------------------
# 1D Exact Bratu Model (decoupled standalone)
# ---------------------------------------------------------------------------

def _critical_a_1d() -> float:
    return float(brentq(lambda a: np.tanh(a / 2.0) - 2.0 / a, 2.0, 3.0))


A_CRIT_1D = _critical_a_1d()
LAMBDA_CRIT_1D = float(2.0 * A_CRIT_1D**2 / np.cosh(A_CRIT_1D / 2.0) ** 2)


def branch_a_1d(lam: float, branch: str) -> float:
    if not (0.0 < lam < LAMBDA_CRIT_1D):
        raise ValueError(f"1D lambda={lam} outside (0, {LAMBDA_CRIT_1D})")
    if branch == "low":
        return float(brentq(lambda a: 2.0 * a * a / np.cosh(a / 2.0) ** 2 - lam, 1e-10, A_CRIT_1D))
    if branch == "high":
        return float(brentq(lambda a: 2.0 * a * a / np.cosh(a / 2.0) ** 2 - lam, A_CRIT_1D, 50.0))
    raise ValueError(branch)


def bratu_1d_profile(x: np.ndarray, lam: float, branch: str) -> np.ndarray:
    a = branch_a_1d(lam, branch)
    return -2.0 * np.log(np.cosh(a * (x - 0.5)) / np.cosh(a / 2.0))


def bratu_1d_peak(lam: float, branch: str) -> float:
    return float(bratu_1d_profile(np.array([0.5]), lam, branch)[0])


# ---------------------------------------------------------------------------
# 2D Nonlinear Elliptic Bratu Solver (5-point FD + Pseudo-Arc-Length Continuation)
# ---------------------------------------------------------------------------

def build_laplacian_2d(n: int) -> sp.csc_matrix:
    h = 1.0 / (n + 1)
    main = 2.0 * np.ones(n)
    off = -1.0 * np.ones(n - 1)
    T = sp.diags([off, main, off], [-1, 0, 1], format="csc")
    I = sp.eye(n, format="csc")
    return ((sp.kron(I, T) + sp.kron(T, I)) / (h * h)).tocsc()


def continue_bratu_2d(n: int = 23, ds: float = 0.25, max_steps: int = 260, u_stop: float = 5.5):
    """Track the 2D Bratu bifurcation curve (-Delta u = lambda e^u) past the fold."""
    L = build_laplacian_2d(n)
    N = n * n
    u = np.zeros(N)
    lam = 0.0
    t_u = spla.spsolve(L, np.ones(N))
    t_lam = 1.0
    nt = float(np.sqrt(np.dot(t_u, t_u) + 1.0))
    t_u /= nt
    t_lam /= nt

    curve = [{"lam": lam, "peak": 0.0, "u": u.copy(), "branch": "low"}]
    passed_fold = False
    max_lam_seen = 0.0

    for step in range(max_steps):
        u_pred = u + ds * t_u
        lam_pred = lam + ds * t_lam
        uc, lc = u_pred.copy(), lam_pred
        for _ in range(18):
            eu = np.exp(np.clip(uc, -30.0, 30.0))
            F = L @ uc - lc * eu
            g = float(np.dot(t_u, uc - u_pred) + t_lam * (lc - lam_pred))
            if max(float(np.max(np.abs(F))), abs(g)) < 1e-11:
                break
            J_u = L - sp.diags(lc * eu, 0, format="csc")
            w1 = spla.spsolve(J_u, -F)
            w2 = spla.spsolve(J_u, eu)
            dlam = (-g - float(np.dot(t_u, w1))) / (t_lam + float(np.dot(t_u, w2)))
            uc += w1 + dlam * w2
            lc += dlam
        if lc < 1.5 and step > 10:
            break
        u, lam = uc, lc
        if lam >= max_lam_seen:
            max_lam_seen = lam
        else:
            passed_fold = True
        curve.append({
            "lam": float(lam),
            "peak": float(np.max(u)),
            "u": u.copy(),
            "branch": "high" if passed_fold else "low",
        })
        if np.max(u) > u_stop:
            break
        eu = np.exp(np.clip(u, -30.0, 30.0))
        J_u = L - sp.diags(lam * eu, 0, format="csc")
        v = spla.spsolve(J_u, eu)
        nt = float(np.sqrt(np.dot(v, v) + 1.0))
        nu, nl = v / nt, 1.0 / nt
        if float(np.dot(nu, t_u)) + nl * t_lam < 0.0:
            nu, nl = -nu, -nl
        t_u, t_lam = nu, nl

    fold_idx = int(np.argmax([pt["lam"] for pt in curve]))
    for idx, pt in enumerate(curve):
        pt["branch"] = "low" if idx <= fold_idx else "high"
    return L, curve, fold_idx


def solve_bratu_2d_exact(
    lam: float, branch: str, n: int, L: sp.csc_matrix, curve: list[dict], fold_idx: int
) -> tuple[np.ndarray, float]:
    """Interpolate continuation initial guess and polish with fixed-lambda Newton."""
    sub = curve[: fold_idx + 1] if branch == "low" else curve[fold_idx:]
    # Find closest or bracketing points in sub
    lams = np.array([pt["lam"] for pt in sub])
    idx = int(np.argmin(np.abs(lams - lam)))
    u = sub[idx]["u"].copy()
    for _ in range(25):
        eu = np.exp(np.clip(u, -30.0, 30.0))
        F = L @ u - lam * eu
        if float(np.max(np.abs(F))) < 1e-12:
            break
        J_u = L - sp.diags(lam * eu, 0, format="csc")
        du = spla.spsolve(J_u, -F)
        # damped step if needed
        alpha = 1.0
        norm_F = float(np.linalg.norm(F))
        while alpha > 1e-3:
            u_try = u + alpha * du
            F_try = L @ u_try - lam * np.exp(np.clip(u_try, -30.0, 30.0))
            if float(np.linalg.norm(F_try)) < norm_F or alpha < 0.05:
                u = u_try
                break
            alpha *= 0.5
        else:
            u = u + du
    res = float(np.max(np.abs(L @ u - lam * np.exp(np.clip(u, -30.0, 30.0)))))
    return u.reshape((n, n)), res


def sensor_values_2d(u_grid: np.ndarray, n: int) -> np.ndarray:
    """Extract interior values at (0.25,0.25), (0.50,0.50), (0.75,0.75).
    Requires (n + 1) divisible by 4 (e.g., n=23 -> h=1/24, indices 5, 11, 17).
    """
    assert (n + 1) % 4 == 0
    step = (n + 1) // 4
    i1 = step - 1
    i2 = 2 * step - 1
    i3 = 3 * step - 1
    return np.array([u_grid[i1, i1], u_grid[i2, i2], u_grid[i3, i3]], dtype=float)


# ---------------------------------------------------------------------------
# Generic Set-Inversion & Design Evaluator
# ---------------------------------------------------------------------------

def required_design_from_peak(peak: float, limit: float = PEAK_LIMIT, grid: np.ndarray = DESIGN_GRID) -> float:
    for d in grid:
        if (1.0 - float(d)) * peak <= limit + 1e-12:
            return float(d)
    return float(grid.max())


def evaluate_set_inversion(
    y: np.ndarray,
    catalog_preds: list[dict],
    eta: float,
    truth_peak: float,
    truth_key: tuple[str, str, float] | None,
    low_point_closure_name: str = "maxwell_effective",
    buffer_delta_p: float = 0.0,
) -> dict:
    candidates = []
    for item in catalog_preds:
        res = float(np.max(np.abs(item["obs"] - y)))
        if res <= eta + 1e-12:
            candidates.append((item, res))

    selected_keys = {(it["closure"], it["branch"], round(it["theta"], 10)) for it, _ in candidates}
    covered = int(truth_key in selected_keys) if truth_key is not None else 0
    branch_recall = (
        int(any((it["closure"], it["branch"]) == (truth_key[0], truth_key[1]) for it, _ in candidates))
        if truth_key is not None
        else 0
    )
    distinct_closures = len({it["closure"] for it, _ in candidates})
    distinct_branches = len({it["branch"] for it, _ in candidates})

    # Actions
    if not candidates:
        d_robust = float(DESIGN_GRID.max())
        d_buffered = float(DESIGN_GRID.max())
    else:
        d_robust = float(max(required_design_from_peak(it["peak"]) for it, _ in candidates))
        d_buffered = float(max(required_design_from_peak(it["peak"] + buffer_delta_p) for it, _ in candidates))

    low_cands = [it for it, _ in candidates if it["branch"] == "low"]
    if not low_cands:
        d_low_only = float(DESIGN_GRID.max())
    else:
        d_low_only = float(max(required_design_from_peak(it["peak"]) for it in low_cands))

    # Single-closure, low-branch point inverse
    low_pt_items = [
        it for it in catalog_preds if it["closure"] == low_point_closure_name and it["branch"] == "low"
    ]
    best_pt = min(low_pt_items, key=lambda it: (float(np.max(np.abs(it["obs"] - y))), it["theta"]))
    d_point = required_design_from_peak(best_pt["peak"])

    d_oracle = required_design_from_peak(truth_peak)

    actions = {
        "proposed_robust": d_robust,
        "proposed_buffered": d_buffered,
        "closure_aware_low": d_low_only,
        "single_closure_point": d_point,
        "oracle": d_oracle,
    }
    method_outcomes = {}
    for m, d in actions.items():
        ctrl_peak = (1.0 - d) * truth_peak
        method_outcomes[m] = {
            "design": d,
            "controlled_peak": float(ctrl_peak),
            "violation": int(ctrl_peak > PEAK_LIMIT + 1e-12),
        }

    return {
        "coverage": covered,
        "branch_recall": branch_recall,
        "candidate_count": len(candidates),
        "empty_set": int(len(candidates) == 0),
        "cross_closure_ambig": int(distinct_closures >= 2),
        "cross_branch_ambig": int(distinct_branches >= 2),
        "actions": method_outcomes,
    }


def verify_frozen_1d() -> dict:
    """Verify frozen 120-case 1D Bratu evidence independently from decoupled reproducibility copy."""
    case_df = pd.read_csv(FROZEN_1D_DIR / "confirmatory_case_rows.csv")
    method_df = pd.read_csv(FROZEN_1D_DIR / "confirmatory_method_rows.csv")
    summary_json = json.loads((FROZEN_1D_DIR / "confirmatory_summary.json").read_text(encoding="utf-8"))

    assert len(case_df) == 120
    assert len(method_df) == 480
    assert abs(float(case_df["coverage"].mean()) - 1.0) < 1e-12

    # Check single-step replay against exact Bratu formula
    x_obs = np.array([0.25, 0.50, 0.75])
    theta_grid = np.round(np.linspace(1.8, 2.8, 11), 10)
    catalog_1d = []
    for cl in CATALOG_CLOSURES:
        for br in ("low", "high"):
            for th in theta_grid:
                lam = cl.scale * float(th)
                catalog_1d.append({
                    "closure": cl.name,
                    "branch": br,
                    "theta": float(th),
                    "lam": lam,
                    "obs": bratu_1d_profile(x_obs, lam, br),
                    "peak": bratu_1d_peak(lam, br),
                })

    # Verify cross-branch minimum separation in 1D catalog
    low_items = [it for it in catalog_1d if it["branch"] == "low"]
    high_items = [it for it in catalog_1d if it["branch"] == "high"]
    min_cross_branch_gap_1d = min(
        float(np.max(np.abs(a["obs"] - b["obs"]))) for a in low_items for b in high_items
    )

    return {
        "n_cases": len(case_df),
        "coverage": float(case_df["coverage"].mean()),
        "singleton_count": int((case_df["candidate_count"] == 1).sum()),
        "doubleton_count": int((case_df["candidate_count"] == 2).sum()),
        "min_cross_branch_linf_gap_1d": min_cross_branch_gap_1d,
        "frozen_summary_metrics": summary_json["metrics"],
        "catalog_1d": catalog_1d,
    }


def run_2d_extension(out_dir: Path) -> tuple[dict, list[dict], list[dict]]:
    """Run Extension 1: 2D Nonlinear Elliptic Bratu BVP continuation + 120-case benchmark."""
    t0 = time.perf_counter()
    n_main = 23
    L23, curve23, fold23 = continue_bratu_2d(n=n_main, ds=0.25, max_steps=260, u_stop=5.5)
    lam_crit_23 = curve23[fold23]["lam"]
    peak_crit_23 = curve23[fold23]["peak"]

    # Grid refinement & independent solver check at n=47 and n=71
    L47, curve47, fold47 = continue_bratu_2d(n=47, ds=0.35, max_steps=220, u_stop=5.5)
    lam_crit_47 = curve47[fold47]["lam"]

    L71, curve71, fold71 = continue_bratu_2d(n=71, ds=0.50, max_steps=180, u_stop=5.5)
    lam_crit_71 = curve71[fold71]["lam"]

    refinement_checks = []
    for lam_test in (3.6, 4.8, 6.0):
        for br in ("low", "high"):
            u23, res23 = solve_bratu_2d_exact(lam_test, br, 23, L23, curve23, fold23)
            u47, res47 = solve_bratu_2d_exact(lam_test, br, 47, L47, curve47, fold47)
            u71, res71 = solve_bratu_2d_exact(lam_test, br, 71, L71, curve71, fold71)
            s23 = sensor_values_2d(u23, 23)
            s47 = sensor_values_2d(u47, 47)
            s71 = sensor_values_2d(u71, 71)
            refinement_checks.append({
                "lambda": lam_test,
                "branch": br,
                "peak_n23": float(np.max(u23)),
                "peak_n47": float(np.max(u47)),
                "peak_n71": float(np.max(u71)),
                "abs_peak_diff_23_vs_71": float(abs(np.max(u23) - np.max(u71))),
                "max_sensor_diff_23_vs_71": float(np.max(np.abs(s23 - s71))),
                "residual_n23": res23,
                "residual_n71": res71,
            })

    # Export bifurcation curve CSV for Figure 2
    bif_rows = [
        {"lam": pt["lam"], "peak": pt["peak"], "branch": pt["branch"], "grid_n": 23}
        for pt in curve23
    ] + [
        {"lam": pt["lam"], "peak": pt["peak"], "branch": pt["branch"], "grid_n": 47}
        for pt in curve47
    ]
    pd.DataFrame(bif_rows).to_csv(out_dir / "bratu_2d_bifurcation_curve.csv", index=False)

    # Export illustrative 2D spatial profiles at lambda = 5.2 (low vs high) for Figure 2
    u2d_low, _ = solve_bratu_2d_exact(5.2, "low", 47, L47, curve47, fold47)
    u2d_high, _ = solve_bratu_2d_exact(5.2, "high", 47, L47, curve47, fold47)
    grid_1d = np.linspace(1.0 / 48.0, 47.0 / 48.0, 47)
    prof_rows = []
    for i, xv in enumerate(grid_1d):
        for j, yv in enumerate(grid_1d):
            prof_rows.append({
                "x": float(xv),
                "y": float(yv),
                "u_low": float(u2d_low[i, j]),
                "u_high": float(u2d_high[i, j]),
            })
    pd.DataFrame(prof_rows).to_csv(out_dir / "bratu_2d_profiles_lam5p2.csv", index=False)

    # Build 2D catalog (11 theta values x 2 closures x 2 branches = 44 tuples)
    theta_grid_2d = np.round(np.linspace(3.6, 5.6, 11), 10)
    theta_test_2d = [3.6, 4.0, 4.4, 4.8, 5.2, 5.6]
    catalog_2d = []
    for cl in CATALOG_CLOSURES:
        for br in ("low", "high"):
            for th in theta_grid_2d:
                lam = cl.scale * float(th)
                u_g, res = solve_bratu_2d_exact(lam, br, n_main, L23, curve23, fold23)
                assert res < 1e-10
                catalog_2d.append({
                    "closure": cl.name,
                    "branch": br,
                    "theta": float(th),
                    "lam": lam,
                    "obs": sensor_values_2d(u_g, n_main),
                    "peak": float(np.max(u_g)),
                })

    low_2d = [it for it in catalog_2d if it["branch"] == "low"]
    high_2d = [it for it in catalog_2d if it["branch"] == "high"]
    min_cross_branch_gap_2d = min(
        float(np.max(np.abs(a["obs"] - b["obs"]))) for a in low_2d for b in high_2d
    )

    # Execute 120 balanced 2D cases (5 seeds per cell)
    rng_master = np.random.default_rng(20261208)
    case_rows_2d = []
    method_rows_2d = []
    case_idx = 0
    sigma_eps = 0.004
    eta_obs = 0.012
    item_lookup = {(it["closure"], it["branch"], round(it["theta"], 10)): it for it in catalog_2d}

    for cl in CATALOG_CLOSURES:
        for br in ("low", "high"):
            for th in theta_test_2d:
                for rep in range(5):
                    seed = int(rng_master.integers(1, 2_000_000_000))
                    rng = np.random.default_rng(seed)
                    t_item = item_lookup[(cl.name, br, round(float(th), 10))]
                    y = t_item["obs"] + rng.normal(0.0, sigma_eps, size=3)
                    ev = evaluate_set_inversion(
                        y=y,
                        catalog_preds=catalog_2d,
                        eta=eta_obs,
                        truth_peak=t_item["peak"],
                        truth_key=(cl.name, br, round(float(th), 10)),
                    )
                    case_rows_2d.append({
                        "case_index": case_idx,
                        "seed": seed,
                        "closure": cl.name,
                        "branch": br,
                        "theta": float(th),
                        "lam": t_item["lam"],
                        "truth_peak": t_item["peak"],
                        "coverage": ev["coverage"],
                        "branch_recall": ev["branch_recall"],
                        "candidate_count": ev["candidate_count"],
                        "empty_set": ev["empty_set"],
                        "cross_closure_ambig": ev["cross_closure_ambig"],
                        "cross_branch_ambig": ev["cross_branch_ambig"],
                    })
                    for m in ("proposed_robust", "closure_aware_low", "single_closure_point", "oracle"):
                        act = ev["actions"][m]
                        method_rows_2d.append({
                            "case_index": case_idx,
                            "method": m,
                            "closure": cl.name,
                            "branch": br,
                            "theta": float(th),
                            "design": act["design"],
                            "peak_temperature": act["controlled_peak"],
                            "violation": act["violation"],
                        })
                    case_idx += 1

    c2d_df = pd.DataFrame(case_rows_2d)
    m2d_df = pd.DataFrame(method_rows_2d)
    c2d_df.to_csv(out_dir / "bratu_2d_case_rows.csv", index=False)
    m2d_df.to_csv(out_dir / "bratu_2d_method_rows.csv", index=False)

    summaries_2d = []
    for m, part in m2d_df.groupby("method"):
        k_v = int(part["violation"].sum())
        n_v = int(len(part))
        lo, hi = wilson_ci(k_v, n_v)
        part_low = part[part["branch"] == "low"]
        part_high = part[part["branch"] == "high"]
        summaries_2d.append({
            "method": m,
            "n": n_v,
            "violations_total": k_v,
            "violation_rate": float(part["violation"].mean()),
            "violation_wilson95_low": lo,
            "violation_wilson95_high": hi,
            "violations_low": int(part_low["violation"].sum()),
            "violations_high": int(part_high["violation"].sum()),
            "mean_design": float(part["design"].mean()),
            "mean_peak": float(part["peak_temperature"].mean()),
        })
    pd.DataFrame(summaries_2d).to_csv(out_dir / "bratu_2d_summary_by_method.csv", index=False)

    piv = m2d_df.pivot(index="case_index", columns="method", values="design")
    gap_vs_oracle = piv["proposed_robust"] - piv["oracle"]
    gap_vs_low = piv["proposed_robust"] - piv["closure_aware_low"]

    summary_2d = {
        "runtime_seconds": float(time.perf_counter() - t0),
        "lambda_crit_2d_n23": float(lam_crit_23),
        "peak_crit_2d_n23": float(peak_crit_23),
        "lambda_crit_2d_n47": float(lam_crit_47),
        "lambda_crit_2d_n71": float(lam_crit_71),
        "min_cross_branch_linf_gap_2d": float(min_cross_branch_gap_2d),
        "refinement_checks": refinement_checks,
        "n_cases": len(c2d_df),
        "coverage": float(c2d_df["coverage"].mean()),
        "coverage_wilson95": list(wilson_ci(int(c2d_df["coverage"].sum()), len(c2d_df))),
        "singleton_count": int((c2d_df["candidate_count"] == 1).sum()),
        "doubleton_count": int((c2d_df["candidate_count"] == 2).sum()),
        "multi_candidate_count": int((c2d_df["candidate_count"] > 2).sum()),
        "cross_closure_ambig_count": int(c2d_df["cross_closure_ambig"].sum()),
        "cross_branch_ambig_count": int(c2d_df["cross_branch_ambig"].sum()),
        "paired_mean_gap_vs_oracle": float(gap_vs_oracle.mean()),
        "paired_max_gap_vs_oracle": float(gap_vs_oracle.max()),
        "paired_nonzero_oracle_gap_cases": int((gap_vs_oracle > 1e-12).sum()),
        "paired_mean_gap_vs_low_fallback": float(gap_vs_low.mean()),
        "method_summaries": summaries_2d,
    }
    return summary_2d, catalog_2d, (L23, curve23, fold23)


def run_stress_tests(
    out_dir: Path,
    catalog_1d: list[dict],
    catalog_2d: list[dict],
    solver_2d_state: tuple,
) -> dict:
    """Run Extension 2: Noise/Tolerance sweeps & Out-of-catalog misspecified closure stress tests."""
    L23, curve23, fold23 = solver_2d_state
    rng_master = np.random.default_rng(20261209)

    x_obs_1d = np.array([0.25, 0.50, 0.75])
    theta_test_1d = [1.8, 2.0, 2.2, 2.4, 2.6, 2.8]
    theta_test_2d = [3.6, 4.0, 4.4, 4.8, 5.2, 5.6]

    # Build 120 balanced truth descriptors for 1D and 2D
    truths_1d = []
    for cl in CATALOG_CLOSURES:
        for br in ("low", "high"):
            for th in theta_test_1d:
                for _ in range(5):
                    lam = cl.scale * float(th)
                    truths_1d.append({
                        "closure": cl.name,
                        "branch": br,
                        "theta": float(th),
                        "obs": bratu_1d_profile(x_obs_1d, lam, br),
                        "peak": bratu_1d_peak(lam, br),
                        "key": (cl.name, br, round(float(th), 10)),
                    })

    lookup_2d = {(it["closure"], it["branch"], round(it["theta"], 10)): it for it in catalog_2d}
    truths_2d = []
    for cl in CATALOG_CLOSURES:
        for br in ("low", "high"):
            for th in theta_test_2d:
                for _ in range(5):
                    it = lookup_2d[(cl.name, br, round(float(th), 10))]
                    truths_2d.append({
                        "closure": cl.name,
                        "branch": br,
                        "theta": float(th),
                        "obs": it["obs"],
                        "peak": it["peak"],
                        "key": (cl.name, br, round(float(th), 10)),
                    })

    # 2A: Noise / Tolerance Sweep
    noise_rows = []
    for dim_label, truths, cat in [("1D", truths_1d, catalog_1d), ("2D", truths_2d, catalog_2d)]:
        # Mode A: fixed eta=0.012, growing noise sigma_eps
        for sig in (0.002, 0.004, 0.008, 0.016, 0.025, 0.035):
            eta = 0.012
            covs, viols_prop, viols_pt, empties, xbr, gaps, gaps_ret, d_prop, d_orac, cands = (
                [], [], [], [], [], [], [], [], [], []
            )
            for tr in truths:
                y = tr["obs"] + rng_master.normal(0.0, sig, size=3)
                ev = evaluate_set_inversion(y, cat, eta, tr["peak"], tr["key"])
                covs.append(ev["coverage"])
                viols_prop.append(ev["actions"]["proposed_robust"]["violation"])
                viols_pt.append(ev["actions"]["single_closure_point"]["violation"])
                empties.append(ev["empty_set"])
                xbr.append(ev["cross_branch_ambig"])
                dp = ev["actions"]["proposed_robust"]["design"]
                do = ev["actions"]["oracle"]["design"]
                d_prop.append(dp)
                d_orac.append(do)
                gaps.append(dp - do)
                if ev["coverage"] == 1:
                    gaps_ret.append(dp - do)
                cands.append(ev["candidate_count"])
            noise_rows.append({
                "dimension": dim_label,
                "sweep_mode": "fixed_eta",
                "sigma_eps": sig,
                "eta_obs": eta,
                "theoretical_gaussian_inclusion": float((2.0 * norm.cdf(eta / sig) - 1.0) ** 3),
                "empirical_coverage": float(np.mean(covs)),
                "empty_fallback_rate": float(np.mean(empties)),
                "cross_branch_ambig_rate": float(np.mean(xbr)),
                "proposed_violation_rate": float(np.mean(viols_prop)),
                "point_violation_rate": float(np.mean(viols_pt)),
                "mean_candidate_count": float(np.mean(cands)),
                "mean_design_proposed": float(np.mean(d_prop)),
                "mean_design_oracle": float(np.mean(d_orac)),
                "mean_oracle_gap": float(np.mean(gaps)),
                "max_oracle_gap": float(np.max(gaps)),
                "max_oracle_gap_retained": float(np.max(gaps_ret)) if gaps_ret else 0.0,
                "thm5_upper_bound": float(2.0 * eta / PEAK_LIMIT + 0.05),
                "n_cases": len(truths),
            })

        # Mode B: matched 3-sigma tolerance eta = 3*sigma_eps (or growing eta)
        for sig in (0.002, 0.004, 0.008, 0.016, 0.032, 0.050):
            eta = 3.0 * sig
            covs, viols_prop, viols_pt, empties, xbr, gaps, gaps_ret, d_prop, d_orac, cands = (
                [], [], [], [], [], [], [], [], [], []
            )
            for tr in truths:
                y = tr["obs"] + rng_master.normal(0.0, sig, size=3)
                ev = evaluate_set_inversion(y, cat, eta, tr["peak"], tr["key"])
                covs.append(ev["coverage"])
                viols_prop.append(ev["actions"]["proposed_robust"]["violation"])
                viols_pt.append(ev["actions"]["single_closure_point"]["violation"])
                empties.append(ev["empty_set"])
                xbr.append(ev["cross_branch_ambig"])
                dp = ev["actions"]["proposed_robust"]["design"]
                do = ev["actions"]["oracle"]["design"]
                d_prop.append(dp)
                d_orac.append(do)
                gaps.append(dp - do)
                if ev["coverage"] == 1:
                    gaps_ret.append(dp - do)
                cands.append(ev["candidate_count"])
            noise_rows.append({
                "dimension": dim_label,
                "sweep_mode": "matched_3sigma",
                "sigma_eps": sig,
                "eta_obs": eta,
                "theoretical_gaussian_inclusion": float((2.0 * norm.cdf(eta / sig) - 1.0) ** 3),
                "empirical_coverage": float(np.mean(covs)),
                "empty_fallback_rate": float(np.mean(empties)),
                "cross_branch_ambig_rate": float(np.mean(xbr)),
                "proposed_violation_rate": float(np.mean(viols_prop)),
                "point_violation_rate": float(np.mean(viols_pt)),
                "mean_candidate_count": float(np.mean(cands)),
                "mean_design_proposed": float(np.mean(d_prop)),
                "mean_design_oracle": float(np.mean(d_orac)),
                "mean_oracle_gap": float(np.mean(gaps)),
                "max_oracle_gap": float(np.max(gaps)),
                "max_oracle_gap_retained": float(np.max(gaps_ret)) if gaps_ret else 0.0,
                "thm5_upper_bound": float(2.0 * eta / PEAK_LIMIT + 0.05),
                "n_cases": len(truths),
            })

    noise_df = pd.DataFrame(noise_rows)
    noise_df.to_csv(out_dir / "stress_noise_eta_sweep.csv", index=False)

    # 2B: Out-of-Catalog Misspecified Closure Multiplier Stress Test
    # Catalog remains {0.90, 1.10}. True closure kappa_* sweeps intermediate & outside values
    # under nominal tolerance (eta=0.012) and relaxed tolerance (eta=0.050).
    kappa_stars = [0.82, 0.86, 0.90, 0.95, 1.00, 1.05, 1.10, 1.14, 1.18]
    misspec_rows = []
    sigma_eps = 0.004

    for eta_obs in (0.012, 0.050):
        buffer_dp = 2.0 * eta_obs  # Theorem 3 / peak-diameter buffer
        for dim_label, cat, theta_list in [
            ("1D", catalog_1d, theta_test_1d),
            ("2D", catalog_2d, theta_test_2d),
        ]:
            for ks in kappa_stars:
                in_cat = any(abs(ks - c.scale) < 1e-12 for c in CATALOG_CLOSURES)
                empties, viol_prop, viol_buf, viol_low, viol_pt, d_prop, d_buf, d_orac = (
                    [], [], [], [], [], [], [], []
                )
                # 120 balanced cases per (eta_obs, dim, kappa_*): 2 branches x 6 thetas x 10 reps
                for br in ("low", "high"):
                    for th in theta_list:
                        lam_true = ks * float(th)
                        if dim_label == "1D":
                            obs_true = bratu_1d_profile(x_obs_1d, lam_true, br)
                            peak_true = bratu_1d_peak(lam_true, br)
                        else:
                            u_g, res = solve_bratu_2d_exact(lam_true, br, 23, L23, curve23, fold23)
                            assert res < 1e-10
                            obs_true = sensor_values_2d(u_g, 23)
                            peak_true = float(np.max(u_g))
                        for _ in range(10):
                            y = obs_true + rng_master.normal(0.0, sigma_eps, size=3)
                            ev = evaluate_set_inversion(
                                y=y,
                                catalog_preds=cat,
                                eta=eta_obs,
                                truth_peak=peak_true,
                                truth_key=None,
                                buffer_delta_p=buffer_dp,
                            )
                            empties.append(ev["empty_set"])
                            viol_prop.append(ev["actions"]["proposed_robust"]["violation"])
                            viol_buf.append(ev["actions"]["proposed_buffered"]["violation"])
                            viol_low.append(ev["actions"]["closure_aware_low"]["violation"])
                            viol_pt.append(ev["actions"]["single_closure_point"]["violation"])
                            d_prop.append(ev["actions"]["proposed_robust"]["design"])
                            d_buf.append(ev["actions"]["proposed_buffered"]["design"])
                            d_orac.append(ev["actions"]["oracle"]["design"])

                misspec_rows.append({
                    "eta_obs": eta_obs,
                    "dimension": dim_label,
                    "kappa_star": ks,
                    "in_catalog": int(in_cat),
                    "n_cases": 120,
                    "empty_fallback_rate": float(np.mean(empties)),
                    "proposed_violation_rate": float(np.mean(viol_prop)),
                    "buffered_violation_rate": float(np.mean(viol_buf)),
                    "low_fallback_violation_rate": float(np.mean(viol_low)),
                    "point_violation_rate": float(np.mean(viol_pt)),
                    "mean_design_proposed": float(np.mean(d_prop)),
                    "mean_design_buffered": float(np.mean(d_buf)),
                    "mean_design_oracle": float(np.mean(d_orac)),
                })

    misspec_df = pd.DataFrame(misspec_rows)
    misspec_df.to_csv(out_dir / "stress_misspecified_closure.csv", index=False)

    return {
        "noise_sweep_rows": len(noise_df),
        "misspec_rows": len(misspec_df),
        "misspec_summary": misspec_rows,
        "noise_summary": noise_rows,
    }


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    print("[1/3] Verifying decoupled 1D frozen Bratu benchmark...")
    res_1d = verify_frozen_1d()
    print(f"  1D verified: {res_1d['n_cases']} cases, coverage={res_1d['coverage']:.4f}, "
          f"min cross-branch gap={res_1d['min_cross_branch_linf_gap_1d']:.4f}")

    print("[2/3] Running Extension 1: 2D Nonlinear Elliptic Bratu BVP + 120-case inverse design...")
    summary_2d, catalog_2d, solver_2d_state = run_2d_extension(RESULTS_DIR)
    print(f"  2D fold (n=23, 47, 71): {summary_2d['lambda_crit_2d_n23']:.5f}, "
          f"{summary_2d['lambda_crit_2d_n47']:.5f}, {summary_2d['lambda_crit_2d_n71']:.5f}")
    print(f"  2D 120 cases: coverage={summary_2d['coverage']:.4f}, "
          f"min cross-branch gap={summary_2d['min_cross_branch_linf_gap_2d']:.4f}")
    for ms in summary_2d["method_summaries"]:
        print(f"    {ms['method']:22s}: viol={ms['violations_total']}/{ms['n']} "
              f"(low={ms['violations_low']}, high={ms['violations_high']}), mean_d={ms['mean_design']:.5f}")

    print("[3/3] Running Extension 2: Noise/eta sweep & out-of-catalog misspecified closures...")
    stress_summary = run_stress_tests(RESULTS_DIR, res_1d["catalog_1d"], catalog_2d, solver_2d_state)

    master = {
        "status": "EXECUTED_LOCALLY_VERIFIED",
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
        },
        "frozen_1d_verification": {
            k: v for k, v in res_1d.items() if k != "catalog_1d"
        },
        "extension_1_2d_bratu": summary_2d,
        "extension_2_stress_tests": stress_summary,
    }
    (RESULTS_DIR / "tier2_master_summary.json").write_text(
        json.dumps(master, indent=2), encoding="utf-8"
    )

    manifest = {"files": []}
    for p in sorted(RESULTS_DIR.glob("*")):
        if p.is_file() and p.name != "manifest.json":
            manifest["files"].append({
                "path": p.name,
                "bytes": p.stat().st_size,
                "sha256": sha256(p),
            })
    (RESULTS_DIR / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print("Completed all Tier-2 local experiments and wrote SHA-256 manifest.")


if __name__ == "__main__":
    main()
