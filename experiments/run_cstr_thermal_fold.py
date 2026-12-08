"""Second Real Fold-Bifurcation Engineering System for J45:
1D Frank-Kamenetskii Exothermic Li-Ion / Catalytic Slab Thermal Runaway BVP
with Convective Robin Cooling and Noisy Temperature + Heat-Flux Observations.

Governing BVP on x in [0, 1]:
    -u''(x) = lambda * exp(u(x) / (1 + beta_act * u(x)))
    u'(0) = 0,   -u'(1) = Bi * u(1)
where:
    u(x): dimensionless excess temperature above ambient
    lambda = kappa_c * theta: Frank-Kamenetskii thermal loading with closure multiplier kappa_c
    Bi = 4.0: Biot convective cooling number
    beta_act = 0.02: finite activation-energy ratio (Arrhenius nonlinearity)

Observations:
    Primary sensor vector: G(q) = [u(0.0), u(0.5), q_wall], where q_wall = -u'(1) = Bi * u(1)
    Hidden-core variant:   G_surf(q) = [u(0.5), u(1.0), q_wall] (core peak P(q)=u(0.0) unmeasured)

Compares branch- and closure-aware set-inversion verifier (proposed_robust, proposed_buffered)
against unconstrained residual baselines (single_closure_point, unconstrained_allbranch_point,
unconstrained_continuous_low, closure_aware_low) and truth-informed oracle.
"""

from __future__ import annotations

import hashlib
import json
import platform
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.integrate import solve_ivp
from scipy.optimize import minimize_scalar
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "experiments" / "results"


@dataclass(frozen=True)
class ThermalClosure:
    name: str
    scale: float


CATALOG_CLOSURES = (
    ThermalClosure("effective_cond_low", 0.90),
    ThermalClosure("effective_cond_high", 1.10),
)

BIOT = 4.0
BETA_ACT = 0.02
PEAK_LIMIT = 1.0
DESIGN_GRID = np.round(np.linspace(0.0, 1.0, 21), 10)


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
# 1D Frank-Kamenetskii Arrhenius BVP Solver (FD + Pseudo-Arc-Length Continuation)
# ---------------------------------------------------------------------------

def build_robin_laplacian_1d(n: int, bi: float = BIOT) -> sp.csc_matrix:
    """2nd-order finite-difference -d^2/dx^2 on x_j = j/(n-1), j=0..n-1.
    Neumann u'(0)=0 at j=0, Robin -u'(1)=Bi*u(1) at j=n-1 via ghost nodes.
    """
    h = 1.0 / (n - 1)
    main = 2.0 * np.ones(n)
    main[-1] = 2.0 * (1.0 + h * bi)
    upper = -1.0 * np.ones(n - 1)
    upper[0] = -2.0
    lower = -1.0 * np.ones(n - 1)
    lower[-1] = -2.0
    L = sp.diags([lower, main, upper], [-1, 0, 1], format="csc") / (h * h)
    return L


def arrhenius_f_df(u: np.ndarray, beta_act: float = BETA_ACT) -> tuple[np.ndarray, np.ndarray]:
    u_c = np.clip(u, -20.0, 25.0)
    denom = 1.0 + beta_act * u_c
    f = np.exp(u_c / denom)
    df = f / (denom * denom)
    return f, df


def continue_fk_1d(
    n: int = 101, ds: float = 0.05, max_steps: int = 400, u_stop: float = 4.5
) -> tuple[sp.csc_matrix, list[dict], int]:
    L = build_robin_laplacian_1d(n, BIOT)
    u = np.zeros(n)
    lam = 0.0
    t_u = spla.spsolve(L, np.ones(n))
    t_lam = 1.0
    nt = float(np.sqrt(np.dot(t_u, t_u) + 1.0))
    t_u /= nt
    t_lam /= nt

    curve = [{"lam": lam, "peak": float(u[0]), "u": u.copy(), "branch": "low"}]
    max_lam_seen = 0.0

    for step in range(max_steps):
        u_pred = u + ds * t_u
        lam_pred = lam + ds * t_lam
        uc, lc = u_pred.copy(), lam_pred
        for _ in range(20):
            f, df = arrhenius_f_df(uc)
            F = L @ uc - lc * f
            g = float(np.dot(t_u, uc - u_pred) + t_lam * (lc - lam_pred))
            if max(float(np.max(np.abs(F))), abs(g)) < 1e-12:
                break
            J_u = L - sp.diags(lc * df, 0, format="csc")
            w1 = spla.spsolve(J_u, -F)
            w2 = spla.spsolve(J_u, f)
            dlam = (-g - float(np.dot(t_u, w1))) / (t_lam + float(np.dot(t_u, w2)))
            uc += w1 + dlam * w2
            lc += dlam
        if lc < 0.05 and step > 10:
            break
        u, lam = uc, lc
        if lam >= max_lam_seen:
            max_lam_seen = lam
        curve.append({
            "lam": float(lam),
            "peak": float(u[0]),
            "u": u.copy(),
            "branch": "low",
        })
        if u[0] > u_stop:
            break
        f, df = arrhenius_f_df(u)
        J_u = L - sp.diags(lam * df, 0, format="csc")
        v = spla.spsolve(J_u, f)
        nt = float(np.sqrt(np.dot(v, v) + 1.0))
        nu, nl = v / nt, 1.0 / nt
        if float(np.dot(nu, t_u)) + nl * t_lam < 0.0:
            nu, nl = -nu, -nl
        t_u, t_lam = nu, nl

    fold_idx = int(np.argmax([pt["lam"] for pt in curve]))
    for idx, pt in enumerate(curve):
        pt["branch"] = "low" if idx <= fold_idx else "high"
    return L, curve, fold_idx


def solve_fk_1d_exact(
    lam: float, branch: str, n: int, L: sp.csc_matrix, curve: list[dict], fold_idx: int
) -> tuple[np.ndarray, float]:
    sub = curve[: fold_idx + 1] if branch == "low" else curve[fold_idx:]
    lams = np.array([pt["lam"] for pt in sub])
    idx = int(np.argmin(np.abs(lams - lam)))
    u = sub[idx]["u"].copy()
    for _ in range(30):
        f, df = arrhenius_f_df(u)
        F = L @ u - lam * f
        if float(np.max(np.abs(F))) < 1e-12:
            break
        J_u = L - sp.diags(lam * df, 0, format="csc")
        du = spla.spsolve(J_u, -F)
        alpha = 1.0
        norm_F = float(np.linalg.norm(F))
        while alpha > 1e-3:
            u_try = u + alpha * du
            f_try, _ = arrhenius_f_df(u_try)
            F_try = L @ u_try - lam * f_try
            if float(np.linalg.norm(F_try)) < norm_F or alpha < 0.05:
                u = u_try
                break
            alpha *= 0.5
        else:
            u = u + du
    f, _ = arrhenius_f_df(u)
    res = float(np.max(np.abs(L @ u - lam * f)))
    return u, res


def shoot_verify_fk_1d(u0: float, lam: float) -> tuple[float, float, float, float]:
    """Independent IVP shooting check for u(0)=u0, u'(0)=0."""
    sol = solve_ivp(
        lambda _x, y: [y[1], -lam * float(arrhenius_f_df(np.array([y[0]]))[0][0])],
        (0.0, 1.0),
        [u0, 0.0],
        t_eval=[0.0, 0.5, 1.0],
        rtol=1e-11,
        atol=1e-13,
    )
    bc_res = float(sol.y[1, -1] + BIOT * sol.y[0, -1])
    return bc_res, float(sol.y[0, 0]), float(sol.y[0, 1]), float(-sol.y[1, -1])


def observe_fk_primary(u: np.ndarray) -> np.ndarray:
    """[u(0.0), u(0.5), q_wall = Bi * u(1.0)] (core temp, mid temp, surface heat flux)."""
    n = len(u)
    mid = (n - 1) // 2
    return np.array([float(u[0]), float(u[mid]), float(BIOT * u[-1])], dtype=float)


def observe_fk_hidden_core(u: np.ndarray) -> np.ndarray:
    """[u(0.5), u(1.0), q_wall = Bi * u(1.0)] (surface/mid temps + heat flux; core peak unmeasured)."""
    n = len(u)
    mid = (n - 1) // 2
    return np.array([float(u[mid]), float(u[-1]), float(BIOT * u[-1])], dtype=float)


# ---------------------------------------------------------------------------
# Set-Inversion Verifier vs Unconstrained Residual Baselines
# ---------------------------------------------------------------------------

def required_design_from_peak(peak: float, limit: float = PEAK_LIMIT, grid: np.ndarray = DESIGN_GRID) -> float:
    for d in grid:
        if (1.0 - float(d)) * peak <= limit + 1e-12:
            return float(d)
    return float(grid.max())


def evaluate_fk_methods(
    y: np.ndarray,
    catalog_preds: list[dict],
    eta: float,
    truth_peak: float,
    truth_key: tuple[str, str, float] | None,
    low_spline_fn,
    lam_crit: float,
    obs_key: str = "obs",
    buffer_delta_p: float = 0.0,
) -> dict:
    candidates = []
    for item in catalog_preds:
        res = float(np.max(np.abs(item[obs_key] - y)))
        if res <= eta + 1e-12:
            candidates.append((item, res))

    selected_keys = {(it["closure"], it["branch"], round(it["theta"], 10)) for it, _ in candidates}
    covered = int(truth_key in selected_keys) if truth_key is not None else 0
    distinct_closures = len({it["closure"] for it, _ in candidates})
    distinct_branches = len({it["branch"] for it, _ in candidates})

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

    # Baseline 1: Single-closure low-branch point inverse
    low_pt_items = [
        it for it in catalog_preds if it["closure"] == "effective_cond_low" and it["branch"] == "low"
    ]
    best_single = min(low_pt_items, key=lambda it: (float(np.max(np.abs(it[obs_key] - y))), it["theta"]))
    d_single_pt = required_design_from_peak(best_single["peak"])

    # Baseline 2: Unconstrained full-catalog L2 minimum-residual point (ignores set uncertainty)
    best_all = min(catalog_preds, key=lambda it: (float(np.linalg.norm(it[obs_key] - y)), it["peak"]))
    d_all_pt = required_design_from_peak(best_all["peak"])

    # Baseline 3: Continuous unconstrained lower-branch residual minimizer
    opt = minimize_scalar(
        lambda lam: float(np.sum((low_spline_fn(lam)[0] - y) ** 2)),
        bounds=(0.15, lam_crit - 1e-4),
        method="bounded",
    )
    _, peak_cont_low = low_spline_fn(float(opt.x))
    d_cont_low = required_design_from_peak(peak_cont_low)

    d_oracle = required_design_from_peak(truth_peak)

    actions = {
        "proposed_robust": d_robust,
        "proposed_buffered": d_buffered,
        "closure_aware_low": d_low_only,
        "single_closure_point": d_single_pt,
        "unconstrained_allbranch_point": d_all_pt,
        "unconstrained_continuous_low": d_cont_low,
        "oracle": d_oracle,
    }
    outcomes = {}
    for m, d in actions.items():
        ctrl_peak = (1.0 - d) * truth_peak
        outcomes[m] = {
            "design": d,
            "controlled_peak": float(ctrl_peak),
            "violation": int(ctrl_peak > PEAK_LIMIT + 1e-12),
        }

    return {
        "coverage": covered,
        "candidate_count": len(candidates),
        "empty_set": int(len(candidates) == 0),
        "cross_closure_ambig": int(distinct_closures >= 2),
        "cross_branch_ambig": int(distinct_branches >= 2),
        "actions": outcomes,
    }


def main() -> None:
    t0 = time.perf_counter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("[1/4] Solving 1D Frank-Kamenetskii thermal runaway BVP via pseudo-arc-length continuation...")
    n_main = 101
    L101, curve101, fold101 = continue_fk_1d(n=n_main, ds=0.05, max_steps=400, u_stop=4.5)
    L201, curve201, fold201 = continue_fk_1d(n=201, ds=0.07, max_steps=400, u_stop=4.5)
    lam_crit_101 = float(curve101[fold101]["lam"])
    peak_crit_101 = float(curve101[fold101]["peak"])
    lam_crit_201 = float(curve201[fold201]["lam"])
    print(f"  FK fold turning point: lam_crit(n=101)={lam_crit_101:.6f} (u0={peak_crit_101:.4f}), "
          f"lam_crit(n=201)={lam_crit_201:.6f}")

    # Export bifurcation curve CSV
    bif_rows = [
        {"lam": pt["lam"], "peak": pt["peak"], "q_wall": float(BIOT * pt["u"][-1]), "branch": pt["branch"], "grid_n": 101}
        for pt in curve101
    ] + [
        {"lam": pt["lam"], "peak": pt["peak"], "q_wall": float(BIOT * pt["u"][-1]), "branch": pt["branch"], "grid_n": 201}
        for pt in curve201
    ]
    pd.DataFrame(bif_rows).to_csv(RESULTS_DIR / "fk_thermal_bifurcation_curve.csv", index=False)

    # Independent shooting & grid-refinement verification
    refinement_checks = []
    for lam_t in (0.30, 0.40, 0.50):
        for br in ("low", "high"):
            u101, r101 = solve_fk_1d_exact(lam_t, br, 101, L101, curve101, fold101)
            u201, r201 = solve_fk_1d_exact(lam_t, br, 201, L201, curve201, fold201)
            bc_res, s_u0, s_u05, s_q = shoot_verify_fk_1d(float(u101[0]), lam_t)
            obs101 = observe_fk_primary(u101)
            obs201 = observe_fk_primary(u201)
            refinement_checks.append({
                "lambda": lam_t,
                "branch": br,
                "peak_n101": float(u101[0]),
                "peak_n201": float(u201[0]),
                "abs_peak_diff_101_vs_201": float(abs(u101[0] - u201[0])),
                "max_obs_diff_101_vs_201": float(np.max(np.abs(obs101 - obs201))),
                "shoot_bc_residual": abs(bc_res),
                "shoot_max_obs_diff": float(np.max(np.abs(obs101 - np.array([s_u0, s_u05, s_q])))),
                "newton_res_n101": r101,
            })

    # Precompute continuous lower-branch interpolator for unconstrained_continuous_low baseline
    low_pts = curve101[: fold101 + 1]
    low_lams = np.array([pt["lam"] for pt in low_pts])
    low_obs = np.array([observe_fk_primary(pt["u"]) for pt in low_pts])
    low_obs_surf = np.array([observe_fk_hidden_core(pt["u"]) for pt in low_pts])
    low_peaks = np.array([pt["peak"] for pt in low_pts])

    def low_interp_primary(lam_val: float) -> tuple[np.ndarray, float]:
        idx = np.argsort(low_lams)
        ll = low_lams[idx]
        o = np.array([np.interp(lam_val, ll, low_obs[idx, k]) for k in range(3)])
        p = float(np.interp(lam_val, ll, low_peaks[idx]))
        return o, p

    def low_interp_surf(lam_val: float) -> tuple[np.ndarray, float]:
        idx = np.argsort(low_lams)
        ll = low_lams[idx]
        o = np.array([np.interp(lam_val, ll, low_obs_surf[idx, k]) for k in range(3)])
        p = float(np.interp(lam_val, ll, low_peaks[idx]))
        return o, p

    print("[2/4] Building 44-tuple catalog and running 120 balanced thermal runaway cases...")
    theta_grid = np.round(np.linspace(0.28, 0.48, 11), 10)
    theta_test = [0.28, 0.32, 0.36, 0.40, 0.44, 0.48]
    catalog = []
    for cl in CATALOG_CLOSURES:
        for br in ("low", "high"):
            for th in theta_grid:
                lam = cl.scale * float(th)
                u, res = solve_fk_1d_exact(lam, br, n_main, L101, curve101, fold101)
                assert res < 1e-10
                catalog.append({
                    "closure": cl.name,
                    "branch": br,
                    "theta": float(th),
                    "lam": lam,
                    "obs": observe_fk_primary(u),
                    "obs_surf": observe_fk_hidden_core(u),
                    "peak": float(u[0]),
                })

    low_cat = [it for it in catalog if it["branch"] == "low"]
    high_cat = [it for it in catalog if it["branch"] == "high"]
    min_gap_primary = min(float(np.max(np.abs(a["obs"] - b["obs"]))) for a in low_cat for b in high_cat)
    min_gap_surf = min(float(np.max(np.abs(a["obs_surf"] - b["obs_surf"]))) for a in low_cat for b in high_cat)

    rng_master = np.random.default_rng(20261210)
    item_lookup = {(it["closure"], it["branch"], round(it["theta"], 10)): it for it in catalog}
    sigma_eps = 0.004
    eta_obs = 0.012

    case_rows, method_rows, surf_method_rows = [], [], []
    case_idx = 0
    methods_report = (
        "proposed_robust",
        "closure_aware_low",
        "single_closure_point",
        "unconstrained_allbranch_point",
        "unconstrained_continuous_low",
        "oracle",
    )

    for cl in CATALOG_CLOSURES:
        for br in ("low", "high"):
            for th in theta_test:
                for _rep in range(5):
                    seed = int(rng_master.integers(1, 2_000_000_000))
                    rng = np.random.default_rng(seed)
                    t_item = item_lookup[(cl.name, br, round(float(th), 10))]
                    eps = rng.normal(0.0, sigma_eps, size=3)
                    y_prim = t_item["obs"] + eps
                    y_surf = t_item["obs_surf"] + eps

                    ev = evaluate_fk_methods(
                        y=y_prim,
                        catalog_preds=catalog,
                        eta=eta_obs,
                        truth_peak=t_item["peak"],
                        truth_key=(cl.name, br, round(float(th), 10)),
                        low_spline_fn=low_interp_primary,
                        lam_crit=lam_crit_101,
                        obs_key="obs",
                    )
                    ev_surf = evaluate_fk_methods(
                        y=y_surf,
                        catalog_preds=catalog,
                        eta=eta_obs,
                        truth_peak=t_item["peak"],
                        truth_key=(cl.name, br, round(float(th), 10)),
                        low_spline_fn=low_interp_surf,
                        lam_crit=lam_crit_101,
                        obs_key="obs_surf",
                    )

                    case_rows.append({
                        "case_index": case_idx,
                        "seed": seed,
                        "closure": cl.name,
                        "branch": br,
                        "theta": float(th),
                        "lam": t_item["lam"],
                        "truth_peak": t_item["peak"],
                        "q_wall": float(t_item["obs"][2]),
                        "coverage": ev["coverage"],
                        "candidate_count": ev["candidate_count"],
                        "empty_set": ev["empty_set"],
                        "cross_closure_ambig": ev["cross_closure_ambig"],
                        "cross_branch_ambig": ev["cross_branch_ambig"],
                        "surf_coverage": ev_surf["coverage"],
                        "surf_candidate_count": ev_surf["candidate_count"],
                    })
                    for m in methods_report:
                        act = ev["actions"][m]
                        method_rows.append({
                            "case_index": case_idx,
                            "method": m,
                            "closure": cl.name,
                            "branch": br,
                            "theta": float(th),
                            "design": act["design"],
                            "peak_temperature": act["controlled_peak"],
                            "violation": act["violation"],
                        })
                        acts = ev_surf["actions"][m]
                        surf_method_rows.append({
                            "case_index": case_idx,
                            "method": m,
                            "closure": cl.name,
                            "branch": br,
                            "theta": float(th),
                            "design": acts["design"],
                            "peak_temperature": acts["controlled_peak"],
                            "violation": acts["violation"],
                        })
                    case_idx += 1

    c_df = pd.DataFrame(case_rows)
    m_df = pd.DataFrame(method_rows)
    sm_df = pd.DataFrame(surf_method_rows)
    c_df.to_csv(RESULTS_DIR / "fk_thermal_case_rows.csv", index=False)
    m_df.to_csv(RESULTS_DIR / "fk_thermal_method_rows.csv", index=False)

    def summarize_methods(df: pd.DataFrame) -> list[dict]:
        out = []
        for m in methods_report:
            part = df[df["method"] == m]
            k_v = int(part["violation"].sum())
            n_v = int(len(part))
            lo, hi = wilson_ci(k_v, n_v)
            p_low = part[part["branch"] == "low"]
            p_high = part[part["branch"] == "high"]
            out.append({
                "method": m,
                "n": n_v,
                "violations_total": k_v,
                "violation_rate": float(part["violation"].mean()),
                "violation_wilson95_low": lo,
                "violation_wilson95_high": hi,
                "violations_low": int(p_low["violation"].sum()),
                "violations_high": int(p_high["violation"].sum()),
                "mean_design": float(part["design"].mean()),
                "mean_peak": float(part["peak_temperature"].mean()),
            })
        return out

    summ_prim = summarize_methods(m_df)
    summ_surf = summarize_methods(sm_df)
    pd.DataFrame(summ_prim).to_csv(RESULTS_DIR / "fk_thermal_summary_by_method.csv", index=False)
    pd.DataFrame(summ_surf).to_csv(RESULTS_DIR / "fk_thermal_hidden_core_summary.csv", index=False)

    for row in summ_prim:
        print(f"  [Primary] {row['method']:30s}: viol={row['violations_total']}/{row['n']} "
              f"(low={row['violations_low']}, high={row['violations_high']}), mean_d={row['mean_design']:.5f}")

    print("[3/4] Running noise/eta & out-of-catalog closure stress tests on FK thermal system...")
    rng_stress = np.random.default_rng(20261211)
    truths_fk = []
    for cl in CATALOG_CLOSURES:
        for br in ("low", "high"):
            for th in theta_test:
                it = item_lookup[(cl.name, br, round(float(th), 10))]
                for _ in range(5):
                    truths_fk.append({
                        "obs": it["obs"],
                        "peak": it["peak"],
                        "key": (cl.name, br, round(float(th), 10)),
                    })

    noise_rows = []
    for mode, pairs in [
        ("fixed_eta", [(sig, 0.012) for sig in (0.002, 0.004, 0.008, 0.016, 0.025, 0.035)]),
        ("matched_3sigma", [(sig, 3.0 * sig) for sig in (0.002, 0.004, 0.008, 0.016, 0.032, 0.050)]),
    ]:
        for sig, eta in pairs:
            covs, vp, v_all, v_cont, emp, gaps = [], [], [], [], [], []
            for tr in truths_fk:
                y = tr["obs"] + rng_stress.normal(0.0, sig, size=3)
                ev = evaluate_fk_methods(y, catalog, eta, tr["peak"], tr["key"], low_interp_primary, lam_crit_101)
                covs.append(ev["coverage"])
                vp.append(ev["actions"]["proposed_robust"]["violation"])
                v_all.append(ev["actions"]["unconstrained_allbranch_point"]["violation"])
                v_cont.append(ev["actions"]["unconstrained_continuous_low"]["violation"])
                emp.append(ev["empty_set"])
                gaps.append(ev["actions"]["proposed_robust"]["design"] - ev["actions"]["oracle"]["design"])
            noise_rows.append({
                "sweep_mode": mode,
                "sigma_eps": sig,
                "eta_obs": eta,
                "theoretical_gaussian_inclusion": float((2.0 * norm.cdf(eta / sig) - 1.0) ** 3),
                "empirical_coverage": float(np.mean(covs)),
                "empty_fallback_rate": float(np.mean(emp)),
                "proposed_violation_rate": float(np.mean(vp)),
                "unconstrained_allbranch_violation_rate": float(np.mean(v_all)),
                "unconstrained_continuous_low_violation_rate": float(np.mean(v_cont)),
                "mean_oracle_gap": float(np.mean(gaps)),
                "max_oracle_gap": float(np.max(gaps)),
                "thm5_upper_bound": float(2.0 * eta / PEAK_LIMIT + 0.05),
                "n_cases": len(truths_fk),
            })
    pd.DataFrame(noise_rows).to_csv(RESULTS_DIR / "fk_thermal_stress_noise.csv", index=False)

    misspec_rows = []
    for eta in (0.012, 0.050):
        buf = 2.0 * eta
        for ks in (0.82, 0.86, 0.90, 0.95, 1.00, 1.05, 1.10, 1.14, 1.18):
            in_cat = any(abs(ks - c.scale) < 1e-12 for c in CATALOG_CLOSURES)
            emp, vp, vb, v_all, v_cont, dp, db, do = [], [], [], [], [], [], [], []
            for br in ("low", "high"):
                for th in theta_test:
                    lam_true = ks * float(th)
                    u_true, res = solve_fk_1d_exact(lam_true, br, n_main, L101, curve101, fold101)
                    assert res < 1e-10
                    obs_true = observe_fk_primary(u_true)
                    pk_true = float(u_true[0])
                    for _ in range(10):
                        y = obs_true + rng_stress.normal(0.0, 0.004, size=3)
                        ev = evaluate_fk_methods(
                            y, catalog, eta, pk_true, None, low_interp_primary, lam_crit_101, buffer_delta_p=buf
                        )
                        emp.append(ev["empty_set"])
                        vp.append(ev["actions"]["proposed_robust"]["violation"])
                        vb.append(ev["actions"]["proposed_buffered"]["violation"])
                        v_all.append(ev["actions"]["unconstrained_allbranch_point"]["violation"])
                        v_cont.append(ev["actions"]["unconstrained_continuous_low"]["violation"])
                        dp.append(ev["actions"]["proposed_robust"]["design"])
                        db.append(ev["actions"]["proposed_buffered"]["design"])
                        do.append(ev["actions"]["oracle"]["design"])
            misspec_rows.append({
                "eta_obs": eta,
                "kappa_star": ks,
                "in_catalog": int(in_cat),
                "n_cases": 120,
                "empty_fallback_rate": float(np.mean(emp)),
                "proposed_violation_rate": float(np.mean(vp)),
                "buffered_violation_rate": float(np.mean(vb)),
                "unconstrained_allbranch_violation_rate": float(np.mean(v_all)),
                "unconstrained_continuous_low_violation_rate": float(np.mean(v_cont)),
                "mean_design_proposed": float(np.mean(dp)),
                "mean_design_buffered": float(np.mean(db)),
                "mean_design_oracle": float(np.mean(do)),
            })
    pd.DataFrame(misspec_rows).to_csv(RESULTS_DIR / "fk_thermal_stress_misspec.csv", index=False)

    print("[4/4] Writing fk_thermal_summary.json and manifest_sha256.json...")
    piv = m_df.pivot(index="case_index", columns="method", values="design")
    gap_oracle = piv["proposed_robust"] - piv["oracle"]
    summary = {
        "status": "EXECUTED_LOCALLY_VERIFIED",
        "system": "1D_Frank_Kamenetskii_Arrhenius_Thermal_Runaway_Robin_BVP",
        "parameters": {"Biot": BIOT, "beta_act": BETA_ACT, "peak_limit": PEAK_LIMIT},
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
        },
        "runtime_seconds": float(time.perf_counter() - t0),
        "lambda_crit_n101": lam_crit_101,
        "peak_crit_n101": peak_crit_101,
        "lambda_crit_n201": lam_crit_201,
        "min_cross_branch_linf_gap_primary": min_gap_primary,
        "min_cross_branch_linf_gap_hidden_core": min_gap_surf,
        "refinement_and_shooting_checks": refinement_checks,
        "n_cases": int(len(c_df)),
        "primary_coverage": float(c_df["coverage"].mean()),
        "primary_coverage_wilson95": list(wilson_ci(int(c_df["coverage"].sum()), len(c_df))),
        "hidden_core_coverage": float(c_df["surf_coverage"].mean()),
        "singleton_count": int((c_df["candidate_count"] == 1).sum()),
        "doubleton_count": int((c_df["candidate_count"] == 2).sum()),
        "cross_branch_ambig_count": int(c_df["cross_branch_ambig"].sum()),
        "paired_mean_gap_vs_oracle": float(gap_oracle.mean()),
        "paired_max_gap_vs_oracle": float(gap_oracle.max()),
        "method_summaries_primary": summ_prim,
        "method_summaries_hidden_core": summ_surf,
        "stress_noise_summary": noise_rows,
        "stress_misspec_summary": misspec_rows,
    }
    (RESULTS_DIR / "fk_thermal_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Write manifest_sha256.json across ALL files in results/ (preserving existing Bratu files)
    manifest_rows = []
    for p in sorted(RESULTS_DIR.glob("*")):
        if p.is_file() and p.name != "manifest_sha256.json":
            manifest_rows.append({"file": p.name, "bytes": p.stat().st_size, "sha256": sha256(p)})
    (RESULTS_DIR / "manifest_sha256.json").write_text(json.dumps(manifest_rows, indent=2), encoding="utf-8")
    print(f"Done in {time.perf_counter() - t0:.2f}s! Wrote manifest_sha256.json ({len(manifest_rows)} files).")


if __name__ == "__main__":
    main()
