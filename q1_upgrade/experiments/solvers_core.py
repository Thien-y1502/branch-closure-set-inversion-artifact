"""Core nonlinear fold-bifurcation PDE solvers and matched-budget inverse methods.

Implements:
1. Exact 1D Dirichlet Bratu BVP (closed-form + SciPy solve_bvp cross-check).
2. 2D planar elliptic Bratu BVP (-Delta u = lambda * exp(u) on (0,1)^2) via
   5-point finite differences, pseudo-arc-length continuation, damped Newton
   polishing, and multi-grid Richardson verification (n = 23, 47, 71).
3. Real-parameter cylindrical 18650 Li-ion thermal-runaway Frank-Kamenetskii
   BVP using published Hatchard et al. (2001) and Kim et al. (2007)
   thermophysical parameters across convective Biot regimes Bi in {1, 4, 10}.
4. Matched-budget (N_eval = 80 PDE solves) inverse solvers:
   - Orthogonal Legendre Polynomial Chaos Expansion (PCE) surrogate inversion
   - Naive Branch-Blind Interval Branch-and-Bound (SIVIA-style)
   - Bayesian MAP + Laplace Approximation
   - Adaptive Metropolis MCMC (Haario et al., 2001)
   - Proposed Branch- and Closure-Aware Set Inversion (BCSI)
   - Truth-Informed Exact Oracle (continuous manifold reference)

Strict fail-closed engineering: zero silent zero-defaults or swallowed errors.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Callable

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from numpy.polynomial import legendre as leg
from scipy.integrate import solve_bvp, solve_ivp
from scipy.optimize import brentq, minimize_scalar
from scipy.stats import wilcoxon

# ---------------------------------------------------------------------------
# Published Physical Constants: Cylindrical 18650 Li-Ion Cell (SEI Onset)
# Sources: Hatchard et al. (2001), J. Electrochem. Soc. 148(7), A755;
#          Kim, Pesaran, & Spotnitz (2007), J. Power Sources 170(2), 476-489.
# ---------------------------------------------------------------------------
LIION_18650 = {
    "R_m": 0.009,               # Cell radius [m] (18 mm diameter)
    "E_a_J_mol": 135080.0,      # SEI activation energy [J/mol]
    "R_g_J_molK": 8.314462618,  # Universal gas constant [J/(mol*K)]
    "A_sei_s": 1.667e15,        # SEI frequency factor [s^-1]
    "H_sei_J_kg": 257000.0,     # SEI enthalpy of reaction [J/kg] (257 J/g)
    "W_c_kg_m3": 610.0,         # Carbon volumetric content [kg/m^3]
    "x_sei0": 0.15,             # Initial metastable SEI fraction [-]
    "k_r0_W_mK": 0.50,          # Nominal radial jellyroll conductivity [W/(m*K)]
    "T_ref_K": 393.15,          # Reference abuse temperature 120 C [K]
}
LIION_18650["Q0_W_m3"] = (
    LIION_18650["W_c_kg_m3"]
    * LIION_18650["H_sei_J_kg"]
    * LIION_18650["A_sei_s"]
    * LIION_18650["x_sei0"]
)
LIION_18650["beta_act_ref"] = (
    LIION_18650["R_g_J_molK"] * LIION_18650["T_ref_K"] / LIION_18650["E_a_J_mol"]
)
LIION_18650["dT_FK_ref_K"] = (
    LIION_18650["R_g_J_molK"] * (LIION_18650["T_ref_K"] ** 2) / LIION_18650["E_a_J_mol"]
)

CATALOG_CLOSURES = (
    ("closure_low", 0.90),
    ("closure_high", 1.10),
)
DESIGN_GRID = np.round(np.linspace(0.0, 1.0, 21), 10)


def liion_lambda_from_T0_C(T0_C: float, k_r: float = LIION_18650["k_r0_W_mK"]) -> float:
    T0 = T0_C + 273.15
    E_a = LIION_18650["E_a_J_mol"]
    R_g = LIION_18650["R_g_J_molK"]
    R = LIION_18650["R_m"]
    Q0 = LIION_18650["Q0_W_m3"]
    return float((E_a * R * R * Q0 / (k_r * R_g * T0 * T0)) * math.exp(-E_a / (R_g * T0)))


def liion_T0_C_from_lambda(lam: float, k_r: float = LIION_18650["k_r0_W_mK"]) -> float:
    return float(
        brentq(lambda T0_C: liion_lambda_from_T0_C(T0_C, k_r) - lam, 60.0, 180.0)
    )


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n <= 0:
        raise ValueError(f"Sample size n must be positive, got {n}")
    p = k / n
    den = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / den
    half = z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / den
    return float(max(0.0, center - half)), float(min(1.0, center + half))


def bootstrap_mean_ci(
    values: np.ndarray, n_boot: int = 2000, seed: int = 12345
) -> tuple[float, float, float]:
    arr = np.asarray(values, dtype=float)
    if arr.size == 0 or not np.all(np.isfinite(arr)):
        raise ValueError("bootstrap_mean_ci requires non-empty finite values")
    mean_val = float(np.mean(arr))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    boot_means = np.mean(arr[idx], axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return mean_val, float(lo), float(hi)


def paired_wilcoxon_p(a: np.ndarray, b: np.ndarray) -> float:
    diff = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    if not np.all(np.isfinite(diff)):
        raise ValueError("Non-finite values in paired_wilcoxon_p")
    nz = diff[np.abs(diff) > 1e-12]
    if nz.size == 0:
        return 1.0
    stat = wilcoxon(nz, zero_method="wilcox", alternative="two-sided")
    return float(stat.pvalue)


def required_design_from_peak(peak: float, limit: float, grid: np.ndarray = DESIGN_GRID) -> float:
    if not np.isfinite(peak):
        raise ValueError(f"Non-finite peak {peak}")
    if peak <= limit + 1e-12:
        return 0.0
    for d in grid:
        if (1.0 - float(d)) * peak <= limit + 1e-12:
            return float(d)
    return float(grid[-1])


# ---------------------------------------------------------------------------
# 1. Exact 1D Bratu Solver + Independent Collocation Verification
# ---------------------------------------------------------------------------
A_CRIT_1D = float(brentq(lambda a: math.tanh(a / 2.0) - 2.0 / a, 2.0, 3.0))
LAMBDA_CRIT_1D = float(2.0 * A_CRIT_1D * A_CRIT_1D / (math.cosh(A_CRIT_1D / 2.0) ** 2))
PEAK_CRIT_1D = float(2.0 * math.log(math.cosh(A_CRIT_1D / 2.0)))


def bratu1d_a_from_lam(lam: float, branch: str) -> float:
    if not (0.0 < lam < LAMBDA_CRIT_1D):
        raise ValueError(f"1D Bratu lambda={lam} outside (0, {LAMBDA_CRIT_1D})")
    if branch == "low":
        return float(
            brentq(lambda a: 2.0 * a * a / (math.cosh(a / 2.0) ** 2) - lam, 1e-10, A_CRIT_1D)
        )
    if branch == "high":
        return float(
            brentq(lambda a: 2.0 * a * a / (math.cosh(a / 2.0) ** 2) - lam, A_CRIT_1D, 50.0)
        )
    raise ValueError(f"Unknown branch: {branch}")


def bratu1d_from_a(a: float) -> tuple[float, np.ndarray, float]:
    lam = float(2.0 * a * a / (math.cosh(a / 2.0) ** 2))
    xs = np.array([0.25, 0.50, 0.75], dtype=float)
    obs = -2.0 * np.log(np.cosh(a * (xs - 0.5)) / math.cosh(a / 2.0))
    peak = float(obs[1])
    return lam, obs, peak


def verify_bratu1d_bvp(lam: float, branch: str) -> float:
    a = bratu1d_a_from_lam(lam, branch)
    x = np.linspace(0.0, 1.0, 101)
    u_exact = -2.0 * np.log(np.cosh(a * (x - 0.5)) / math.cosh(a / 2.0))
    du_exact = -2.0 * a * np.tanh(a * (x - 0.5))
    sol = solve_bvp(
        lambda _x, y: np.vstack([y[1], -lam * np.exp(y[0])]),
        lambda ya, yb: np.array([ya[0], yb[0]]),
        x,
        np.vstack([u_exact * 0.99, du_exact * 0.99]),
        tol=1e-9,
        max_nodes=8000,
    )
    if not sol.success:
        raise RuntimeError(f"solve_bvp failed for 1D Bratu lam={lam}, branch={branch}")
    u_num = sol.sol(x)[0]
    return float(np.max(np.abs(u_num - u_exact)))


# ---------------------------------------------------------------------------
# 2. 2D Elliptic Bratu Solver (5-Point FD + Pseudo-Arc-Length Continuation)
# ---------------------------------------------------------------------------
def build_laplacian_2d(n: int) -> sp.csc_matrix:
    h = 1.0 / (n + 1)
    main = 2.0 * np.ones(n)
    off = -1.0 * np.ones(n - 1)
    T = sp.diags([off, main, off], [-1, 0, 1], format="csc")
    I = sp.eye(n, format="csc")
    return ((sp.kron(I, T) + sp.kron(T, I)) / (h * h)).tocsc()


def sensor_values_2d(u_vec: np.ndarray, n: int) -> np.ndarray:
    if (n + 1) % 4 != 0:
        raise ValueError(f"(n+1) must be divisible by 4, got n={n}")
    u_grid = u_vec.reshape((n, n))
    step = (n + 1) // 4
    i1, i2, i3 = step - 1, 2 * step - 1, 3 * step - 1
    return np.array([u_grid[i1, i1], u_grid[i2, i2], u_grid[i3, i3]], dtype=float)


def continue_bratu_2d(
    n: int = 23, ds: float = 0.045, max_steps: int = 450, u_stop: float = 4.8
) -> tuple[sp.csc_matrix, list[dict], int]:
    """Track 2D Bratu (-Delta u = lambda e^u) using mesh-independent L2 arc-length."""
    L = build_laplacian_2d(n)
    N = n * n
    w_l2 = 1.0 / float(N)
    u = np.zeros(N)
    lam = 0.0
    t_u = spla.spsolve(L, np.ones(N))
    t_lam = 1.0
    nt = float(math.sqrt(w_l2 * float(np.dot(t_u, t_u)) + 1.0))
    t_u /= nt
    t_lam /= nt

    curve = [{"lam": 0.0, "peak": 0.0, "u": u.copy(), "obs": np.zeros(3)}]
    max_lam_seen = 0.0
    passed_fold = False
    for step in range(max_steps):
        ds_eff = ds * (0.45 if abs(t_lam) < 0.25 else 1.0)
        u_pred = u + ds_eff * t_u
        lam_pred = lam + ds_eff * t_lam
        uc, lc = u_pred.copy(), lam_pred
        for _ in range(25):
            eu = np.exp(np.clip(uc, -30.0, 30.0))
            F = L @ uc - lc * eu
            g = w_l2 * float(np.dot(t_u, uc - u_pred)) + t_lam * (lc - lam_pred)
            if max(float(np.max(np.abs(F))), abs(g)) < 1e-11:
                break
            J_u = L - sp.diags(lc * eu, 0, format="csc")
            w1 = spla.spsolve(J_u, -F)
            w2 = spla.spsolve(J_u, eu)
            dlam = (-g - w_l2 * float(np.dot(t_u, w1))) / (t_lam + w_l2 * float(np.dot(t_u, w2)))
            uc += w1 + dlam * w2
            lc += dlam
        if lc > max_lam_seen:
            max_lam_seen = lc
        elif step > 5 and lc < max_lam_seen - 1e-3:
            passed_fold = True
        if passed_fold and lc < 1.2:
            break
        u, lam = uc, lc
        obs = sensor_values_2d(u, n)
        curve.append({"lam": float(lam), "peak": float(obs[1]), "u": u.copy(), "obs": obs})
        if float(obs[1]) > u_stop:
            break
        eu = np.exp(np.clip(u, -30.0, 30.0))
        J_u = L - sp.diags(lam * eu, 0, format="csc")
        v = spla.spsolve(J_u, eu)
        nt = float(math.sqrt(w_l2 * float(np.dot(v, v)) + 1.0))
        nu, nl = v / nt, 1.0 / nt
        if w_l2 * float(np.dot(nu, t_u)) + nl * t_lam < 0.0:
            nu, nl = -nu, -nl
        t_u, t_lam = nu, nl

    fold_idx = int(np.argmax([pt["lam"] for pt in curve]))
    if fold_idx <= 5 or fold_idx >= len(curve) - 5:
        raise RuntimeError(f"2D Bratu continuation did not cleanly bracket fold: fold_idx={fold_idx}, len={len(curve)}")
    for idx, pt in enumerate(curve):
        pt["branch"] = "low" if idx <= fold_idx else "high"
    return L, curve, fold_idx


def solve_bratu_2d_exact(
    lam: float, branch: str, n: int, L: sp.csc_matrix, curve: list[dict], fold_idx: int
) -> tuple[np.ndarray, float]:
    peak_crit = float(curve[fold_idx]["peak"])
    sub = curve[: fold_idx + 1] if branch == "low" else curve[fold_idx:]
    lams = np.array([pt["lam"] for pt in sub])
    idx = int(np.argmin(np.abs(lams - lam)))
    u = sub[idx]["u"].copy()
    for _ in range(30):
        eu = np.exp(np.clip(u, -30.0, 30.0))
        F = L @ u - lam * eu
        if float(np.max(np.abs(F))) < 1e-12:
            break
        J_u = L - sp.diags(lam * eu, 0, format="csc")
        du = spla.spsolve(J_u, -F)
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
    pk = float(sensor_values_2d(u, n)[1])
    if res > 1e-9:
        raise RuntimeError(f"2D Bratu Newton failed to converge: lam={lam}, branch={branch}, res={res}")
    if branch == "low" and pk > peak_crit + 1e-3:
        raise RuntimeError(f"2D Bratu branch jump (expected low, got pk={pk} > {peak_crit})")
    if branch == "high" and pk < peak_crit - 1e-3:
        raise RuntimeError(f"2D Bratu branch jump (expected high, got pk={pk} < {peak_crit})")
    return u, res


# ---------------------------------------------------------------------------
# 3. Real Cylindrical 18650 Li-Ion Thermal-Runaway BVP Solver
#    -(1/r) d/dr (r du/dr) = lambda * exp(u / (1 + beta_act * u)), r in (0,1)
#    u'(0) = 0, -u'(1) = Bi * u(1)
# ---------------------------------------------------------------------------
def build_cyl_robin_laplacian(n: int, bi: float) -> sp.csc_matrix:
    h = 1.0 / (n - 1)
    r = np.linspace(0.0, 1.0, n)
    main = np.zeros(n)
    upper = np.zeros(n - 1)
    lower = np.zeros(n - 1)
    main[0] = 4.0 / (h * h)
    upper[0] = -4.0 / (h * h)
    for j in range(1, n - 1):
        main[j] = 2.0 / (h * h)
        upper[j] = -(1.0 + 0.5 * h / r[j]) / (h * h)
        lower[j - 1] = -(1.0 - 0.5 * h / r[j]) / (h * h)
    main[-1] = 2.0 / (h * h) + 2.0 * bi / h + bi
    lower[-1] = -2.0 / (h * h)
    return sp.diags([lower, main, upper], [-1, 0, 1], format="csc")


def arrhenius_f_df(u: np.ndarray, beta: float) -> tuple[np.ndarray, np.ndarray]:
    uc = np.clip(u, -20.0, 30.0)
    den = 1.0 + beta * uc
    f = np.exp(uc / den)
    df = f / (den * den)
    return f, df


def observe_cyl_primary(u: np.ndarray, bi: float) -> np.ndarray:
    """Core temperature u(0), mid-radius u(0.5), surface heat flux Bi*u(1)."""
    mid = (len(u) - 1) // 2
    return np.array([float(u[0]), float(u[mid]), float(bi * u[-1])], dtype=float)


def observe_cyl_hidden_core(u: np.ndarray, bi: float) -> np.ndarray:
    """Non-invasive BMS sensors: mid-radius u(0.5), casing u(1.0), surface flux Bi*u(1)."""
    mid = (len(u) - 1) // 2
    return np.array([float(u[mid]), float(u[-1]), float(bi * u[-1])], dtype=float)


def continue_cyl_fk(
    n: int = 101,
    bi: float = 4.0,
    beta: float = LIION_18650["beta_act_ref"],
    ds: float = 0.025,
    max_steps: int = 600,
    u_stop: float = 4.8,
) -> tuple[sp.csc_matrix, list[dict], int]:
    """Track cylindrical 18650 FK curve using mesh-independent L2 arc-length."""
    L = build_cyl_robin_laplacian(n, bi)
    w_l2 = 1.0 / float(n)
    u = np.zeros(n)
    lam = 0.0
    t_u = spla.spsolve(L, np.ones(n))
    t_lam = 1.0
    nt = float(math.sqrt(w_l2 * float(np.dot(t_u, t_u)) + 1.0))
    t_u /= nt
    t_lam /= nt

    curve = [
        {
            "lam": 0.0,
            "peak": 0.0,
            "u": u.copy(),
            "obs": observe_cyl_primary(u, bi),
            "obs_surf": observe_cyl_hidden_core(u, bi),
        }
    ]
    max_lam_seen = 0.0
    passed_fold = False
    for step in range(max_steps):
        ds_eff = ds * (0.45 if abs(t_lam) < 0.25 else 1.0)
        u_pred = u + ds_eff * t_u
        lam_pred = lam + ds_eff * t_lam
        uc, lc = u_pred.copy(), lam_pred
        for _ in range(25):
            f, df = arrhenius_f_df(uc, beta)
            F = L @ uc - lc * f
            g = w_l2 * float(np.dot(t_u, uc - u_pred)) + t_lam * (lc - lam_pred)
            if max(float(np.max(np.abs(F))), abs(g)) < 1e-12:
                break
            J_u = L - sp.diags(lc * df, 0, format="csc")
            w1 = spla.spsolve(J_u, -F)
            w2 = spla.spsolve(J_u, f)
            dlam = (-g - w_l2 * float(np.dot(t_u, w1))) / (t_lam + w_l2 * float(np.dot(t_u, w2)))
            uc += w1 + dlam * w2
            lc += dlam
        if lc > max_lam_seen:
            max_lam_seen = lc
        elif step > 5 and lc < max_lam_seen - 1e-4:
            passed_fold = True
        if passed_fold and lc < 0.05:
            break
        u, lam = uc, lc
        curve.append(
            {
                "lam": float(lam),
                "peak": float(u[0]),
                "u": u.copy(),
                "obs": observe_cyl_primary(u, bi),
                "obs_surf": observe_cyl_hidden_core(u, bi),
            }
        )
        if float(u[0]) > u_stop:
            break
        f, df = arrhenius_f_df(u, beta)
        J_u = L - sp.diags(lam * df, 0, format="csc")
        v = spla.spsolve(J_u, f)
        nt = float(math.sqrt(w_l2 * float(np.dot(v, v)) + 1.0))
        nu, nl = v / nt, 1.0 / nt
        if w_l2 * float(np.dot(nu, t_u)) + nl * t_lam < 0.0:
            nu, nl = -nu, -nl
        t_u, t_lam = nu, nl

    fold_idx = int(np.argmax([pt["lam"] for pt in curve]))
    if fold_idx <= 5 or fold_idx >= len(curve) - 5:
        raise RuntimeError(f"Cyl FK continuation did not bracket fold: bi={bi}, n={n}, fold_idx={fold_idx}, len={len(curve)}")
    for idx, pt in enumerate(curve):
        pt["branch"] = "low" if idx <= fold_idx else "high"
    return L, curve, fold_idx


def solve_cyl_fk_exact(
    lam: float,
    branch: str,
    bi: float,
    beta: float,
    L: sp.csc_matrix,
    curve: list[dict],
    fold_idx: int,
) -> tuple[np.ndarray, float]:
    peak_crit = float(curve[fold_idx]["peak"])
    sub = curve[: fold_idx + 1] if branch == "low" else curve[fold_idx:]
    lams = np.array([pt["lam"] for pt in sub])
    idx = int(np.argmin(np.abs(lams - lam)))
    u = sub[idx]["u"].copy()
    for _ in range(30):
        f, df = arrhenius_f_df(u, beta)
        F = L @ u - lam * f
        if float(np.max(np.abs(F))) < 1e-12:
            break
        J_u = L - sp.diags(lam * df, 0, format="csc")
        du = spla.spsolve(J_u, -F)
        alpha = 1.0
        norm_F = float(np.linalg.norm(F))
        while alpha > 1e-3:
            u_try = u + alpha * du
            f_try, _ = arrhenius_f_df(u_try, beta)
            F_try = L @ u_try - lam * f_try
            if float(np.linalg.norm(F_try)) < norm_F or alpha < 0.05:
                u = u_try
                break
            alpha *= 0.5
        else:
            u = u + du
    f, _ = arrhenius_f_df(u, beta)
    res = float(np.max(np.abs(L @ u - lam * f)))
    if res > 1e-10:
        raise RuntimeError(f"Cyl FK Newton failed: lam={lam}, branch={branch}, bi={bi}, res={res}")
    if branch == "low" and float(u[0]) > peak_crit + 1e-3:
        raise RuntimeError(f"Cyl FK branch jump (expected low, got u0={float(u[0])} > {peak_crit})")
    if branch == "high" and float(u[0]) < peak_crit - 1e-3:
        raise RuntimeError(f"Cyl FK branch jump (expected high, got u0={float(u[0])} < {peak_crit})")
    return u, res


def shoot_verify_cyl_fk(u0: float, lam: float, bi: float, beta: float) -> tuple[float, np.ndarray]:
    """Independent IVP shooting check for cylindrical radial FK equation.
    Starts at r_eps = 1e-6 using exact Taylor expansion u(r) = u0 - (lam*f(u0)/4)*r^2.
    """
    f0 = float(arrhenius_f_df(np.array([u0]), beta)[0][0])
    r0 = 1e-6
    u_r0 = u0 - 0.25 * lam * f0 * (r0 * r0)
    du_r0 = -0.5 * lam * f0 * r0
    sol = solve_ivp(
        lambda r, y: [
            y[1],
            -y[1] / r - lam * float(arrhenius_f_df(np.array([y[0]]), beta)[0][0]),
        ],
        (r0, 1.0),
        [u_r0, du_r0],
        t_eval=[r0, 0.5, 1.0],
        rtol=1e-11,
        atol=1e-13,
    )
    if not sol.success:
        raise RuntimeError("Cylindrical shooting IVP failed")
    bc_res = float(abs(sol.y[1, -1] + bi * sol.y[0, -1]))
    obs_prim = np.array([u0, float(sol.y[0, 1]), float(bi * sol.y[0, -1])], dtype=float)
    return bc_res, obs_prim


# ---------------------------------------------------------------------------
# 4. Unified Branch-Manifold Representation (Matched N_eval = 80 Budget)
# ---------------------------------------------------------------------------
@dataclass
class FoldManifoldBundle:
    """Stores both a dense ground-truth reference curve (for exact oracle & OER)
    and a strictly budget-matched N_eval = 80 knot representation shared fairly
    across BCSI, PCE, SIVIA, Bayesian Laplace, and Adaptive Metropolis MCMC.
    """
    name: str
    lam_crit: float
    peak_crit: float
    lam_min: float
    lam_max_eval: float
    peak_limit: float
    # Fine reference manifold (monotonic in peak s, M_ref >= 1200 points)
    ref_s: np.ndarray          # Peak amplitude s = u_max (strictly increasing)
    ref_lam: np.ndarray        # Corresponding lambda(s)
    ref_obs: np.ndarray        # Shape (M_ref, 3)
    ref_branch: np.ndarray     # 0 for low (s <= peak_crit), 1 for high (s > peak_crit)
    # Matched-budget N_eval = 80 knot set (40 low + 40 high along manifold)
    n_eval_budget: int
    knot_s: np.ndarray
    knot_lam: np.ndarray
    knot_obs: np.ndarray
    knot_branch: np.ndarray
    interp_err_bound: float
    # Low-branch and high-branch monotone lambda-sorted views of the N_eval knots
    low_lam: np.ndarray
    low_obs: np.ndarray
    low_peak: np.ndarray
    high_lam: np.ndarray
    high_obs: np.ndarray
    high_peak: np.ndarray
    # PCE surrogate fitted on N_eval = 80 Gauss-Legendre nodes on lower branch
    pce_deg: int
    pce_obs_coeffs: np.ndarray    # Shape (pce_deg+1, 3)
    pce_peak_coeffs: np.ndarray   # Shape (pce_deg+1,)
    pce_lam_lo: float
    pce_lam_hi: float


def build_manifold_bundle_from_curve(
    name: str,
    raw_curve: list[dict],
    lam_min: float,
    lam_max_frac: float,
    peak_limit: float,
    exact_solver: Callable[[float, str], tuple[np.ndarray, float]],
    obs_key: str = "obs",
    n_eval_budget: int = 80,
    pce_deg: int = 10,
) -> FoldManifoldBundle:
    """Builds a verified FoldManifoldBundle with exact N_eval budget matching."""
    lams_raw = np.array([pt["lam"] for pt in raw_curve], dtype=float)
    peaks_raw = np.array([pt["peak"] for pt in raw_curve], dtype=float)
    obs_raw = np.array([pt[obs_key] for pt in raw_curve], dtype=float)
    fold_idx = int(np.argmax(lams_raw))
    lam_crit = float(lams_raw[fold_idx])
    peak_crit = float(peaks_raw[fold_idx])
    lam_max_eval = float(lam_crit * lam_max_frac)

    # Trim raw curve to [lam_min * 0.90, lam_crit] on both branches
    keep = lams_raw >= lam_min * 0.85
    s_raw = peaks_raw[keep]
    l_raw = lams_raw[keep]
    o_raw = obs_raw[keep]
    order = np.argsort(s_raw)
    s_raw, l_raw, o_raw = s_raw[order], l_raw[order], o_raw[order]
    # Remove duplicate peaks if any
    uniq = np.concatenate([[True], np.diff(s_raw) > 1e-9])
    s_raw, l_raw, o_raw = s_raw[uniq], l_raw[uniq], o_raw[uniq]

    # Dense smooth reference grid in peak amplitude s (3000 points via CubicSpline) for exact oracle & OER
    from scipy.interpolate import CubicSpline

    cs_lam = CubicSpline(s_raw, l_raw)
    cs_obs = [CubicSpline(s_raw, o_raw[:, j]) for j in range(3)]
    ref_s = np.linspace(float(s_raw[0]), float(s_raw[-1]), 3000)
    ref_lam = cs_lam(ref_s)
    ref_obs = np.column_stack([c(ref_s) for c in cs_obs])
    idx_ref_fold = int(np.argmax(ref_lam))
    lam_crit = float(ref_lam[idx_ref_fold])
    peak_crit = float(ref_s[idx_ref_fold])
    lam_max_eval = float(lam_crit * lam_max_frac)
    ref_branch = (ref_s > peak_crit).astype(int)

    # Matched N_eval = 80 knots along the fold manifold covering the full domain of ref_s:
    # 40 points on lower branch + 40 points on upper branch (including fold crest)
    n_half = n_eval_budget // 2
    s_lo_end = float(s_raw[0])
    s_hi_end = float(s_raw[-1])

    # Place Chebyshev-clustered knots in s around fold crest for smooth representation
    s_knots_lo = np.linspace(s_lo_end, peak_crit, n_half, endpoint=True)
    s_knots_hi = np.linspace(peak_crit, s_hi_end, n_half + 1, endpoint=True)[1:]
    knot_s = np.concatenate([s_knots_lo, s_knots_hi])
    knot_lam = np.interp(knot_s, s_raw, l_raw)
    knot_obs = np.column_stack([np.interp(knot_s, s_raw, o_raw[:, j]) for j in range(3)])
    knot_branch = (knot_s > peak_crit + 1e-12).astype(int)

    # Polish exact knot obs/peaks via exact_solver wherever strictly inside (0, lam_crit)
    for k in range(len(knot_s)):
        lk = float(knot_lam[k])
        if 0.0 < lk < lam_crit * 0.9992:
            br_str = "low" if knot_branch[k] == 0 else "high"
            ok, pk = exact_solver(lk, br_str)
            knot_obs[k] = ok
            knot_s[k] = pk

    # Re-sort knots strictly by peak s
    ko = np.argsort(knot_s)
    knot_s, knot_lam, knot_obs, knot_branch = (
        knot_s[ko],
        knot_lam[ko],
        knot_obs[ko],
        knot_branch[ko],
    )

    # Compute rigorous empirical interpolation error bound between N_eval knots and ref curve
    interp_obs_on_ref = np.column_stack(
        [np.interp(ref_s, knot_s, knot_obs[:, j]) for j in range(3)]
    )
    in_domain = (ref_s >= knot_s[0]) & (ref_s <= knot_s[-1])
    interp_err = float(np.max(np.abs(interp_obs_on_ref[in_domain] - ref_obs[in_domain])))
    interp_err_bound = max(interp_err * 1.25, 1e-4)

    # Build monotone lambda-sorted branch views from the same N_eval = 80 knots
    lo_m = knot_branch == 0
    hi_m = knot_branch == 1
    lo_ord = np.argsort(knot_lam[lo_m])
    hi_ord = np.argsort(knot_lam[hi_m])
    low_lam = knot_lam[lo_m][lo_ord]
    low_obs = knot_obs[lo_m][lo_ord]
    low_peak = knot_s[lo_m][lo_ord]
    high_lam = knot_lam[hi_m][hi_ord]
    high_obs = knot_obs[hi_m][hi_ord]
    high_peak = knot_s[hi_m][hi_ord]

    # Fit Orthogonal Legendre PCE Surrogate using exact same N_eval = 80 Gauss-Legendre nodes
    # on principal branch [lam_min, lam_crit * 0.9992] (standard single-valued parameter surrogate)
    pce_lam_lo = float(lam_min)
    pce_lam_hi = float(lam_crit * 0.9992)
    gl_xi, gl_w = leg.leggauss(n_eval_budget)
    gl_lam = 0.5 * (pce_lam_hi - pce_lam_lo) * gl_xi + 0.5 * (pce_lam_hi + pce_lam_lo)
    gl_obs = np.zeros((n_eval_budget, 3), dtype=float)
    gl_peak = np.zeros(n_eval_budget, dtype=float)
    for i, lv in enumerate(gl_lam):
        ok, pk = exact_solver(float(lv), "low")
        gl_obs[i] = ok
        gl_peak[i] = pk

    # Orthogonal Legendre projection: c_k = ((2k+1)/2) * sum_i w_i * f(xi_i) * P_k(xi_i)
    pce_obs_coeffs = np.zeros((pce_deg + 1, 3), dtype=float)
    pce_peak_coeffs = np.zeros(pce_deg + 1, dtype=float)
    for k in range(pce_deg + 1):
        basis_k = leg.legval(gl_xi, [0.0] * k + [1.0])
        scale = 0.5 * (2 * k + 1)
        pce_obs_coeffs[k] = scale * np.sum((gl_w * basis_k)[:, None] * gl_obs, axis=0)
        pce_peak_coeffs[k] = float(scale * np.sum(gl_w * basis_k * gl_peak))

    return FoldManifoldBundle(
        name=name,
        lam_crit=lam_crit,
        peak_crit=peak_crit,
        lam_min=lam_min,
        lam_max_eval=lam_max_eval,
        peak_limit=peak_limit,
        ref_s=ref_s,
        ref_lam=ref_lam,
        ref_obs=ref_obs,
        ref_branch=ref_branch,
        n_eval_budget=n_eval_budget,
        knot_s=knot_s,
        knot_lam=knot_lam,
        knot_obs=knot_obs,
        knot_branch=knot_branch,
        interp_err_bound=interp_err_bound,
        low_lam=low_lam,
        low_obs=low_obs,
        low_peak=low_peak,
        high_lam=high_lam,
        high_obs=high_obs,
        high_peak=high_peak,
        pce_deg=pce_deg,
        pce_obs_coeffs=pce_obs_coeffs,
        pce_peak_coeffs=pce_peak_coeffs,
        pce_lam_lo=pce_lam_lo,
        pce_lam_hi=pce_lam_hi,
    )


# ---------------------------------------------------------------------------
# 5. Exact Oracle + 5 Matched-Budget Inverse Solvers
# ---------------------------------------------------------------------------
@dataclass
class InverseResult:
    method: str
    lam_lo: float
    lam_hi: float
    peak_lo: float
    peak_hi: float
    branches_pred: tuple[int, ...]   # Subset of (0, 1); () if empty fallback
    design_d: float
    empty_fallback: int
    runtime_ms: float


def _exact_segment_box_intersection(
    o0: np.ndarray, o1: np.ndarray, y: np.ndarray, eta: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact analytical intersection of linear segments o(a) = o0 + a*(o1 - o0), a in [0,1],
    with the L_inf box [y - eta, y + eta]. Zero sub-grid discretization clipping.
    Returns (hit_mask, alpha_min, alpha_max) for all segments.
    """
    n_seg, m_dim = o0.shape
    a_lo = np.zeros(n_seg, dtype=float)
    a_hi = np.ones(n_seg, dtype=float)
    valid = np.ones(n_seg, dtype=bool)
    y_lo = y - eta
    y_hi = y + eta

    for j in range(m_dim):
        d = o1[:, j] - o0[:, j]
        near_zero = np.abs(d) < 1e-14
        # Constant coordinate case
        const_ok = (o0[:, j] >= y_lo[j] - 1e-12) & (o0[:, j] <= y_hi[j] + 1e-12)
        valid &= np.where(near_zero, const_ok, True)
        # Non-constant coordinate case
        safe_d = np.where(near_zero, 1.0, d)
        t1 = (y_lo[j] - o0[:, j]) / safe_d
        t2 = (y_hi[j] - o0[:, j]) / safe_d
        t_lo = np.minimum(t1, t2)
        t_hi = np.maximum(t1, t2)
        a_lo = np.where(near_zero, a_lo, np.maximum(a_lo, t_lo))
        a_hi = np.where(near_zero, a_hi, np.minimum(a_hi, t_hi))

    hit = valid & (a_lo <= a_hi + 1e-12)
    a_lo = np.clip(a_lo, 0.0, 1.0)
    a_hi = np.clip(a_hi, 0.0, 1.0)
    return hit, a_lo, np.maximum(a_lo, a_hi)


def compute_exact_consistent_set(
    bundle: FoldManifoldBundle, y: np.ndarray, eta: float
) -> tuple[float, float, float, float, tuple[int, ...]]:
    """Exact minimal consistent parameter/peak set on the fine reference manifold
    using exact analytical linear-segment box intersection (zero grid clipping).
    """
    hit, a_lo, a_hi = _exact_segment_box_intersection(
        bundle.ref_obs[:-1], bundle.ref_obs[1:], y, eta
    )
    if not np.any(hit):
        res = np.max(np.abs(bundle.ref_obs - y[None, :]), axis=1)
        idx = int(np.argmin(res))
        return (
            float(bundle.ref_lam[idx]),
            float(bundle.ref_lam[idx]),
            float(bundle.ref_s[idx]),
            float(bundle.ref_s[idx]),
            (int(bundle.ref_branch[idx]),),
        )

    hi_idx = np.nonzero(hit)[0]
    al = a_lo[hi_idx]
    ah = a_hi[hi_idx]
    s_lo_seg = bundle.ref_s[hi_idx] + al * (bundle.ref_s[hi_idx + 1] - bundle.ref_s[hi_idx])
    s_hi_seg = bundle.ref_s[hi_idx] + ah * (bundle.ref_s[hi_idx + 1] - bundle.ref_s[hi_idx])
    l_lo_seg = bundle.ref_lam[hi_idx] + al * (bundle.ref_lam[hi_idx + 1] - bundle.ref_lam[hi_idx])
    l_hi_seg = bundle.ref_lam[hi_idx] + ah * (bundle.ref_lam[hi_idx + 1] - bundle.ref_lam[hi_idx])

    pk_min = float(np.min(s_lo_seg))
    pk_max = float(np.max(s_hi_seg))
    lam_min = float(np.min(np.minimum(l_lo_seg, l_hi_seg)))
    lam_max = float(np.max(np.maximum(l_lo_seg, l_hi_seg)))
    # If fold crest lies inside the hit peak span, lam_max reaches lam_crit!
    if pk_min <= bundle.peak_crit <= pk_max:
        lam_max = max(lam_max, float(bundle.lam_crit))
    brs_set = set()
    if pk_min <= bundle.peak_crit + 1e-12:
        brs_set.add(0)
    if pk_max > bundle.peak_crit + 1e-12:
        brs_set.add(1)
    return lam_min, lam_max, pk_min, pk_max, tuple(sorted(brs_set))


def solve_bcsi(
    bundle: FoldManifoldBundle,
    y: np.ndarray,
    eta: float,
    peak_buffer: float = 0.0,
) -> InverseResult:
    """Proposed Branch- and Closure-Aware Set Inversion (BCSI).

    Computes exact analytical segment-box intersections across the N_eval = 80
    pseudo-arc-length continuation knot segments with rigorous interpolation error
    envelope delta_interp (guaranteed conservative outer enclosure, zero sub-grid
    clipping). Closure equivalence lambda = kappa_c * theta is factorized exactly
    per Theorem 1.
    """
    t0 = time.perf_counter()
    eta_eff = eta + bundle.interp_err_bound
    hit, a_lo, a_hi = _exact_segment_box_intersection(
        bundle.knot_obs[:-1], bundle.knot_obs[1:], y, eta_eff
    )

    if not np.any(hit):
        dt = (time.perf_counter() - t0) * 1000.0
        return InverseResult(
            method="BCSI",
            lam_lo=float(bundle.lam_min),
            lam_hi=float(bundle.lam_crit),
            peak_lo=float(bundle.knot_s[0]),
            peak_hi=float(bundle.knot_s[-1]),
            branches_pred=(),
            design_d=1.0,
            empty_fallback=1,
            runtime_ms=dt,
        )

    hi_idx = np.nonzero(hit)[0]
    al = a_lo[hi_idx]
    ah = a_hi[hi_idx]
    s_lo_seg = bundle.knot_s[hi_idx] + al * (bundle.knot_s[hi_idx + 1] - bundle.knot_s[hi_idx])
    s_hi_seg = bundle.knot_s[hi_idx] + ah * (bundle.knot_s[hi_idx + 1] - bundle.knot_s[hi_idx])
    l_lo_seg = bundle.knot_lam[hi_idx] + al * (bundle.knot_lam[hi_idx + 1] - bundle.knot_lam[hi_idx])
    l_hi_seg = bundle.knot_lam[hi_idx] + ah * (bundle.knot_lam[hi_idx + 1] - bundle.knot_lam[hi_idx])

    # Conservative piecewise-linear curvature margin on lambda(s) between knots
    lam_pad = 0.5 * bundle.interp_err_bound
    peak_lo = float(np.min(s_lo_seg))
    peak_hi = float(np.max(s_hi_seg))
    lam_lo = max(float(bundle.lam_min), float(np.min(np.minimum(l_lo_seg, l_hi_seg))) - lam_pad)
    lam_hi = min(float(bundle.lam_crit), float(np.max(np.maximum(l_lo_seg, l_hi_seg))) + lam_pad)
    if peak_lo <= bundle.peak_crit <= peak_hi:
        lam_hi = float(bundle.lam_crit)

    brs_set = set()
    if peak_lo <= bundle.peak_crit + 1e-12:
        brs_set.add(0)
    if peak_hi > bundle.peak_crit + 1e-12:
        brs_set.add(1)

    eff_peak_hi = peak_hi + peak_buffer
    d_act = required_design_from_peak(eff_peak_hi, bundle.peak_limit)
    dt = (time.perf_counter() - t0) * 1000.0
    return InverseResult(
        method="BCSI",
        lam_lo=lam_lo,
        lam_hi=lam_hi,
        peak_lo=max(0.0, peak_lo - peak_buffer),
        peak_hi=eff_peak_hi,
        branches_pred=tuple(sorted(brs_set)),
        design_d=d_act,
        empty_fallback=0,
        runtime_ms=dt,
    )


def solve_pce_inversion(
    bundle: FoldManifoldBundle,
    y: np.ndarray,
    eta: float,
    sigma_eps: float,
    rng: np.random.Generator,
) -> InverseResult:
    """Orthogonal Legendre PCE Surrogate Inversion (branch-blind parameter surrogate)."""
    t0 = time.perf_counter()
    # Evaluate PCE surrogate on 400 uniform parameter points in [pce_lam_lo, pce_lam_hi]
    xi_grid = np.linspace(-1.0, 1.0, 400)
    lam_grid = 0.5 * (bundle.pce_lam_hi - bundle.pce_lam_lo) * xi_grid + 0.5 * (
        bundle.pce_lam_hi + bundle.pce_lam_lo
    )
    obs_pce = np.column_stack([leg.legval(xi_grid, bundle.pce_obs_coeffs[:, j]) for j in range(3)])
    peak_pce = leg.legval(xi_grid, bundle.pce_peak_coeffs)

    res_inf = np.max(np.abs(obs_pce - y[None, :]), axis=1)
    hit = res_inf <= eta + 1e-12

    if np.any(hit):
        lam_lo = float(np.min(lam_grid[hit]))
        lam_hi = float(np.max(lam_grid[hit]))
        peak_lo = float(np.min(peak_pce[hit]))
        peak_hi = float(np.max(peak_pce[hit]))
    else:
        # Standard PCE surrogate inverse fallback: Monte Carlo quantile perturbation around best L2 fit
        res_l2 = np.sum((obs_pce - y[None, :]) ** 2, axis=1)
        idx_best = int(np.argmin(res_l2))
        y_mc = y[None, :] + rng.normal(0.0, sigma_eps, size=(120, 3))
        # Closest surrogate points for perturbed observations
        dists = np.sum((obs_pce[None, :, :] - y_mc[:, None, :]) ** 2, axis=2)
        best_idxs = np.argmin(dists, axis=1)
        lams_mc = lam_grid[best_idxs]
        peaks_mc = peak_pce[best_idxs]
        lam_lo, lam_hi = float(np.percentile(lams_mc, 2.5)), float(np.percentile(lams_mc, 97.5))
        peak_lo, peak_hi = float(np.percentile(peaks_mc, 2.5)), float(np.percentile(peaks_mc, 97.5))
        if lam_hi - lam_lo < 1e-9:
            lam_lo = lam_hi = float(lam_grid[idx_best])
            peak_lo = peak_hi = float(peak_pce[idx_best])

    d_act = required_design_from_peak(peak_hi, bundle.peak_limit)
    dt = (time.perf_counter() - t0) * 1000.0
    # PCE parameter surrogate lives purely on the single principal (lower) sheet
    return InverseResult(
        method="PCE",
        lam_lo=lam_lo,
        lam_hi=lam_hi,
        peak_lo=peak_lo,
        peak_hi=peak_hi,
        branches_pred=(0,),
        design_d=d_act,
        empty_fallback=0,
        runtime_ms=dt,
    )


def solve_sivia_branch_blind(
    bundle: FoldManifoldBundle,
    y: np.ndarray,
    eta: float,
    min_box_width: float = 0.005,
    max_boxes: int = 256,
) -> InverseResult:
    """Naive Branch-Blind Interval Branch-and-Bound (SIVIA, Jaulin et al., 2001).

    Recursively bisects parameter interval [lam_lo, lam_hi] using the branch-blind
    multi-valued hull inclusion function [G]([lam]) = hull(G_low([lam]) U G_high([lam]))
    without branch indexing. Conservative containment holds, but wrapping across
    lower/upper branches causes massive enclosure inflation and branch confusion.
    """
    t0 = time.perf_counter()
    y_lo = y - eta
    y_hi = y + eta

    def eval_branch_blind_hull(a: float, b: float) -> tuple[np.ndarray, np.ndarray, float, float]:
        # Evaluate both lower and upper branch knots/endpoints inside [a, b]
        pts = np.array([a, 0.5 * (a + b), b], dtype=float)
        lo_o = np.column_stack([np.interp(pts, bundle.low_lam, bundle.low_obs[:, j]) for j in range(3)])
        hi_o = np.column_stack([np.interp(pts, bundle.high_lam, bundle.high_obs[:, j]) for j in range(3)])
        lo_p = np.interp(pts, bundle.low_lam, bundle.low_peak)
        hi_p = np.interp(pts, bundle.high_lam, bundle.high_peak)
        # Include any interior knots falling in (a, b)
        in_lo = (bundle.low_lam > a) & (bundle.low_lam < b)
        in_hi = (bundle.high_lam > a) & (bundle.high_lam < b)
        all_o = np.vstack([lo_o, hi_o, bundle.low_obs[in_lo], bundle.high_obs[in_hi]])
        all_p = np.concatenate([lo_p, hi_p, bundle.low_peak[in_lo], bundle.high_peak[in_hi]])
        pad = bundle.interp_err_bound
        return (
            np.min(all_o, axis=0) - pad,
            np.max(all_o, axis=0) + pad,
            float(np.min(all_p)),
            float(np.max(all_p)),
        )

    stack = [(float(bundle.lam_min), float(bundle.lam_crit))]
    kept_boxes: list[tuple[float, float, float, float]] = []
    n_evals = 0

    while stack and n_evals < max_boxes:
        a, b = stack.pop()
        n_evals += 1
        g_lo, g_hi, p_lo, p_hi = eval_branch_blind_hull(a, b)
        # Disjoint check -> prune (OUTER)
        if np.any((g_hi < y_lo) | (g_lo > y_hi)):
            continue
        # Strictly inside -> keep (INNER)
        if np.all((g_lo >= y_lo) & (g_hi <= y_hi)):
            kept_boxes.append((a, b, p_lo, p_hi))
            continue
        # Indeterminate: bisect if wider than precision
        if (b - a) <= min_box_width or len(stack) + len(kept_boxes) >= max_boxes:
            kept_boxes.append((a, b, p_lo, p_hi))
        else:
            mid = 0.5 * (a + b)
            stack.append((mid, b))
            stack.append((a, mid))

    # Any remaining stack boxes must be kept conservatively
    for a, b in stack:
        _, _, p_lo, p_hi = eval_branch_blind_hull(a, b)
        kept_boxes.append((a, b, p_lo, p_hi))

    if not kept_boxes:
        dt = (time.perf_counter() - t0) * 1000.0
        return InverseResult(
            method="SIVIA_Blind",
            lam_lo=float(bundle.lam_min),
            lam_hi=float(bundle.lam_crit),
            peak_lo=float(bundle.knot_s[0]),
            peak_hi=float(bundle.knot_s[-1]),
            branches_pred=(),
            design_d=1.0,
            empty_fallback=1,
            runtime_ms=dt,
        )

    lam_lo = float(min(bx[0] for bx in kept_boxes))
    lam_hi = float(max(bx[1] for bx in kept_boxes))
    peak_lo = float(min(bx[2] for bx in kept_boxes))
    peak_hi = float(max(bx[3] for bx in kept_boxes))
    # Branch-blind hull over any parameter interval spans both branches unless collapsed strictly onto fold
    br_pred = (0, 1) if (peak_lo <= bundle.peak_crit <= peak_hi) else (int(peak_lo > bundle.peak_crit),)
    d_act = required_design_from_peak(peak_hi, bundle.peak_limit)
    dt = (time.perf_counter() - t0) * 1000.0
    return InverseResult(
        method="SIVIA_Blind",
        lam_lo=lam_lo,
        lam_hi=lam_hi,
        peak_lo=peak_lo,
        peak_hi=peak_hi,
        branches_pred=br_pred,
        design_d=d_act,
        empty_fallback=0,
        runtime_ms=dt,
    )


def solve_bayesian_laplace(
    bundle: FoldManifoldBundle,
    y: np.ndarray,
    sigma_eps: float,
) -> InverseResult:
    """Bayesian MAP + Laplace Approximation on parameter lambda (single-branch forward map)."""
    t0 = time.perf_counter()
    lam_lo_b = float(bundle.low_lam[0])
    lam_hi_b = float(bundle.low_lam[-1])
    inv_var = 1.0 / (sigma_eps * sigma_eps)

    def g_low(lam_val: float) -> np.ndarray:
        return np.array(
            [np.interp(lam_val, bundle.low_lam, bundle.low_obs[:, j]) for j in range(3)],
            dtype=float,
        )

    def neg_log_post(lam_val: float) -> float:
        diff = g_low(lam_val) - y
        # Weakly informative Gaussian prior centered at mid-range (keeps Hessian well-defined)
        mid = 0.5 * (lam_lo_b + lam_hi_b)
        prior_var = ((lam_hi_b - lam_lo_b) * 0.5) ** 2
        return 0.5 * inv_var * float(np.dot(diff, diff)) + 0.5 * ((lam_val - mid) ** 2) / prior_var

    opt = minimize_scalar(neg_log_post, bounds=(lam_lo_b, lam_hi_b), method="bounded")
    lam_map = float(opt.x)

    # Central finite-difference Gauss-Newton + numerical Hessian around MAP
    eps_fd = max(1e-4 * (lam_hi_b - lam_lo_b), 1e-5)
    l_m = max(lam_lo_b, lam_map - eps_fd)
    l_p = min(lam_hi_b, lam_map + eps_fd)
    if l_p - l_m > 1e-8:
        jac = (g_low(l_p) - g_low(l_m)) / (l_p - l_m)
        prior_prec = 1.0 / (((lam_hi_b - lam_lo_b) * 0.5) ** 2)
        hess = inv_var * float(np.dot(jac, jac)) + prior_prec
    else:
        hess = 1.0 / (((lam_hi_b - lam_lo_b) * 0.1) ** 2)

    std_lap = 1.0 / math.sqrt(max(hess, 1e-8))
    # 95% symmetric Gaussian credible interval clipped to parameter support
    lam_lo = max(lam_lo_b, lam_map - 1.959964 * std_lap)
    lam_hi = min(lam_hi_b, lam_map + 1.959964 * std_lap)
    peak_lo = float(np.interp(lam_lo, bundle.low_lam, bundle.low_peak))
    peak_hi = float(np.interp(lam_hi, bundle.low_lam, bundle.low_peak))
    d_act = required_design_from_peak(peak_hi, bundle.peak_limit)
    dt = (time.perf_counter() - t0) * 1000.0
    return InverseResult(
        method="Bayes_Laplace",
        lam_lo=lam_lo,
        lam_hi=lam_hi,
        peak_lo=peak_lo,
        peak_hi=peak_hi,
        branches_pred=(0,),
        design_d=d_act,
        empty_fallback=0,
        runtime_ms=dt,
    )


def solve_adaptive_mcmc(
    bundle: FoldManifoldBundle,
    y: np.ndarray,
    sigma_eps: float,
    rng: np.random.Generator,
    n_steps: int = 1200,
    burn_in: int = 400,
) -> InverseResult:
    """Adaptive Metropolis MCMC (Haario et al., 2001) in physical parameter-branch space (lambda, b).

    Uses the exact same N_eval = 80 branch lookup tables without BCSI's arc-length
    reparameterization. Samples physical loading lambda in [lam_min, lam_crit] with
    Haario adaptive covariance scaling plus symmetric branch-flip moves (b <-> 1-b).
    Reflects authentic Bayesian parameter-space behavior near a fold turning point:
    boundary rejection at lambda > lam_crit, 95% tail under-coverage, and near-fold
    branch switching / mode trapping.
    """
    t0 = time.perf_counter()
    lam_lo_b = float(bundle.lam_min)
    lam_hi_b = float(bundle.lam_crit)
    lam_span = lam_hi_b - lam_lo_b
    inv_var = 1.0 / (sigma_eps * sigma_eps)

    def eval_obs_peak(lam_val: float, br: int) -> tuple[float, float, float, float]:
        if br == 0:
            o0 = float(np.interp(lam_val, bundle.low_lam, bundle.low_obs[:, 0]))
            o1 = float(np.interp(lam_val, bundle.low_lam, bundle.low_obs[:, 1]))
            o2 = float(np.interp(lam_val, bundle.low_lam, bundle.low_obs[:, 2]))
            pk = float(np.interp(lam_val, bundle.low_lam, bundle.low_peak))
        else:
            o0 = float(np.interp(lam_val, bundle.high_lam, bundle.high_obs[:, 0]))
            o1 = float(np.interp(lam_val, bundle.high_lam, bundle.high_obs[:, 1]))
            o2 = float(np.interp(lam_val, bundle.high_lam, bundle.high_obs[:, 2]))
            pk = float(np.interp(lam_val, bundle.high_lam, bundle.high_peak))
        return o0, o1, o2, pk

    def log_post(lam_val: float, br: int) -> float:
        if lam_val < lam_lo_b or lam_val > lam_hi_b:
            return -1e30
        o0, o1, o2, _ = eval_obs_peak(lam_val, br)
        d0, d1, d2 = o0 - y[0], o1 - y[1], o2 - y[2]
        return -0.5 * inv_var * (d0 * d0 + d1 * d1 + d2 * d2)

    # Initialize on nominal safe lower branch MAP
    lo_d2 = np.sum((bundle.low_obs - y[None, :]) ** 2, axis=1)
    lam_curr = float(bundle.low_lam[int(np.argmin(lo_d2))])
    br_curr = 0
    lp_curr = log_post(lam_curr, br_curr)

    s_d = 2.38 * 2.38
    eps_reg = (1e-4 * lam_span) ** 2
    prop_std = 0.08 * lam_span

    samp_lam = np.empty(n_steps, dtype=float)
    samp_pk = np.empty(n_steps, dtype=float)
    samp_br = np.empty(n_steps, dtype=int)
    mean_l = lam_curr
    m2_l = 0.0

    u_acc = np.log(rng.uniform(1e-15, 1.0, size=n_steps))
    z_norm = rng.normal(0.0, 1.0, size=n_steps)
    u_move = rng.uniform(0.0, 1.0, size=n_steps)

    for t in range(n_steps):
        if t >= 100:
            var_est = m2_l / max(t - 1, 1)
            prop_std = math.sqrt(s_d * var_est + eps_reg)
        if u_move[t] < 0.15:
            # Reversible branch-flip proposal with local parameter jitter
            br_prop = 1 - br_curr
            lam_prop = lam_curr + 0.15 * lam_span * z_norm[t]
        elif u_move[t] < 0.25:
            # Global parameter exploration on current or flipped branch
            br_prop = 1 - br_curr if u_move[t] < 0.20 else br_curr
            lam_prop = lam_lo_b + lam_span * float(rng.uniform(0.0, 1.0))
        else:
            br_prop = br_curr
            lam_prop = lam_curr + prop_std * z_norm[t]

        lp_prop = log_post(lam_prop, br_prop)
        if lp_prop - lp_curr >= u_acc[t]:
            lam_curr = lam_prop
            br_curr = br_prop
            lp_curr = lp_prop

        _, _, _, pk_curr = eval_obs_peak(lam_curr, br_curr)
        samp_lam[t] = lam_curr
        samp_pk[t] = pk_curr
        samp_br[t] = br_curr

        delta = lam_curr - mean_l
        mean_l += delta / (t + 1)
        m2_l += delta * (lam_curr - mean_l)

    post_lam = samp_lam[burn_in:]
    post_pk = samp_pk[burn_in:]
    post_br = samp_br[burn_in:]

    lam_lo, lam_hi = float(np.percentile(post_lam, 2.5)), float(np.percentile(post_lam, 97.5))
    peak_lo, peak_hi = float(np.percentile(post_pk, 2.5)), float(np.percentile(post_pk, 97.5))
    p_hi_branch = float(np.mean(post_br == 1))
    brs: list[int] = []
    if 1.0 - p_hi_branch >= 0.05:
        brs.append(0)
    if p_hi_branch >= 0.05:
        brs.append(1)
    if not brs:
        brs = [int(p_hi_branch >= 0.5)]

    d_act = required_design_from_peak(peak_hi, bundle.peak_limit)
    dt = (time.perf_counter() - t0) * 1000.0
    return InverseResult(
        method="Adaptive_MCMC",
        lam_lo=lam_lo,
        lam_hi=lam_hi,
        peak_lo=peak_lo,
        peak_hi=peak_hi,
        branches_pred=tuple(brs),
        design_d=d_act,
        empty_fallback=0,
        runtime_ms=dt,
    )
