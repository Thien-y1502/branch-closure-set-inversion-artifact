"""Certified branch/closure inverse benchmark for C008.

The benchmark is a manufactured nonlinear thermal BVP (Bratu equation) with
two analytic solution branches.  Nanofluid closure alternatives enter through
an explicitly recorded effective-property multiplier.  The analytic branch
catalogue is the certification oracle for the compact benchmark; the optional
``solve_bratu_bvp`` routine independently checks selected branches with
SciPy's collocation solver.  No claim is made that the reduced benchmark is a
complete replacement for the inherited nine-state nanofluid system.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Literal

import numpy as np
from scipy.integrate import solve_bvp
from scipy.optimize import brentq

Branch = Literal["low", "high"]


def _critical_a() -> float:
    return float(brentq(lambda a: np.tanh(a / 2.0) - 2.0 / a, 2.0, 3.0))


A_CRIT = _critical_a()
LAMBDA_CRIT = float(2.0 * A_CRIT**2 / np.cosh(A_CRIT / 2.0) ** 2)


@dataclass(frozen=True)
class Closure:
    name: str
    scale: float


CLOSURES = (
    Closure("maxwell_effective", 0.90),
    Closure("bruggeman_effective", 1.10),
)


@dataclass(frozen=True)
class Candidate:
    closure: str
    branch: Branch
    theta: float
    residual: float


def lambda_from_a(a: float) -> float:
    return float(2.0 * a * a / np.cosh(a / 2.0) ** 2)


@lru_cache(maxsize=8192)
def branch_a(lam_rounded: float, branch: Branch) -> float:
    lam = float(lam_rounded)
    if not (0.0 < lam < LAMBDA_CRIT):
        raise ValueError(f"lambda={lam} outside two-branch Bratu domain")
    if branch == "low":
        return float(brentq(lambda a: lambda_from_a(a) - lam, 1e-10, A_CRIT))
    if branch == "high":
        # The high branch is finite for all lambda values used by C008.
        return float(brentq(lambda a: lambda_from_a(a) - lam, A_CRIT, 50.0))
    raise ValueError(branch)


def branch_solution(x: np.ndarray, lam: float, branch: Branch) -> np.ndarray:
    a = branch_a(round(float(lam), 12), branch)
    x = np.asarray(x, dtype=float)
    return -2.0 * np.log(np.cosh(a * (x - 0.5)) / np.cosh(a / 2.0))


def peak_temperature(lam: float, branch: Branch) -> float:
    return float(branch_solution(np.array([0.5]), lam, branch)[0])


def effective_lambda(theta: float, closure: Closure, design: float = 0.0) -> float:
    # The inverse problem is evaluated at the uncontrolled operating point.
    # ``design`` is retained only for API compatibility; the deployed control
    # is an explicit post-solution cooling factor in ``required_design``.
    return float(closure.scale * max(theta, 0.05))


def observations(theta: float, closure: Closure, branch: Branch, x_obs: np.ndarray) -> np.ndarray:
    lam = effective_lambda(theta, closure, 0.0)
    return branch_solution(x_obs, lam, branch)


def solve_bratu_bvp(lam: float, branch: Branch, n: int = 101, tol: float = 1e-8):
    """Independent collocation check against the analytic branch catalogue."""
    x = np.linspace(0.0, 1.0, n)
    y0 = branch_solution(x, lam, branch)
    dy = np.gradient(y0, x)
    y_guess = np.vstack([y0, dy])

    def rhs(xv: np.ndarray, y: np.ndarray) -> np.ndarray:
        return np.vstack([y[1], -lam * np.exp(np.clip(y[0], -50.0, 50.0))])

    def bc(ya: np.ndarray, yb: np.ndarray) -> np.ndarray:
        return np.array([ya[0], yb[0]])

    sol = solve_bvp(rhs, bc, x, y_guess, tol=tol, max_nodes=20000)
    dense_x = np.linspace(0.0, 1.0, 2001)
    numerical = sol.sol(dense_x)[0]
    analytic = branch_solution(dense_x, lam, branch)
    return sol, {
        "success": bool(sol.success),
        "max_abs_error": float(np.max(np.abs(numerical - analytic))),
        "max_bc_residual": float(np.max(np.abs(bc(sol.y[:, 0], sol.y[:, -1])))),
        "nodes": int(sol.x.size),
    }


def invert_set(
    y: np.ndarray,
    x_obs: np.ndarray,
    theta_grid: np.ndarray,
    closures: tuple[Closure, ...],
    eta: float,
) -> list[Candidate]:
    candidates: list[Candidate] = []
    for closure in closures:
        for branch in ("low", "high"):
            for theta in theta_grid:
                pred = observations(float(theta), closure, branch, x_obs)
                residual = float(np.max(np.abs(pred - y)))
                if residual <= eta + 1e-12:
                    candidates.append(Candidate(closure.name, branch, float(theta), residual))
    return candidates


def required_design(theta: float, closure: Closure, branch: Branch, limit: float, grid: np.ndarray) -> float:
    for d in grid:
        lam = effective_lambda(theta, closure, 0.0)
        controlled_peak = (1.0 - float(d)) * peak_temperature(lam, branch)
        if controlled_peak <= limit + 1e-12:
            return float(d)
    return float(grid.max())


def robust_action(candidates: list[Candidate], limit: float, grid: np.ndarray, closures: tuple[Closure, ...]) -> float:
    if not candidates:
        return float(grid.max())
    cmap = {c.name: c for c in closures}
    return float(max(required_design(c.theta, cmap[c.closure], c.branch, limit, grid) for c in candidates))


def point_action(y: np.ndarray, x_obs: np.ndarray, theta_grid: np.ndarray, closure: Closure, limit: float, grid: np.ndarray) -> float:
    # Closest single-closure, low-branch point inverse baseline.
    scores = [(float(np.max(np.abs(observations(float(theta), closure, "low", x_obs) - y))), float(theta)) for theta in theta_grid]
    _, theta_hat = min(scores)
    return required_design(theta_hat, closure, "low", limit, grid)


def branch_aware_action(candidates: list[Candidate], limit: float, grid: np.ndarray, closures: tuple[Closure, ...]) -> float:
    # Closure-aware but branch-restricted baseline: uses low branch only.
    low = [c for c in candidates if c.branch == "low"]
    return robust_action(low, limit, grid, closures)


def evaluate_case(
    *,
    seed: int,
    theta: float,
    closure: Closure,
    branch: Branch,
    x_obs: np.ndarray,
    theta_grid: np.ndarray,
    eta: float,
    limit: float,
    design_grid: np.ndarray,
    noise_scale: float,
) -> dict:
    rng = np.random.default_rng(seed)
    truth = observations(theta, closure, branch, x_obs)
    y = truth + rng.normal(0.0, noise_scale, size=truth.size)
    candidates = invert_set(y, x_obs, theta_grid, CLOSURES, eta)
    selected = {(c.closure, c.branch, round(c.theta, 10)) for c in candidates}
    true_key = (closure.name, branch, round(float(theta), 10))
    covered = int(true_key in selected)
    cmap = {c.name: c for c in CLOSURES}
    actions = {
        "proposed_robust": robust_action(candidates, limit, design_grid, CLOSURES),
        "closure_aware_low": branch_aware_action(candidates, limit, design_grid, CLOSURES),
        "single_closure_point": point_action(y, x_obs, theta_grid, CLOSURES[0], limit, design_grid),
        "oracle": required_design(theta, closure, branch, limit, design_grid),
    }
    rows = []
    for method, d in actions.items():
        lam_after = effective_lambda(theta, closure, 0.0)
        peak = (1.0 - float(d)) * peak_temperature(lam_after, branch)
        rows.append({
            "method": method,
            "design": float(d),
            "peak_temperature": float(peak),
            "limit": float(limit),
            "violation": int(peak > limit + 1e-12),
            "theta": float(theta),
            "closure": closure.name,
            "branch": branch,
        })
    return {
        "seed": int(seed),
        "theta": float(theta),
        "closure": closure.name,
        "branch": branch,
        "coverage": covered,
        "candidate_count": len(candidates),
        "false_candidate_count": int(sum((c.closure, c.branch, round(c.theta, 10)) != true_key for c in candidates)),
        "branch_recall": int(any((c.closure, c.branch) == (closure.name, branch) for c in candidates)),
        "candidate_width": float(max((c.theta for c in candidates), default=np.nan) - min((c.theta for c in candidates), default=np.nan)) if candidates else float("nan"),
        "rows": rows,
    }
