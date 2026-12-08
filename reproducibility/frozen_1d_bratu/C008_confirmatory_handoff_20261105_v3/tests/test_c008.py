import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from c008_nanofluid import (  # noqa: E402
    A_CRIT,
    CLOSURES,
    LAMBDA_CRIT,
    branch_solution,
    effective_lambda,
    peak_temperature,
    solve_bratu_bvp,
)


def test_two_branch_domain_and_symmetry():
    lam = 2.0
    x = np.linspace(0, 1, 101)
    low = branch_solution(x, lam, "low")
    high = branch_solution(x, lam, "high")
    assert 0 < A_CRIT < 3
    assert 0 < LAMBDA_CRIT < 4
    assert np.allclose(low, low[::-1])
    assert np.allclose(high, high[::-1])
    assert peak_temperature(lam, "high") > peak_temperature(lam, "low")


def test_closure_scales_are_explicit_and_design_reduces_loading():
    assert {c.name for c in CLOSURES} == {"maxwell_effective", "bruggeman_effective"}
    for c in CLOSURES:
        assert effective_lambda(2.0, c, 0.8) == effective_lambda(2.0, c, 0.0)


def test_independent_collocation_matches_exact_branch():
    for branch in ("low", "high"):
        sol, diag = solve_bratu_bvp(2.0, branch, n=81, tol=1e-7)
        assert diag["success"]
        assert diag["max_bc_residual"] < 1e-7
        assert diag["max_abs_error"] < 2e-5
