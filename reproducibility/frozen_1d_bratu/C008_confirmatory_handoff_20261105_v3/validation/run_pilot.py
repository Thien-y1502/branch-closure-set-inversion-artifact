from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from c008_nanofluid import CLOSURES, evaluate_case, solve_bratu_bvp  # noqa: E402


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=ROOT / "configs/pilot_v1.json")
    ap.add_argument("--out", type=Path, default=ROOT / "results/pilot_v1")
    args = ap.parse_args()
    cfg_path = args.config if args.config.is_absolute() else ROOT / args.config
    out = args.out if args.out.is_absolute() else ROOT / args.out
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(int(cfg["seed"]))
    theta_values = np.asarray(cfg["theta_values"], dtype=float)
    x_obs = np.asarray(cfg["x_obs"], dtype=float)
    theta_grid = np.asarray(cfg["theta_grid"], dtype=float)
    design_grid = np.asarray(cfg["design_grid"], dtype=float)
    cases = []
    for i in range(int(cfg["n_cases"])):
        theta = float(rng.choice(theta_values))
        closure = CLOSURES[int(rng.choice(cfg["closure_indices"]))]
        branch = str(rng.choice(cfg["branches"]))
        cases.append(evaluate_case(seed=int(rng.integers(1, 2**31 - 1)), theta=theta, closure=closure, branch=branch,
                                   x_obs=x_obs, theta_grid=theta_grid, eta=float(cfg["observation_bound_eta"]),
                                   limit=float(cfg["peak_limit"]), design_grid=design_grid,
                                   noise_scale=float(cfg["observation_noise_scale"])))
    rows = []
    for c in cases:
        rows.extend(c["rows"])
    case_df = pd.DataFrame([{k: v for k, v in c.items() if k != "rows"} for c in cases])
    method_df = pd.DataFrame(rows)
    case_df.to_csv(out / "pilot_case_rows.csv", index=False)
    method_df.to_csv(out / "pilot_method_rows.csv", index=False)
    summary = {}
    for method, part in method_df.groupby("method"):
        summary[method] = {
            "n": int(len(part)),
            "violation_rate": float(part.violation.mean()),
            "mean_design": float(part.design.mean()),
            "mean_peak": float(part.peak_temperature.mean()),
        }
    solver_checks = []
    for lam in (1.8, 2.4, 3.0):
        for branch in ("low", "high"):
            _, d = solve_bratu_bvp(lam, branch, n=81, tol=1e-7)
            d.update({"lambda": lam, "branch": branch})
            solver_checks.append(d)
    cover = float(case_df.coverage.mean())
    max_solver = float(max(x["max_abs_error"] for x in solver_checks))
    checks = {
        "coverage": cover >= cfg["rules"]["coverage_min"],
        "proposed_violation": summary["proposed_robust"]["violation_rate"] <= cfg["rules"]["proposed_violation_max"],
        "point_violation_not_too_high": summary["single_closure_point"]["violation_rate"] <= cfg["rules"]["point_violation_max"],
        "independent_solver": max_solver <= cfg["rules"]["independent_solver_error_max"],
    }
    payload = {
        "experiment_id": cfg["experiment_id"],
        "status": "EXECUTED_PILOT",
        "gate_decision": "GO_TO_CONFIRMATORY_DESIGN" if all(checks.values()) else "REDESIGN_OR_DIAGNOSE",
        "checks": checks,
        "coverage": cover,
        "summary": summary,
        "solver_checks": solver_checks,
        "config_sha256": sha256(cfg_path),
        "run_sha256": sha256(Path(__file__)),
        "environment": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__},
    }
    (out / "pilot_summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    manifest = {"files": []}
    for p in sorted(out.glob("*")):
        if p.is_file() and p.name != "manifest.json":
            manifest["files"].append({"path": p.name, "bytes": p.stat().st_size, "sha256": sha256(p)})
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
