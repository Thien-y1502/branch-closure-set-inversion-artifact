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


def wilson(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    den = 1 + z * z / n
    center = (p + z * z / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return float(center - half), float(center + half)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=ROOT / "configs/confirmatory_v1.json")
    ap.add_argument("--lock", type=Path, default=ROOT / "data/C008_CONFIRMATORY_LOCK.json")
    ap.add_argument("--out", type=Path, default=ROOT / "results/confirmatory_v1")
    args = ap.parse_args()
    cfg_path = args.config if args.config.is_absolute() else ROOT / args.config
    lock_path = args.lock if args.lock.is_absolute() else ROOT / args.lock
    out = args.out if args.out.is_absolute() else ROOT / args.out
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    if lock["config_sha256"] != sha256(cfg_path):
        raise RuntimeError("lock/config hash mismatch")
    out.mkdir(parents=True, exist_ok=True)
    x_obs = np.asarray(cfg["x_obs"], dtype=float)
    theta_grid = np.asarray(cfg["theta_grid"], dtype=float)
    design_grid = np.asarray(cfg["design_grid"], dtype=float)
    cases = []
    method_rows = []
    for c in cfg["cases"]:
        result = evaluate_case(seed=int(c["seed"]), theta=float(c["theta"]), closure=CLOSURES[int(c["closure_index"])], branch=c["branch"],
                               x_obs=x_obs, theta_grid=theta_grid, eta=float(cfg["observation_bound_eta"]),
                               limit=float(cfg["peak_limit"]), design_grid=design_grid,
                               noise_scale=float(cfg["observation_noise_scale"]))
        result["case_index"] = len(cases)
        cases.append(result)
        for row in result["rows"]:
            row["case_index"] = result["case_index"]
            method_rows.append(row)
    case_df = pd.DataFrame([{k: v for k, v in c.items() if k != "rows"} for c in cases])
    method_df = pd.DataFrame(method_rows)
    case_df.to_csv(out / "confirmatory_case_rows.csv", index=False)
    method_df.to_csv(out / "confirmatory_method_rows.csv", index=False)
    summaries = []
    for method, part in method_df.groupby("method"):
        k = int(part.violation.sum()); n = int(len(part))
        summaries.append({"method": method, "n": n, "violation_rate": float(part.violation.mean()),
                          "violation_wilson95_low": wilson(k, n)[0], "violation_wilson95_high": wilson(k, n)[1],
                          "mean_design": float(part.design.mean()), "mean_peak": float(part.peak_temperature.mean())})
    summary_df = pd.DataFrame(summaries)
    summary_df.to_csv(out / "confirmatory_summary_by_method.csv", index=False)
    solver_checks = []
    for lam in (1.8, 2.4, 3.0):
        for branch in ("low", "high"):
            _, d = solve_bratu_bvp(lam, branch, n=101, tol=1e-8)
            d.update({"lambda": lam, "branch": branch})
            solver_checks.append(d)
    max_solver = float(max(x["max_abs_error"] for x in solver_checks))
    prop = method_df[method_df.method == "proposed_robust"]
    point = method_df[method_df.method == "single_closure_point"]
    low = method_df[method_df.method == "closure_aware_low"]
    oracle = method_df[method_df.method == "oracle"]
    checks = {
        "coverage": float(case_df.coverage.mean()) >= cfg["rules"]["coverage_min"],
        "branch_recall": float(case_df.branch_recall.mean()) >= cfg["rules"]["branch_recall_min"],
        "proposed_violation": float(prop.violation.mean()) <= cfg["rules"]["proposed_violation_max"],
        "proposed_not_worse_point": float(prop.violation.mean()) <= float(point.violation.mean()),
        "proposed_not_worse_single_closure": float(prop.violation.mean()) <= float(low.violation.mean()),
        "independent_solver": max_solver <= cfg["rules"]["solver_error_max"],
    }
    # Paired safety/performance summaries are reported, not tuned on final data.
    paired = prop[["case_index", "design"]].merge(oracle[["case_index", "design"]], on="case_index", suffixes=("_proposed", "_oracle"))
    paired_gap = float((paired.design_proposed - paired.design_oracle).mean())
    summary = {
        "experiment_id": cfg["experiment_id"],
        "status": "EXECUTED_CONFIRMATORY_SINGLE_LOCKED_RUN",
        "gate_decision": "CONFIRMATORY_PASS" if all(checks.values()) else "CONFIRMATORY_FAIL_OR_CONDITIONAL",
        "checks": checks,
        "metrics": {
            "coverage": float(case_df.coverage.mean()),
            "coverage_wilson95": wilson(int(case_df.coverage.sum()), len(case_df)),
            "branch_recall": float(case_df.branch_recall.mean()),
            "mean_candidate_count": float(case_df.candidate_count.mean()),
            "mean_false_candidate_count": float(case_df.false_candidate_count.mean()),
            "proposed_violation": float(prop.violation.mean()),
            "point_violation": float(point.violation.mean()),
            "closure_aware_low_violation": float(low.violation.mean()),
            "oracle_violation": float(oracle.violation.mean()),
            "proposed_mean_design": float(prop.design.mean()),
            "oracle_mean_design": float(oracle.design.mean()),
            "paired_cost_gap_vs_oracle": paired_gap,
            "max_independent_solver_error": max_solver,
        },
        "counts": {"cases": len(case_df), "methods": sorted(method_df.method.unique().tolist())},
        "config_sha256": sha256(cfg_path),
        "lock_sha256": sha256(lock_path),
        "run_sha256": sha256(Path(__file__)),
        "environment": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__},
        "limitations": [
            "manufactured Bratu benchmark certifies the compact branch catalogue but is not full experimental nanofluid validation",
            "closure multipliers are explicit model-form alternatives, not measurements of every nanofluid",
            "no causal claim is made for physical intervention outcomes",
        ],
    }
    (out / "confirmatory_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    manifest = {"files": []}
    for p in sorted(out.glob("*")):
        if p.is_file() and p.name != "manifest.json":
            manifest["files"].append({"path": p.name, "bytes": p.stat().st_size, "sha256": sha256(p)})
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
