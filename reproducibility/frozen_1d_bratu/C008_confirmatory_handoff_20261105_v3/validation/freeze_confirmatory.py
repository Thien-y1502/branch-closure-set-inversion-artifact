from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CFG = ROOT / "configs" / "confirmatory_v1.json"
LOCK = ROOT / "data" / "C008_CONFIRMATORY_LOCK.json"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main() -> None:
    rng = random.Random(20261110)
    cases = []
    # Balanced across closure, branch and loading; theta is on the inverse grid
    # so coverage is tested without interpolation ambiguity.
    theta_values = [1.8, 2.0, 2.2, 2.4, 2.6, 2.8]
    for theta in theta_values:
        for closure_index in (0, 1):
            for branch in ("low", "high"):
                for _ in range(5):
                    cases.append({
                        "seed": rng.randrange(1, 2**31 - 1),
                        "theta": theta,
                        "closure_index": closure_index,
                        "branch": branch,
                    })
    rng.shuffle(cases)
    cfg = {
        "experiment_id": "C008-CONFIRMATORY-v1",
        "status": "FROZEN_CONFIRMATORY_READY_TO_EXECUTE",
        "frozen_at_utc": "2026-11-05T12:00:00Z",
        "seed_policy": "explicit balanced case list; no case, tolerance, metric or baseline changes after opening",
        "parent_pilot": "results/pilot_v3",
        "cases": cases,
        "x_obs": [0.25, 0.5, 0.75],
        "theta_grid": [1.8, 1.9, 2.0, 2.1, 2.2, 2.3, 2.4, 2.5, 2.6, 2.7, 2.8],
        "observation_noise_scale": 0.004,
        "observation_bound_eta": 0.012,
        "design_grid": [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.0],
        "peak_limit": 1.0,
        "rules": {
            "coverage_min": 0.90,
            "branch_recall_min": 0.90,
            "proposed_violation_max": 0.05,
            "proposed_not_worse_point": True,
            "proposed_not_worse_single_closure": True,
            "solver_error_max": 0.0001,
            "false_branch_rate_report_only": True,
        },
        "statistics": "Wilson 95% intervals for coverage/violation; paired case-level differences for design cost; no post-hoc tuning.",
        "reuse_policy": "single confirmatory opening; any redesign demotes this run and requires a new explicit lock",
    }
    CFG.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    LOCK.write_text(json.dumps({
        "status": "FROZEN_CONFIRMATORY_LOCK_OPENED_FOR_SINGLE_EXECUTION",
        "config_sha256": sha256(CFG),
        "case_count": len(cases),
        "case_digest": hashlib.sha256(json.dumps(cases, sort_keys=True).encode()).hexdigest(),
        "opened_at_utc": "2026-11-05T12:00:00Z",
        "reuse_policy": cfg["reuse_policy"],
    }, indent=2), encoding="utf-8")
    print(json.dumps({"config": str(CFG), "lock": str(LOCK), "config_sha256": sha256(CFG), "case_count": len(cases)}, indent=2))


if __name__ == "__main__":
    main()
