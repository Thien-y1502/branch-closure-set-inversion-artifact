from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "confirmatory_v2"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    method = pd.read_csv(OUT / "confirmatory_method_rows.csv")
    summary = {}
    for name, part in method.groupby("method"):
        summary[name] = {"n": int(len(part)), "violation_rate": float(part.violation.mean()), "mean_design": float(part.design.mean())}
    pivot = method.pivot(index="case_index", columns="method", values="design")
    pairwise = {}
    for baseline in ["oracle", "closure_aware_low", "single_closure_point"]:
        gap = pivot["proposed_robust"] - pivot[baseline]
        pairwise[f"proposed_minus_{baseline}"] = {"mean": float(gap.mean()), "median": float(gap.median()), "n": int(gap.notna().sum())}
    payload = {
        "status": "POSTHOC_DERIVED_FROM_LOCKED_V2_ROWS",
        "source_sha256": sha256(OUT / "confirmatory_method_rows.csv"),
        "method_summary": summary,
        "paired_design_gaps": pairwise,
        "interpretation": "Proposed and oracle have equal mean action; proposed uses less action than closure-aware-low on high-branch cases because the latter falls back to maximum action when no low-branch candidate is admissible.",
    }
    (OUT / "posthoc_analysis_v2.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
