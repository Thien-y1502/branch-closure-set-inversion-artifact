from __future__ import annotations

import hashlib
import json
import shutil
import zipfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DELIVERABLES = ROOT.parents[1] / "deliverables"
STAGE = DELIVERABLES / "C008_confirmatory_handoff_20261105_v3"
ZIP = DELIVERABLES / "C008_confirmatory_handoff_20261105_v3.zip"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def copy_tree(src: Path, dst: Path) -> None:
    for item in src.iterdir():
        if item.name in {"__pycache__", ".git"}:
            continue
        target = dst / item.name
        if item.is_dir():
            target.mkdir(parents=True, exist_ok=True)
            copy_tree(item, target)
        else:
            shutil.copy2(item, target)


def main() -> None:
    DELIVERABLES.mkdir(parents=True, exist_ok=True)
    if STAGE.exists():
        raise RuntimeError(f"stage already exists: {STAGE}")
    STAGE.mkdir(parents=True)
    for name in ["configs", "data", "figures", "ledgers", "results", "src", "tests", "validation"]:
        (STAGE / name).mkdir()
        copy_tree(ROOT / name, STAGE / name)
    for p in ROOT.iterdir():
        if p.is_file() and p.name not in {"MANIFEST.json", "SHA256SUMS.txt"} and p.suffix.lower() in {".md", ".json", ".py", ".txt", ".m"}:
            shutil.copy2(p, STAGE / p.name)
    (STAGE / "HANDOFF_README.md").write_text(
        "# C008 confirmatory handoff\n\n"
        "Status: CONDITIONAL_SYNTHETIC_PASS_NOT_AUTOMATICALLY_Q1_READY. "
        "The v2 fresh-lock compact branch/closure benchmark passes; v1 NaN paired-statistics evidence is preserved. "
        "The artifact does not claim full physical nanofluid validation or causal efficacy.\n",
        encoding="utf-8",
    )
    (STAGE / "RELEASE_EXECUTION_LOG.txt").write_text(
        "Observed execution log\n"
        "- pytest -q tests: 3 passed\n"
        "- pilot_v1: initial control-sign error exposed infeasible high-branch behavior; repair was documented and pilot_v3 passed\n"
        "- confirmatory_v1: main gates passed but paired cost statistic was NaN; demoted and retained as negative analysis evidence\n"
        "- confirmatory_v2: 120 fresh balanced cases; coverage 1.0, branch recall 1.0, proposed violation 0, point violation 0.5\n"
        "- independent solve_bvp audit: max absolute error 5.67e-11\n"
        "- MATLAB R2026b: F1 safety/cost figure exported as vector PDF/SVG and PNG preview\n",
        encoding="utf-8",
    )
    files = []
    omitted = []
    for p in sorted(STAGE.rglob("*")):
        if p.is_file() and p.name not in {"MANIFEST.json", "SHA256SUMS.txt"}:
            if p.stat().st_size == 0:
                omitted.append(str(p.relative_to(STAGE)).replace("\\", "/"))
            else:
                files.append({"path": str(p.relative_to(STAGE)).replace("\\", "/"), "bytes": p.stat().st_size, "sha256": sha256(p)})
    manifest = {
        "project_id": "C008",
        "release_id": "C008_confirmatory_handoff_20261105_v3",
        "status": "CONDITIONAL_SYNTHETIC_PASS_NOT_AUTOMATICALLY_Q1_READY",
        "reproducibility_level": "R2_RESULTS_REGENERATED",
        "execution_command": "pytest -q tests; python validation/run_confirmatory.py --config configs/confirmatory_v2.json --lock data/C008_CONFIRMATORY_V2_LOCK.json --out results/confirmatory_v2",
        "execution_environment": "Python 3.12.10; NumPy 2.1.3; pandas 3.1.0; SciPy 1.18.1; MATLAB R2026b Update 1",
        "verification_timestamp": datetime.now(timezone.utc).isoformat(),
        "critical_unresolved": [
            "full physical nine-state nanofluid validation is not included",
            "closure multipliers are manufactured alternatives rather than a complete property database",
            "causal physical intervention claims are not supported",
            "learned PINN/Bayesian baselines remain planned for physical-model phase",
        ],
        "files": files,
        "omitted_zero_byte_files": omitted,
    }
    (STAGE / "MANIFEST.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (STAGE / "SHA256SUMS.txt").write_text("\n".join(f"{x['sha256']}  {x['path']}" for x in files) + "\n", encoding="utf-8")
    if ZIP.exists():
        raise RuntimeError(f"zip already exists: {ZIP}")
    with zipfile.ZipFile(ZIP, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for p in sorted(STAGE.rglob("*")):
            if p.is_file():
                zf.write(p, Path(STAGE.name) / p.relative_to(STAGE))
    print(json.dumps({"stage": str(STAGE), "zip": str(ZIP), "bytes": ZIP.stat().st_size, "files": len(files), "status": manifest["status"]}, indent=2))


if __name__ == "__main__":
    main()
