"""Rebuild all 6 V2 publication figures for 12_J45_Branch_Closure_Bratu via studio scripts."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

STUDIO = Path(__file__).resolve().parent
SHARED = STUDIO.parents[1] / "_SHARED_Q1_STUDIO_V2"


def main() -> None:
    subprocess.run(
        [sys.executable, str(SHARED / "compile_tikz.py"),
         str(STUDIO / "fig1" / "fig1.tikz.tex"),
         str(STUDIO / "fig1"), "fig1",
         "--overleaf-pdf", str(STUDIO.parent / "overleaf_package" / "fig1.pdf")],
        check=True,
    )
    for name in ("fig2", "fig3", "fig4", "fig5", "fig6"):
        subprocess.run([sys.executable, str(STUDIO / name / "script.py")], check=True)
    print("All 6 V2 figures for 12_J45 rebuilt cleanly.")


if __name__ == "__main__":
    main()
