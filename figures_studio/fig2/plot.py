"""Delegate to canonical V2 script.py for Figure 2."""
import runpy
from pathlib import Path
runpy.run_path(str(Path(__file__).resolve().parent / "script.py"), run_name="__main__")
