"""Delegate studio build to _rebuild_v2_figures.py."""
import runpy
from pathlib import Path
runpy.run_path(str(Path(__file__).resolve().parent / "_rebuild_v2_figures.py"), run_name="__main__")
