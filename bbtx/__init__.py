"""Shared helpers for the BBTX11-VT26-07 project. Install with ``pip install -e .``."""

from bbtx.locations import LOCATIONS, resolve_root
from bbtx.paths import Evaluation, Project, Run, Training

import sys as _sys

# in Jupyter / IPython: Tab completes run / training ids and dataset names (bbtx/completion.py)
if "IPython" in _sys.modules:
    try:
        from bbtx import completion as _completion
        _completion.register()
    except Exception:  # never let completion break the import
        pass

__all__ =["LOCATIONS", "Evaluation", "Project", "Run", "Training", "resolve_root"]
