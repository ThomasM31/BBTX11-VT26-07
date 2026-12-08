"""Shared helpers for the BBTX11-VT26-07 project. Install with ``pip install -e .``."""

from bbtx.locations import LOCATIONS, resolve_root
from bbtx.paths import Project, Run, Training

__all__ = ["LOCATIONS", "Project", "Run", "Training", "resolve_root"]
