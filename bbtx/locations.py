"""Where the project's data lives on each machine.

This is the ONLY file that knows about machine-specific absolute paths.
Everything below the root (folder names, layout) is defined in ``bbtx.paths``.

The data root is chosen in this order:

1. ``location`` passed in code, e.g. ``Project.at("workstation")``. It can be a
   name from ``LOCATIONS`` below or a literal directory path.
2. The environment variable ``BBTX_DATA_ROOT`` (a directory path).
3. The environment variable ``BBTX_LOCATION`` (a name from ``LOCATIONS``).

Typical setup is to put one line in your shell profile (``~/.bashrc``)::

    export BBTX_LOCATION=workstation_user

and then never pass a location in code at all.
"""

from __future__ import annotations

import getpass
import os
from pathlib import Path
from typing import Callable

ENV_DATA_ROOT = "BBTX_DATA_ROOT"
ENV_LOCATION = "BBTX_LOCATION"

REPO_ROOT = Path(__file__).resolve().parent.parent


def current_user() -> str:
    return os.environ.get("USER") or os.environ.get("USERNAME") or getpass.getuser()


def _workstation_mount() -> Path:
    """The directory on the workstation that contains ``12tb_dsk3`` and ``workspaces``."""
    for parent in (REPO_ROOT, *REPO_ROOT.parents):
        if (parent / "12tb_dsk3").is_dir():
            return parent
    raise FileNotFoundError(
        f"No parent of {REPO_ROOT} contains '12tb_dsk3'; "
        "the 'workstation' locations only work when the repo is on the workstation."
    )


# name -> function returning the data root for that machine/mode.
# Functions (not plain paths) so that e.g. the workstation lookup only runs when used.
LOCATIONS: dict[str, Callable[[], Path]] = {
    # workstation (/mnt/...)
    "workstation":      lambda: _workstation_mount() / "workspaces" / "shared",
    "workstation_user": lambda: _workstation_mount() / "workspaces" / current_user(),
    # small, non-sensitive simulated data inside the repo (gitignored)
    "simulated":        lambda: REPO_ROOT / "simulated",
}


def resolve_root(location: str | os.PathLike | None = None) -> Path:
    """Return the data root directory. See the module docstring for the lookup order."""
    if location is None:
        if os.environ.get(ENV_DATA_ROOT):
            return Path(os.environ[ENV_DATA_ROOT]).expanduser()
        location = os.environ.get(ENV_LOCATION)
        if not location:
            raise RuntimeError(
                "No data location set. Either pass one, e.g. Project.at('workstation'), "
                f"or set {ENV_LOCATION} to one of {sorted(LOCATIONS)} "
                f"or {ENV_DATA_ROOT} to a directory."
            )

    location = str(location)
    if location in LOCATIONS:
        return LOCATIONS[location]()
    if "/" in location or "\\" in location:
        return Path(location).expanduser()
    raise ValueError(
        f"Unknown location '{location}'. Use one of {sorted(LOCATIONS)} or a directory path."
    )
