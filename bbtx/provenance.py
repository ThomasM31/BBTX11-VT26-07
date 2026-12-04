"""Who ran what, when, with which version of the code.

Recorded in each run's ``run.json`` by ``bbtx.paths``. The git information is
taken from the clone that ``bbtx`` was installed from (``pip install -e .``),
which is why every clone should have its own virtual environment.

Notebooks are compared by their cells' code and text only: outputs, execution
counts and metadata change every time a notebook runs and are left out, so a
notebook that was only re-run doesn't count as a code change.
"""

from __future__ import annotations

import difflib
import json
import platform
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from bbtx.locations import REPO_ROOT, current_user

MAX_DIFF_BYTES = 5_000_000


def now() -> datetime:
    return datetime.now().astimezone()


def _git(*args: str) -> str | None:
    try:
        out = subprocess.run(["git", "-C", str(REPO_ROOT), *args],
                             capture_output=True, text=True, encoding="utf-8",
                             errors="replace", timeout=30)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return out.stdout if out.returncode == 0 else None


def _notebook_source(text: str | None) -> list[str]:
    """A notebook's cells as plain lines: code and markdown only, no outputs or metadata."""
    if not text:
        return []
    try:
        cells = json.loads(text).get("cells", [])
    except (ValueError, AttributeError):
        return text.splitlines(keepends=True)  # not valid notebook JSON: compare as text
    lines = []
    for i, cell in enumerate(cells):
        src = cell.get("source", "")
        src = "".join(src) if isinstance(src, list) else src
        lines.append(f"# %% cell {i} [{cell.get('cell_type', '?')}]\n")
        lines.extend(line + "\n" for line in src.splitlines())
        lines.append("\n")
    return lines


def _notebook_diffs() -> dict[str, str]:
    """Changed notebook -> diff of its cell sources ("" if only outputs changed)."""
    names = (_git("diff", "HEAD", "--name-only", "-z", "--", "*.ipynb") or "").split("\0")
    diffs = {}
    for name in filter(None, names):
        old = _notebook_source(_git("show", f"HEAD:{name}"))  # None if new since HEAD
        f = REPO_ROOT / name
        new = _notebook_source(f.read_text(encoding="utf-8", errors="replace") if f.exists() else None)
        diffs[name] = "".join(difflib.unified_diff(old, new, f"a/{name}", f"b/{name}"))
    return diffs


def git_info() -> dict | None:
    """Commit, branch and uncommitted changes of the clone the code runs from."""
    commit = _git("rev-parse", "HEAD")
    if commit is None:
        return None
    output_only = {name for name, diff in _notebook_diffs().items() if not diff}
    status = _git("status", "--porcelain") or ""
    changed = [line[3:] for line in status.splitlines()
               if line and line[3:].strip('"') not in output_only]
    return {
        "commit": commit.strip(),
        "branch": (_git("rev-parse", "--abbrev-ref", "HEAD") or "").strip(),
        "dirty": bool(changed),
        "changed_files": changed[:200],
        "notebooks_rerun": sorted(output_only),  # only outputs changed: not a code change
        "repo": str(REPO_ROOT),
    }


def save_uncommitted_diff(target: Path) -> Path | None:
    """Write the uncommitted code changes to ``target``; None if there are none.

    ``git diff HEAD`` for ordinary files, plus a cell-source diff for notebooks.
    """
    diff = (_git("diff", "HEAD", "--", ".", ":(exclude)*.ipynb") or "")
    diff += "".join(_notebook_diffs().values())
    if not diff:
        return None
    data = diff.encode("utf-8")
    if len(data) > MAX_DIFF_BYTES:
        data = data[:MAX_DIFF_BYTES] + b"\n\n[... truncated by bbtx ...]\n"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)
    return target


def context() -> dict:
    """Everything recorded each time a run is created or a step runs."""
    return {
        "time": now().isoformat(timespec="seconds"),
        "user": current_user(),
        "host": platform.node(),
        "python": sys.executable,
        "git": git_info(),
    }
