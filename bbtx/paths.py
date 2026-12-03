"""Folder layout of the project's data.

Attribute names match folder names, so ``project.metadata`` is ``.../metadata``
and ``run.masks`` is ``.../masks``. The full layout under the data root:

    <root>/                              chosen in bbtx/locations.py
      reactome/                          Reactome assets, shared by all datasets
      datasets/<dataset>/                "rosmap" (train/test), "gse157827" (generalisability)
        raw/                             converted .h5ad input
        metadata/                        subject metadata (AD status, age, train subjects...)
        interim/                         intermediates shared by runs
          expr_counts/ filter_genes/ hvg_lists/ hvg_common/
        figures/                         figures that span several runs
        legacy/                          old outputs not tied to a run (from migrate_layout)
        runs/<variant>/<params>/<run_id>/   EVERYTHING one preprocessing run produces
          run.json                       who/when/which commit, settings, later steps
          provenance/                    uncommitted code changes (git diff) per step
          stratified/                    AD+NCI / MCIP split, train/test subject lists
          processed/                     final preprocessed data
          masks/                         BINN mask matrices
          models/binn/                   weights, tensors, hyperparameters, history
          results/binn/ results/svm/ results/shap/
          figures/

``variant`` is the preprocessing pipeline (full_pipeline, danish, hvg_non_pseudo,
pseudo_non_hvg, ...), ``params`` the settings string, e.g. "mg_200_mc_200_mhvg1000",
and ``run_id`` is "<YYMMDD_HHMMSS>_<user>" - a new one every time preprocessing runs,
so nothing is ever overwritten, even when two people run the same settings.

Typical use::

    # preprocessing: start a new run
    run = project.new_run("full_pipeline", "mg_200_mc_200_mhvg1000", settings={...})
    ...write to run.processed...
    run.finish()

    # later steps: use the latest finished run (or pass run_id=... to pick one)
    run = project.find_run("full_pipeline", "mg_200_mc_200_mhvg1000")
    run.log_step("masks", n_layers=4)
    ...write to run.masks...

Input folders (raw, metadata, reactome) are never created automatically.
Output folders are created the first time you access them. To see what exists::

    python -m bbtx --location simulated
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path

from bbtx import provenance
from bbtx.locations import current_user, resolve_root

DEFAULT_DATASET = "rosmap"
DEFAULT_PARAMS = "default"  # for variants without settings, e.g. danish
RUN_FILE = "run.json"


def _out(path: Path) -> Path:
    """Output folder: create it on first access."""
    path.mkdir(parents=True, exist_ok=True)
    return path


def _write_json(path: Path, data: dict) -> None:
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")
    os.replace(tmp, path)  # atomic: readers never see a half-written file


@dataclass(frozen=True)
class Project:
    """Paths for one dataset under one data root."""

    root: Path
    dataset: str = DEFAULT_DATASET

    @classmethod
    def at(cls, location: str | os.PathLike | None = None,
           dataset: str = DEFAULT_DATASET) -> Project:
        """``location``: a name from bbtx/locations.py, a path, or None to use the env vars."""
        return cls(resolve_root(location), dataset)

    def with_dataset(self, dataset: str) -> Project:
        """Same data root, other dataset (e.g. the generalisability cohort)."""
        return Project(self.root, dataset)

    # --- runs -----------------------------------------------------------------
    def new_run(self, variant: str, params: str = DEFAULT_PARAMS, *,
                settings: dict | None = None, note: str | None = None) -> Run:
        """Start a new run: a fresh, timestamped folder plus ``run.json``.

        ``settings``: the values used (thresholds, seeds...). ``note``: free text,
        e.g. "mito threshold on raw counts". The date, user, git commit/branch and
        any uncommitted code changes are recorded automatically.
        """
        params = params or DEFAULT_PARAMS
        ctx = provenance.context()
        user = re.sub(r"[^A-Za-z0-9_-]", "", current_user()) or "user"
        stamp = provenance.now().strftime("%y%m%d_%H%M%S")
        base = self.dir / "runs" / variant / params
        base.mkdir(parents=True, exist_ok=True)
        for n in range(100):  # same user, same second: add a counter
            run_id = f"{stamp}_{user}" + (f"_{n}" if n else "")
            try:
                (base / run_id).mkdir()
                break
            except FileExistsError:
                continue
        else:
            raise RuntimeError(f"could not create a new run folder in {base}")

        run = Run(self, variant, params, run_id)
        diff = provenance.save_uncommitted_diff(run.dir / "provenance" / f"{stamp}_create.diff")
        _write_json(run.dir / RUN_FILE, {
            "run_id": run_id,
            "dataset": self.dataset,
            "variant": variant,
            "params": params,
            "note": note,
            "settings": settings or {},
            "created": {**ctx, "uncommitted_diff": diff and diff.name},
            "finished": None,
            "steps": [],
        })
        return run

    def runs(self, variant: str | None = None, params: str | None = None) -> list[Run]:
        """All runs (optionally of one variant / params), oldest first."""
        base = self.dir / "runs"
        found = [Run(self, f.parent.parent.parent.name, f.parent.parent.name, f.parent.name)
                 for f in base.glob(f"{variant or '*'}/{params or '*'}/*/{RUN_FILE}")]
        return sorted(found, key=lambda r: (r.info.get("created", {}).get("time") or "", r.run_id))

    def find_run(self, variant: str, params: str = DEFAULT_PARAMS,
                 run_id: str | None = None, *, finished_only: bool = True) -> Run:
        """A specific run (``run_id``), or else the latest finished one."""
        params = params or DEFAULT_PARAMS
        if run_id:
            run = Run(self, variant, params, run_id)
            if not (run.dir / RUN_FILE).exists():
                raise FileNotFoundError(f"No run {run_id!r} in {run.dir.parent}")
            return run
        candidates = self.runs(variant, params)
        finished = [r for r in candidates if r.info.get("finished")]
        if finished_only and finished:
            return finished[-1]
        if not finished_only and candidates:
            return candidates[-1]
        unfinished = ", ".join(r.run_id for r in candidates) or "none"
        raise FileNotFoundError(
            f"No finished {variant}/{params} run in {self.dir / 'runs'} "
            f"(unfinished: {unfinished}). Run the preprocessing first, call run.finish() "
            f"at its end, or pass run_id=... explicitly."
        )

    # --- shared by all datasets ---------------------------------------------
    @property
    def reactome(self) -> Path:
        return self.root / "reactome"

    # --- per dataset ----------------------------------------------------------
    @property
    def dir(self) -> Path:
        return self.root / "datasets" / self.dataset

    @property
    def raw(self) -> Path:
        return self.dir / "raw"

    @property
    def metadata(self) -> Path:
        return self.dir / "metadata"

    @property
    def interim(self) -> Path:
        return _out(self.dir / "interim")

    @property
    def expr_counts(self) -> Path:
        return _out(self.interim / "expr_counts")

    @property
    def filter_genes(self) -> Path:
        return _out(self.interim / "filter_genes")

    @property
    def hvg_lists(self) -> Path:
        return _out(self.interim / "hvg_lists")

    @property
    def hvg_common(self) -> Path:
        return _out(self.interim / "hvg_common")

    @property
    def figures(self) -> Path:
        return _out(self.dir / "figures")

    @property
    def legacy(self) -> Path:
        """Old outputs that couldn't be tied to one run (put here by bbtx.migrate_layout)."""
        return self.dir / "legacy"

    def __str__(self) -> str:
        rows = [("root", self.root), ("reactome", self.reactome), ("dataset", self.dir),
                ("raw", self.raw), ("metadata", self.metadata),
                ("interim", self.dir / "interim"), ("figures", self.dir / "figures"),
                ("runs", self.dir / "runs"), ("legacy", self.legacy)]
        return _table(f"Project(dataset={self.dataset!r})", rows)


@dataclass(frozen=True)
class Run:
    """Everything one preprocessing run produces, plus the steps that use it.

    Get one from ``Project.new_run`` (preprocessing) or ``Project.find_run`` (later steps).
    """

    project: Project
    variant: str
    params: str
    run_id: str

    @property
    def dir(self) -> Path:
        return self.project.dir / "runs" / self.variant / self.params / self.run_id

    @property
    def info(self) -> dict:
        """Contents of ``run.json``."""
        f = self.dir / RUN_FILE
        return json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}

    def log_step(self, step: str, **details) -> None:
        """Record that a step (e.g. "masks", "binn_training") ran on this run:
        when, by whom, with which commit and uncommitted changes, plus ``details``."""
        ctx = provenance.context()
        stamp = provenance.now().strftime("%y%m%d_%H%M%S")
        diff = provenance.save_uncommitted_diff(self.dir / "provenance" / f"{stamp}_{step}.diff")
        info = self.info
        info.setdefault("steps", []).append(
            {"step": step, **ctx, "uncommitted_diff": diff and diff.name, "details": details})
        _write_json(self.dir / RUN_FILE, info)

    def finish(self) -> None:
        """Mark the preprocessing as complete; only finished runs are picked by find_run."""
        info = self.info
        info["finished"] = provenance.now().isoformat(timespec="seconds")
        _write_json(self.dir / RUN_FILE, info)

    @property
    def stratified(self) -> Path:
        return _out(self.dir / "stratified")

    @property
    def processed(self) -> Path:
        return _out(self.dir / "processed")

    @property
    def masks(self) -> Path:
        return _out(self.dir / "masks")

    @property
    def binn_models(self) -> Path:
        return _out(self.dir / "models" / "binn")

    @property
    def binn_results(self) -> Path:
        return _out(self.dir / "results" / "binn")

    @property
    def svm_results(self) -> Path:
        return _out(self.dir / "results" / "svm")

    @property
    def shap_results(self) -> Path:
        return _out(self.dir / "results" / "shap")

    @property
    def figures(self) -> Path:
        return _out(self.dir / "figures")

    def summary(self) -> str:
        """One line: id, who, commit, state, note."""
        info = self.info
        git = (info.get("created") or {}).get("git") or {}
        commit = (git.get("commit") or "")[:8] or "no-git"
        if git.get("dirty"):
            commit += "+changes"
        state = "finished" if info.get("finished") else "UNFINISHED"
        steps = ",".join(s["step"] for s in info.get("steps", []))
        note = info.get("note") or ""
        return (f"{self.variant}/{self.params}/{self.run_id}  {state:<10} {commit:<16} "
                f"{git.get('branch', ''):<20} {steps:<24} {note}").rstrip()

    def __str__(self) -> str:
        d = self.dir
        rows = [("run", d), ("run.json", d / RUN_FILE), ("stratified", d / "stratified"),
                ("processed", d / "processed"), ("masks", d / "masks"),
                ("binn_models", d / "models" / "binn"), ("binn_results", d / "results" / "binn"),
                ("svm_results", d / "results" / "svm"), ("shap_results", d / "results" / "shap"),
                ("figures", d / "figures")]
        return _table(f"Run({self.variant!r}, {self.params!r}, {self.run_id!r})", rows)


def _table(title: str, rows: list[tuple[str, Path]]) -> str:
    width = max(len(name) for name, _ in rows)
    lines = [title]
    for name, path in rows:
        mark = " " if path.exists() else "x"
        lines.append(f"  [{mark}] {name:<{width}}  {path}")
    lines.append("  ([x] = does not exist yet)")
    return "\n".join(lines)
