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
        runs/<variant>/<params>/<run_id>/       one preprocessing run
          run.json                       who/when/which commit, settings, note, later steps
          provenance/                    uncommitted code changes (git diff) per step
          stratified/                    AD+NCI / MCIP split, train/test subject lists
          processed/                     final preprocessed data
          masks/                         BINN mask matrices
          figures/                       e.g. UMAPs
          trainings/<training_id>/       one model training (BINN, SVM) on this run's data
            training.json                who/when/which commit, settings, note, results
            provenance/
            models/                      weights, hyperparameters, history
            results/                     test results, reports, plots
            shap/                        SHAP values computed for this model
            figures/

``variant`` is the preprocessing pipeline (full_pipeline, danish, hvg_non_pseudo,
pseudo_non_hvg, ...) and ``params`` the settings string, e.g. "mg_200_mc_200_mhvg1000".
``run_id`` and ``training_id`` are "<YYMMDD_HHMMSS>_<user>": a new one every time
preprocessing or training starts, so nothing is ever overwritten, even when two
people run the same settings at the same time. A training can also get a label,
"<YYMMDD_HHMMSS>_<user>_<label>", to make it easier to find.

Typical use::

    # preprocessing: start a new run
    run = project.new_run("full_pipeline", "mg_200_mc_200_mhvg1000", settings={...}, note="...")
    ...write to run.processed...
    run.finish()

    # steps on a run: use the latest finished run (or pass run_id=... to pick one)
    run = project.find_run("full_pipeline", "mg_200_mc_200_mhvg1000")
    run.log_step("masks", note="...", n_layers=4)
    ...write to run.masks...

    # training: a new training folder on that run
    training = run.new_training("binn", settings={...}, note="...", label="lr1e-3")
    ...write to training.models / training.results...
    training.log_step("result", cell_type="exc1", test_auc=0.71)
    training.finish()

    # record errors: anything raised in the block is saved under "failures"
    # (error, traceback, code version) and then raised again
    with training.recording():
        ...train...

    # start a new training, or continue an unfinished one with the same settings:
    # resume=None starts a new one, resume="<training_id>" continues that one
    training = run.start_training("binn", resume=None, settings={...}, note="...")
    done = training.results_by("cell_type")   # cell type -> its logged result

    # steps on a training, e.g. SHAP: the latest finished BINN training (or pass its id)
    training = run.find_training("binn")
    training.log_step("shap", note="...")

    # a note added afterwards (also: python -m bbtx --run ... --note "...")
    training.add_note("diverged after epoch 200, don't use")

Input folders (raw, metadata, reactome) are never created automatically.
Output folders are created the first time you access them. To see what exists::

    python -m bbtx --location simulated
"""

from __future__ import annotations

import json
import os
import re
import sys
import traceback
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

from bbtx import provenance
from bbtx.locations import current_user, resolve_root

DEFAULT_DATASET = "rosmap"
DEFAULT_PARAMS = "default"  # for variants without settings, e.g. danish
RUN_FILE = "run.json"
TRAINING_FILE = "training.json"
MAX_TRACEBACK_CHARS = 20_000  # keep run.json / training.json small
# settings that may differ when a training is resumed (Run.start_training)
RESUME_IGNORED_SETTINGS = frozenset({"started_as"})


def _out(path: Path) -> Path:
    """Output folder: create it on first access."""
    path.mkdir(parents=True, exist_ok=True)
    return path


def _write_json(path: Path, data: dict) -> None:
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")
    os.replace(tmp, path)  # atomic: readers never see a half-written file


def _as_recorded(value):
    """``value`` as it reads back from a JSON record: tuples become lists, numpy
    numbers and other objects are compared via what ``_write_json`` stores."""
    return json.loads(json.dumps(value, default=str))


def _settings_diff(recorded: dict, new: dict) -> dict[str, tuple]:
    """Settings that differ, as ``{key: (recorded, new)}``; missing values are None."""
    new = _as_recorded(new)
    keys = (recorded.keys() | new.keys()) - RESUME_IGNORED_SETTINGS
    return {k: (recorded.get(k), new.get(k)) for k in sorted(keys)
            if recorded.get(k) != new.get(k)}


def _stamp() -> str:
    return provenance.now().strftime("%y%m%d_%H%M%S")


def _clean_label(label: str | None) -> str:
    """A label made safe for a folder name: letters, digits, ``_`` and ``-``; any other
    characters (spaces, dots, slashes...) become ``-``. "lr 1e-3/drop.5" -> "lr-1e-3-drop-5"."""
    return re.sub(r"[^A-Za-z0-9_-]+", "-", label or "").strip("-_")


def _new_folder(base: Path, label: str | None = None) -> str:
    """Create ``base/<YYMMDD_HHMMSS>_<user>[_<label>]`` and return its name. The folder is
    created exclusively, so two processes starting in the same second get different ids."""
    user = re.sub(r"[^A-Za-z0-9_-]", "", current_user()) or "user"
    label = _clean_label(label)
    stamp = _stamp()
    base.mkdir(parents=True, exist_ok=True)
    for n in range(100):
        name = f"{stamp}_{user}" + (f"_{label}" if label else "") + (f"_{n}" if n else "")
        try:
            (base / name).mkdir()
            return name
        except FileExistsError:
            continue
    raise RuntimeError(f"could not create a new folder in {base}")


def _context(folder: Path, label: str) -> dict:
    """When, who, which code - plus the uncommitted changes, saved in ``folder/provenance``."""
    ctx = provenance.context()
    diff = provenance.save_uncommitted_diff(folder / "provenance" / f"{_stamp()}_{label}.diff")
    return {**ctx, "uncommitted_diff": diff and diff.name}


class _Record:
    """A folder with a JSON record (``run.json``, ``training.json``): steps, notes, finished."""

    JSON_NAME: ClassVar[str]

    @property
    def dir(self) -> Path:
        raise NotImplementedError

    @property
    def info(self) -> dict:
        """Contents of the JSON record."""
        f = self.dir / self.JSON_NAME
        return json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}

    def _save(self, info: dict) -> None:
        _write_json(self.dir / self.JSON_NAME, info)

    @property
    def finished(self) -> bool:
        return bool(self.info.get("finished"))

    def log_step(self, step: str, *, note: str | None = None, **details) -> None:
        """Record that a step (e.g. "masks", "shap") ran: when, by whom, with which commit
        and uncommitted changes, an optional ``note``, plus any ``details``."""
        entry = {"step": step, "note": note or None, **_context(self.dir, step),
                 "details": details}
        info = self.info
        info.setdefault("steps", []).append(entry)
        self._save(info)

    def add_note(self, text: str, step: int | None = None) -> None:
        """Add a dated note afterwards, e.g. "diverged, don't use". ``step`` is the
        step's number as ``python -m bbtx`` shows it (1 = first); None = the whole record."""
        entry = {"time": provenance.now().isoformat(timespec="seconds"),
                 "user": current_user(), "text": text}
        info = self.info
        if step is None:
            info.setdefault("notes", []).append(entry)
        else:
            steps = info.get("steps", [])
            if not 1 <= step <= len(steps):
                raise IndexError(f"step {step} does not exist; there are {len(steps)} steps")
            steps[step - 1].setdefault("notes", []).append(entry)
        self._save(info)

    def finish(self) -> None:
        """Mark as complete; ``find_run`` / ``find_training`` only pick finished ones.

        Failures recorded earlier (``fail``, ``recording``) are kept as history."""
        info = self.info
        info["finished"] = provenance.now().isoformat(timespec="seconds")
        self._save(info)

    @property
    def failures(self) -> list[dict]:
        """Errors recorded by ``fail`` / ``recording``, oldest first."""
        return self.info.get("failures") or []

    def fail(self, exc: BaseException, *, note: str | None = None) -> None:
        """Record that the work stopped with ``exc``: when, by whom, with which code,
        the error and its traceback. Added to the ``failures`` list, so a record that is
        resumed and fails again keeps every failure. Does not change ``finished``."""
        tb = "".join(traceback.format_exception(exc))
        if len(tb) > MAX_TRACEBACK_CHARS:
            tb = "[... start truncated by bbtx ...]\n" + tb[-MAX_TRACEBACK_CHARS:]
        error = type(exc).__name__ + (f": {exc}" if str(exc) else "")
        entry = {"error": error, "note": note or None,
                 **_context(self.dir, "failed"), "traceback": tb}
        info = self.info
        info.setdefault("failures", []).append(entry)
        self._save(info)

    @contextmanager
    def recording(self, note: str | None = None) -> Generator[_Record, None, None]:
        """Record any error raised inside the block with ``fail``, then re-raise it::

            with training.recording():
                ...train...
            training.finish()

        Also records the notebook's stop button (KeyboardInterrupt). Cannot see the
        process being killed (out of memory, killed job, crash): those records just stay
        unfinished. Does not call ``finish`` itself."""
        try:
            yield self
        except BaseException as exc:
            try:
                self.fail(exc, note=note)
            except Exception as record_error:  # never hide the original error
                print(f"bbtx: could not record the failure in {self.dir}: {record_error!r}",
                      file=sys.stderr)
            raise

    def _summary_fields(self) -> tuple[str, str, str, str, str]:
        info = self.info
        git = (info.get("created") or {}).get("git") or {}
        commit = (git.get("commit") or "")[:8] or "no-git"
        if git.get("dirty"):
            commit += "+changes"
        if info.get("finished"):
            state = "finished"
        elif info.get("failures"):
            state = "FAILED"
        else:
            state = "UNFINISHED"
        steps = ",".join(s["step"] for s in info.get("steps", []))
        return state, commit, git.get("branch", ""), steps, info.get("note") or ""


def _sort_key(rec: _Record, name: str) -> tuple[str, str]:
    return ((rec.info.get("created") or {}).get("time") or "", name)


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
        run_id = _new_folder(self.dir / "runs" / variant / params)
        run = Run(self, variant, params, run_id)
        run._save({
            "run_id": run_id,
            "dataset": self.dataset,
            "variant": variant,
            "params": params,
            "note": note or None,
            "settings": settings or {},
            "created": _context(run.dir, "create"),
            "finished": None,
            "steps": [],
            "notes": [],
        })
        return run

    def runs(self, variant: str | None = None, params: str | None = None) -> list[Run]:
        """All runs (optionally of one variant / params), oldest first."""
        base = self.dir / "runs"
        found = [Run(self, f.parent.parent.parent.name, f.parent.parent.name, f.parent.name)
                 for f in base.glob(f"{variant or '*'}/{params or '*'}/*/{RUN_FILE}")]
        return sorted(found, key=lambda r: _sort_key(r, r.run_id))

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
        finished = [r for r in candidates if r.finished]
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
class Run(_Record):
    """Everything one preprocessing run produces, plus the steps and trainings that use it.

    Get one from ``Project.new_run`` (preprocessing) or ``Project.find_run`` (later steps).
    """

    JSON_NAME: ClassVar[str] = RUN_FILE

    project: Project
    variant: str
    params: str
    run_id: str

    @property
    def dir(self) -> Path:
        return self.project.dir / "runs" / self.variant / self.params / self.run_id

    # --- trainings --------------------------------------------------------------
    def new_training(self, model: str, *, settings: dict | None = None,
                     note: str | None = None, label: str | None = None) -> Training:
        """Start a new training on this run's data: a fresh, timestamped folder plus
        ``training.json``. ``model``: e.g. "binn" or "svm". ``settings``: epochs,
        learning rate, cell types... ``note``: what is different about this training.
        ``label``: a short tag added to the folder name to find it easily, e.g.
        "lr1e-3" gives ``<YYMMDD_HHMMSS>_<user>_lr1e-3``. Characters other than letters,
        digits, ``_`` and ``-`` become ``-``."""
        training_id = _new_folder(self.dir / "trainings", label)
        training = Training(self, training_id)
        training._save({
            "training_id": training_id,
            "model": model,
            "label": _clean_label(label) or None,
            "run": f"{self.variant}/{self.params}/{self.run_id}",
            "note": note or None,
            "settings": settings or {},
            "created": _context(training.dir, "create"),
            "finished": None,
            "steps": [],
            "notes": [],
        })
        return training

    def start_training(self, model: str, *, resume: str | None = None,
                       settings: dict | None = None, note: str | None = None,
                       label: str | None = None) -> Training:
        """Start a new training, or continue an unfinished one, with the same call.

        ``resume=None``: a new training, exactly like ``new_training``.
        ``resume="<training_id>"``: that training, after checking that it is a
        ``model`` training, not finished yet, and that ``settings`` are the ones it
        was started with (keys in ``RESUME_IGNORED_SETTINGS``, such as the
        ``started_as`` time stamp, are not compared). A mismatch raises
        ``ValueError`` listing the differences, so a training never mixes cell types
        trained with different settings. The resume is logged as a "resumed" step
        with ``note``; ``label`` only applies to new trainings.

        Use ``training.settings`` afterwards (e.g. ``started_as``) rather than the
        notebook's own values, and ``training.results_by(...)`` to skip what is done.
        """
        if resume is None:
            return self.new_training(model, settings=settings, note=note, label=label)
        training = self.find_training(training_id=resume)
        if training.model != model:
            raise ValueError(f"training {resume} is a {training.model!r} training, "
                             f"not {model!r}")
        if training.finished:
            raise ValueError(f"training {resume} is already finished "
                             f"({training.info['finished']}); start a new one with "
                             f"resume=None instead")
        diff = _settings_diff(training.settings, settings or {})
        if diff:
            lines = "\n".join(f"  {k}: recorded {old!r}, now {new!r}"
                              for k, (old, new) in diff.items())
            raise ValueError(
                f"settings differ from those training {resume} was started with:\n"
                f"{lines}\nUse the recorded settings to resume it, or start a new "
                f"training with resume=None.")
        training.log_step("resumed", note=note,
                          done=sorted(training.results_by()))
        return training

    def trainings(self, model: str | None = None) -> list[Training]:
        """All trainings on this run (optionally of one model), oldest first."""
        found = [Training(self, f.parent.name)
                 for f in (self.dir / "trainings").glob(f"*/{TRAINING_FILE}")]
        if model:
            found = [t for t in found if t.model == model]
        return sorted(found, key=lambda t: _sort_key(t, t.training_id))

    def find_training(self, model: str | None = "binn", training_id: str | None = None, *,
                      finished_only: bool = True) -> Training:
        """A specific training (``training_id``), or else the latest finished one of
        ``model`` (None = any model)."""
        if training_id:
            training = Training(self, training_id)
            if not (training.dir / TRAINING_FILE).exists():
                raise FileNotFoundError(f"No training {training_id!r} in {training.dir.parent}")
            return training
        candidates = self.trainings(model)
        finished = [t for t in candidates if t.finished]
        if finished_only and finished:
            return finished[-1]
        if not finished_only and candidates:
            return candidates[-1]
        unfinished = ", ".join(t.training_id for t in candidates) or "none"
        raise FileNotFoundError(
            f"No finished {model or ''} training in {self.dir / 'trainings'} "
            f"(unfinished: {unfinished}). Call training.finish() at the end of the "
            f"training, or pass training_id=... explicitly."
        )

    # --- outputs ------------------------------------------------------------------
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
    def figures(self) -> Path:
        return _out(self.dir / "figures")

    def summary(self) -> str:
        """One line: id, state, commit, branch, steps, number of trainings, note."""
        state, commit, branch, steps, note = self._summary_fields()
        n = len(self.trainings())
        trainings = f"{n} training{'s' * (n != 1)}" if n else ""
        return (f"{self.variant}/{self.params}/{self.run_id}  {state:<10} {commit:<16} "
                f"{branch:<20} {steps:<20} {trainings:<12} {note}").rstrip()

    def __str__(self) -> str:
        d = self.dir
        rows = [("run", d), ("run.json", d / RUN_FILE), ("stratified", d / "stratified"),
                ("processed", d / "processed"), ("masks", d / "masks"),
                ("figures", d / "figures"), ("trainings", d / "trainings")]
        return _table(f"Run({self.variant!r}, {self.params!r}, {self.run_id!r})", rows)


@dataclass(frozen=True)
class Training(_Record):
    """One model training on a run's data, and the steps that use it (e.g. SHAP).

    Get one from ``Run.new_training`` (training) or ``Run.find_training`` (later steps).
    """

    JSON_NAME: ClassVar[str] = TRAINING_FILE

    run: Run
    training_id: str

    @property
    def dir(self) -> Path:
        return self.run.dir / "trainings" / self.training_id

    @property
    def model(self) -> str:
        return self.info.get("model", "")

    @property
    def settings(self) -> dict:
        """The settings recorded when the training was started."""
        return self.info.get("settings") or {}

    def results_by(self, key: str = "cell_type", step: str = "result") -> dict[str, dict]:
        """Logged results, by ``key``: ``{"Mic_combined": {"test_auc": 0.71, ...}}``.

        Takes every step whose name ends with ``step`` (so "result" also matches
        e.g. "binn_nested_CV_result") and has ``key`` in its details. If a value was
        logged twice, the latest wins. ``key`` itself is left out of each result."""
        found = {}
        for s in self.info.get("steps", []):
            details = s.get("details") or {}
            if s.get("step", "").endswith(step) and key in details:
                found[details[key]] = {k: v for k, v in details.items() if k != key}
        return found

    @property
    def models(self) -> Path:
        return _out(self.dir / "models")

    @property
    def results(self) -> Path:
        return _out(self.dir / "results")

    @property
    def shap(self) -> Path:
        return _out(self.dir / "shap")

    @property
    def figures(self) -> Path:
        return _out(self.dir / "figures")

    def summary(self) -> str:
        """One line: id, model, state, commit, branch, steps, note."""
        state, commit, branch, steps, note = self._summary_fields()
        return (f"{self.training_id}  {self.model:<5} {state:<10} {commit:<16} "
                f"{branch:<20} {steps:<20} {note}").rstrip()

    def __str__(self) -> str:
        d = self.dir
        rows = [("training", d), ("training.json", d / TRAINING_FILE), ("models", d / "models"),
                ("results", d / "results"), ("shap", d / "shap"), ("figures", d / "figures")]
        return _table(f"Training({self.training_id!r}, model={self.model!r}) "
                      f"on {self.run.variant}/{self.run.params}/{self.run.run_id}", rows)


def _table(title: str, rows: list[tuple[str, Path]]) -> str:
    width = max(len(name) for name, _ in rows)
    lines = [title]
    for name, path in rows:
        mark = " " if path.exists() else "x"
        lines.append(f"  [{mark}] {name:<{width}}  {path}")
    lines.append("  ([x] = does not exist yet)")
    return "\n".join(lines)
