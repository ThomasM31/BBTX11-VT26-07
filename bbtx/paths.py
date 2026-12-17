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
            masks/ processed/            only for trainings that pick their own genes
                                         (HVG selection inside CV); else the run's are used
            generalization/<dataset>/<evaluation_id>/   this model tested on another cohort
              evaluation.json            which data run, who/when/which commit, results
              provenance/
              results/ figures/ shap/

``variant`` is the preprocessing pipeline (full_pipeline, danish, hvg_non_pseudo,
pseudo_non_hvg, ...) and ``params`` the settings string, e.g. "mg_200_mc_200_mhvg1000".
``run_id`` and ``training_id`` are "<YYMMDD_HHMMSS>_<user>": a new one every time
preprocessing or training starts, so nothing is ever overwritten, even when two
people run the same settings at the same time. A run or training can also get a label,
"<YYMMDD_HHMMSS>_<user>_<label>", to make it easier to find. Give it when starting the run
or training: renaming the folder afterwards breaks records that name it.

Typical use::

    # preprocessing: start a new run
    run = project.new_run("full_pipeline", "mg_200_mc_200_mhvg1000", settings={...}, note="...",
                          label="mito10")   # optional, added to the folder name
    ...write to run.processed...
    run.finish()

    # steps on a run: use the latest finished run (or pass run_id=... to pick one;
    # the id alone is enough, wherever the run is)
    run = project.find_run("full_pipeline", "mg_200_mc_200_mhvg1000")
    run = project.find_run(run_id="<run_id>")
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

    # or without naming the run: by its id alone, or the latest finished BINN on any run
    training = project.find_training("binn", "<training_id>")
    run = training.run

    # a training's inputs, wherever they are (its own folder, else its run's)
    training.mask_files("Mic_combined")              # layer 0, 1, ... in order
    training.processed_file("Mic_combined", "train")
    training.model_file("Mic_combined")              # <started_as>_final_model_<data_info>.pt
    training.scaler_file("Mic_combined")             # gene, mean, scale of its training data

    # generalisability: preprocess another cohort for a training's genes, then test it.
    # based_on=training; runs based on the training's run also count for it.
    # Named after the ROSMAP run: generalize_full_pipeline, generalize_pseudo_non_hvg, ...
    rosmap_run = training.run
    gen_run = project.with_dataset("gse157827").new_run(
        f"generalize_{rosmap_run.variant}", rosmap_run.params, based_on=training, settings={...})
    gen_run = project.with_dataset("gse157827").find_run(
        f"generalize_{rosmap_run.variant}", rosmap_run.params, based_on=training)   # later steps
    evaluation = training.new_evaluation(gen_run, settings={...}, note="...")
    ...write to evaluation.results...
    evaluation.log_step("result", cell_type="all_cells_combined", auc=0.64)
    evaluation.finish()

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
EVALUATION_FILE = "evaluation.json"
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
    def settings(self) -> dict:
        """The settings recorded when the record was created."""
        return self.info.get("settings") or {}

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


def _run_ref(run: Run) -> dict:
    """How a run is named in another record: ``{"dataset": ..., "run": "variant/params/id"}``."""
    return {"dataset": run.project.dataset,
            "run": f"{run.variant}/{run.params}/{run.run_id}"}


def _ref(rec: Run | Training) -> dict:
    """A run as ``_run_ref``; a training as its run's ref plus ``"training": <id>``."""
    if isinstance(rec, Training):
        return {**_run_ref(rec.run), "training": rec.training_id}
    return _run_ref(rec)


def _ref_text(ref: dict | None) -> str:
    if not ref:
        return "nothing"
    return f"{ref['dataset']}/{ref['run']}" + (f" training {ref['training']}"
                                               if ref.get("training") else "")


def _made_for(ref: dict | None, target: Run | Training) -> bool:
    """Whether a record ``based_on`` ``ref`` fits ``target``. A run fits only records
    based on that run. A training fits records based on it, and also records based on
    its run (inputs shared by every training on that run)."""
    if ref is None:
        return False
    if isinstance(target, Training):
        return ref in (_ref(target), _run_ref(target.run))
    return ref == _run_ref(target)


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

    def run_from_ref(self, ref: dict) -> Run:
        """The run a record points to, e.g. ``run.info["based_on"]`` (same data root)."""
        variant, params, run_id = ref["run"].split("/")
        return self.with_dataset(ref["dataset"]).find_run(variant, params, run_id)

    def record_from_ref(self, ref: dict) -> Run | Training:
        """Like ``run_from_ref``, but the training if ``ref`` names one."""
        run = self.run_from_ref(ref)
        return run.find_training(None, ref["training"]) if ref.get("training") else run

    # --- runs -----------------------------------------------------------------
    def new_run(self, variant: str, params: str = DEFAULT_PARAMS, *,
                settings: dict | None = None, note: str | None = None,
                based_on: Run | Training | None = None, label: str | None = None) -> Run:
        """Start a new run: a fresh, timestamped folder plus ``run.json``.

        ``settings``: the values used (thresholds, seeds...). ``note``: free text,
        e.g. "mito threshold on raw counts". The date, user, git commit/branch and
        any uncommitted code changes are recorded automatically.
        ``based_on``: a run or training, usually of another dataset, that this run takes
        its genes (or other inputs) from, e.g. the ROSMAP training whose BINN a
        generalisability cohort is preprocessed for. Use the training when its genes
        are its own (HVG selection inside CV), the run when they are shared by every
        training on it. Recorded in ``run.json``; see ``Run.based_on``.
        ``label``: a short tag added to the folder name to find it easily, e.g.
        "mito10" gives ``<YYMMDD_HHMMSS>_<user>_mito10`` (cleaned as in ``new_training``).
        Set it here rather than renaming the folder later: other records (cohort runs'
        ``based_on``, evaluations) name the run by its folder.
        """
        params = params or DEFAULT_PARAMS
        run_id = _new_folder(self.dir / "runs" / variant / params, label)
        run = Run(self, variant, params, run_id)
        run._save({
            "run_id": run_id,
            "dataset": self.dataset,
            "variant": variant,
            "params": params,
            "label": _clean_label(label) or None,
            "based_on": _ref(based_on) if based_on else None,
            "note": note or None,
            "settings": settings or {},
            "created": _context(run.dir, "create"),
            "finished": None,
            "steps": [],
            "notes": [],
        })
        return run

    def runs(self, variant: str | None = None, params: str | None = None, *,
             based_on: Run | Training | None = None) -> list[Run]:
        """All runs (optionally of one variant / params, or only those made for
        ``based_on``: see ``new_run``; for a training, runs based on its run also
        count), oldest first."""
        base = self.dir / "runs"
        found = [Run(self, f.parent.parent.parent.name, f.parent.parent.name, f.parent.name)
                 for f in base.glob(f"{variant or '*'}/{params or '*'}/*/{RUN_FILE}")]
        if based_on is not None:
            found = [r for r in found if _made_for(r.info.get("based_on"), based_on)]
        return sorted(found, key=lambda r: _sort_key(r, r.run_id))

    def find_run(self, variant: str | None = None, params: str | None = None,
                 run_id: str | None = None, *, finished_only: bool = True,
                 based_on: Run | Training | None = None) -> Run:
        """A specific run (``run_id``), or else the latest finished one of ``variant`` /
        ``params`` (None = any). With ``based_on``, only runs made for it count (also
        checked for ``run_id``).

        A ``run_id`` alone is enough: run ids are unique within a dataset, so the run is
        found wherever it is. ``variant``, if given, is then checked (a pipeline that
        needs e.g. a pseudo_non_hvg run refuses another kind); ``params`` is not, as it
        only narrows down which run is the latest."""
        if run_id:
            matches = [r for r in self.runs() if r.run_id == run_id]
            if not matches:
                raise FileNotFoundError(f"No run {run_id!r} in {self.dir / 'runs'}")
            if len(matches) > 1:
                where = ", ".join(f"{r.variant}/{r.params}" for r in matches)
                raise ValueError(f"run {run_id!r} exists in several places ({where}); "
                                 f"rename one of them")
            run = matches[0]
            if variant and run.variant != variant:
                raise ValueError(f"run {run_id} is a {run.variant} run "
                                 f"({run.variant}/{run.params}), not {variant}")
            if based_on is not None and not _made_for(run.info.get("based_on"), based_on):
                raise ValueError(f"run {run_id} is based on "
                                 f"{_ref_text(run.info.get('based_on'))}, "
                                 f"not on {_ref_text(_ref(based_on))}")
            return run
        candidates = self.runs(variant, params, based_on=based_on)
        finished = [r for r in candidates if r.finished]
        if finished_only and finished:
            return finished[-1]
        if not finished_only and candidates:
            return candidates[-1]
        unfinished = ", ".join(r.run_id for r in candidates) or "none"
        made_for = f" based on {_ref_text(_ref(based_on))}" if based_on is not None else ""
        raise FileNotFoundError(
            f"No finished {variant or '*'}/{params or '*'} run{made_for} in {self.dir / 'runs'} "
            f"(unfinished: {unfinished}). Run the preprocessing first, call run.finish() "
            f"at its end, or pass run_id=... explicitly."
        )

    # --- trainings, across all runs ------------------------------------------
    def trainings(self, model: str | None = None) -> list[Training]:
        """All trainings on any run of this dataset (optionally of one model), oldest first."""
        found = [t for run in self.runs() for t in run.trainings(model)]
        return sorted(found, key=lambda t: _sort_key(t, t.training_id))

    def find_training(self, model: str | None = "binn", training_id: str | None = None, *,
                      finished_only: bool = True) -> Training:
        """A training found by its id alone, whatever run it is on, or else the latest
        finished ``model`` training on any run (None = any model). Saves giving the
        variant / params / run id: training ids are unique within a dataset."""
        candidates = self.trainings(None if training_id else model)
        if training_id:
            matches = [t for t in candidates if t.training_id == training_id]
            if not matches:
                raise FileNotFoundError(f"No training {training_id!r} on any run in "
                                        f"{self.dir / 'runs'}")
            if len(matches) > 1:
                where = ", ".join(f"{t.run.variant}/{t.run.params}/{t.run.run_id}"
                                  for t in matches)
                raise ValueError(f"training {training_id!r} exists on several runs ({where}); "
                                 f"use find_run(...).find_training(...) to pick one")
            return matches[0]
        finished = [t for t in candidates if t.finished]
        if finished_only and finished:
            return finished[-1]
        if not finished_only and candidates:
            return candidates[-1]
        unfinished = ", ".join(t.training_id for t in candidates) or "none"
        raise FileNotFoundError(
            f"No finished {model or ''} training on any run in {self.dir / 'runs'} "
            f"(unfinished: {unfinished}). Call training.finish() at the end of the "
            f"training, or pass training_id=... explicitly."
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

    @property
    def based_on(self) -> Run | Training | None:
        """The run or training this one was made for (``new_run(..., based_on=...)``)."""
        ref = self.info.get("based_on")
        return self.project.record_from_ref(ref) if ref else None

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
        ref = self.info.get("based_on")
        title = f"Run({self.variant!r}, {self.params!r}, {self.run_id!r})"
        if ref:
            title += f" based on {_ref_text(ref)}"
        return _table(title, rows)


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

    # --- this training's inputs ------------------------------------------------------
    # Trainings that pick their own genes (HVG selection inside CV) save their masks and
    # data in their own masks/ and processed/; the others use their run's. The methods
    # below look in the training first, then in the run, so callers need not know.

    @property
    def masks(self) -> Path:
        """Output folder for masks made by the training itself."""
        return _out(self.dir / "masks")

    @property
    def processed(self) -> Path:
        """Output folder for data preprocessed by the training itself."""
        return _out(self.dir / "processed")

    def mask_files(self, cell_type: str) -> list[Path]:
        """The cell type's mask files, layer 0 first: the training's own if it has
        them, else its run's."""
        pattern = f"{cell_type}_train_preprocessed_layer_*_mask.csv"
        for folder in (self.dir / "masks", self.run.dir / "masks"):
            files = list(folder.glob(pattern))
            if files:
                return sorted(files, key=lambda f: int(
                    f.name[len(cell_type) + len("_train_preprocessed_layer_"):].split("_")[0]))
        raise FileNotFoundError(f"No {pattern} in {self.dir / 'masks'} or {self.run.dir / 'masks'}")

    def processed_file(self, cell_type: str, split: str = "train") -> Path:
        """``<cell_type>_<split>_preprocessed.h5ad``: the training's own if it has one,
        else its run's. The training's own are already per patient and aligned to the
        masks; the run's are not."""
        name = f"{cell_type}_{split}_preprocessed.h5ad"
        own = self.dir / "processed" / name
        return own if own.exists() else self.run.dir / "processed" / name

    @property
    def selects_genes(self) -> bool:
        """True for trainings that choose their own genes (HVG selection inside CV)."""
        return self.settings.get("n_hvgs") is not None

    def data_info(self, cell_type: str) -> str:
        """The part of the training's file names after the time stamp:
        ``<cell_type>_<params>``, plus ``_<n>HVGSfromCV`` for HVG selection inside CV."""
        info = f"{cell_type}_{self.run.params}"
        return info + (f"_{self.settings['n_hvgs']}HVGSfromCV" if self.selects_genes else "")

    def model_file(self, cell_type: str, kind: str = "final") -> Path:
        """``models/<started_as>_<kind>_model_<data_info>.pt`` (kind: "final" or "best")."""
        return self.models / f"{self.settings['started_as']}_{kind}_model_{self.data_info(cell_type)}.pt"

    def hvgs_file(self, cell_type: str) -> Path:
        """The genes a gene-selecting training chose: ``models/<started_as>_hvgs_<data_info>.csv``."""
        return self.models / f"{self.settings['started_as']}_hvgs_{self.data_info(cell_type)}.csv"

    def artifacts_file(self, cell_type: str) -> Path:
        """What a gene-selecting training fit on its data (HVGs, scaler, ...):
        ``models/<started_as>_artifacts_<data_info>.joblib``."""
        return self.models / f"{self.settings['started_as']}_artifacts_{self.data_info(cell_type)}.joblib"

    def scaler_file(self, cell_type: str) -> Path:
        """The mean and scale per gene that standardized the model's training data
        (``gene, mean, scale``): for gene-selecting trainings their own
        ``models/<started_as>_scaler_<data_info>.csv``, else the run's
        ``processed/<cell_type>_scaler.csv``. Older trainings and runs have none:
        ``preprocess.training_scaler`` then rebuilds it."""
        if self.selects_genes:
            return self.models / f"{self.settings['started_as']}_scaler_{self.data_info(cell_type)}.csv"
        return self.run.dir / "processed" / f"{cell_type}_scaler.csv"

    @property
    def generalization(self) -> Path:
        """Holds one folder per dataset, with this model's evaluations on it."""
        return self.dir / "generalization"

    # --- evaluations on other datasets ---------------------------------------------
    def new_evaluation(self, data_run: Run, *, settings: dict | None = None,
                       note: str | None = None, label: str | None = None) -> Evaluation:
        """Start testing this model on ``data_run``, a run of another dataset (normally
        made with ``new_run(..., based_on=<this training or its run>)``): a fresh,
        timestamped folder ``generalization/<dataset>/<evaluation_id>/`` plus
        ``evaluation.json``. Also logged as an "evaluation" step on this training and on
        ``data_run``."""
        ref = _run_ref(data_run)
        made_for = data_run.info.get("based_on")
        if made_for is not None and not _made_for(made_for, self):
            raise ValueError(
                f"{ref['dataset']}/{ref['run']} was preprocessed for {_ref_text(made_for)}, "
                f"not for this training or its run: its genes would not match the model")
        evaluation_id = _new_folder(self.generalization / data_run.project.dataset, label)
        evaluation = Evaluation(self, data_run.project.dataset, evaluation_id)
        evaluation._save({
            "evaluation_id": evaluation_id,
            "model": self.model,
            "label": _clean_label(label) or None,
            "training": {**_run_ref(self.run), "training_id": self.training_id},
            "data_run": ref,
            "note": note or None,
            "settings": settings or {},
            "created": _context(evaluation.dir, "create"),
            "finished": None,
            "steps": [],
            "notes": [],
        })
        self.log_step("evaluation", note=note, dataset=ref["dataset"],
                      evaluation_id=evaluation_id, data_run=ref["run"])
        data_run.log_step("evaluation", note=note, training=f"{_run_ref(self.run)['dataset']}/"
                          f"{_run_ref(self.run)['run']}/{self.training_id}",
                          evaluation_id=evaluation_id)
        return evaluation

    def evaluations(self, dataset: str | None = None) -> list[Evaluation]:
        """All evaluations of this model (optionally on one dataset), oldest first."""
        found = [Evaluation(self, f.parent.parent.name, f.parent.name)
                 for f in self.generalization.glob(f"{dataset or '*'}/*/{EVALUATION_FILE}")]
        return sorted(found, key=lambda e: _sort_key(e, e.evaluation_id))

    def find_evaluation(self, dataset: str | None = None, evaluation_id: str | None = None,
                        *, finished_only: bool = True) -> Evaluation:
        """A specific evaluation (``evaluation_id``, on any dataset unless one is given),
        or else the latest finished one on ``dataset``."""
        if evaluation_id:
            found = [e for e in self.evaluations(dataset) if e.evaluation_id == evaluation_id]
            if not found:
                raise FileNotFoundError(f"No evaluation {evaluation_id!r} in {self.generalization}")
            return found[0]
        candidates = self.evaluations(dataset)
        finished = [e for e in candidates if e.finished]
        if finished_only and finished:
            return finished[-1]
        if not finished_only and candidates:
            return candidates[-1]
        unfinished = ", ".join(e.evaluation_id for e in candidates) or "none"
        raise FileNotFoundError(
            f"No finished evaluation in {self.generalization / (dataset or '')} "
            f"(unfinished: {unfinished}). Call evaluation.finish() at its end, or pass "
            f"evaluation_id=... explicitly.")

    def summary(self) -> str:
        """One line: id, model, state, commit, branch, steps, note."""
        state, commit, branch, steps, note = self._summary_fields()
        return (f"{self.training_id}  {self.model:<5} {state:<10} {commit:<16} "
                f"{branch:<20} {steps:<20} {note}").rstrip()

    def __str__(self) -> str:
        d = self.dir
        rows = [("training", d), ("training.json", d / TRAINING_FILE), ("models", d / "models"),
                ("results", d / "results"), ("shap", d / "shap"), ("figures", d / "figures"),
                ("masks", d / "masks"), ("processed", d / "processed"),
                ("generalization", d / "generalization")]
        return _table(f"Training({self.training_id!r}, model={self.model!r}) "
                      f"on {self.run.variant}/{self.run.params}/{self.run.run_id}", rows)


@dataclass(frozen=True)
class Evaluation(_Record):
    """A trained model tested on another dataset's run (generalisability).

    Lives inside the training it tests: ``<training>/generalization/<dataset>/<id>/``,
    so its results sit next to the model's own test results. ``data_run`` is the run
    of the other dataset whose data it was tested on.

    Get one from ``Training.new_evaluation`` or ``Training.find_evaluation``.
    """

    JSON_NAME: ClassVar[str] = EVALUATION_FILE

    training: Training
    dataset: str
    evaluation_id: str

    @property
    def dir(self) -> Path:
        return self.training.generalization / self.dataset / self.evaluation_id

    @property
    def data_run(self) -> Run:
        """The run of the other dataset this model was tested on."""
        return self.training.run.project.run_from_ref(self.info["data_run"])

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
        """One line: dataset/id, state, commit, branch, steps, note."""
        state, commit, branch, steps, note = self._summary_fields()
        data = (self.info.get("data_run") or {}).get("run", "?")
        return (f"{self.dataset}/{self.evaluation_id}  {state:<10} {commit:<16} "
                f"{branch:<20} data {data}  {steps:<20} {note}").rstrip()

    def __str__(self) -> str:
        d = self.dir
        ref = self.info.get("data_run") or {}
        rows = [("evaluation", d), ("evaluation.json", d / EVALUATION_FILE),
                ("results", d / "results"), ("shap", d / "shap"), ("figures", d / "figures")]
        return _table(f"Evaluation({self.evaluation_id!r}) of training "
                      f"{self.training.training_id!r} on {ref.get('dataset')}/{ref.get('run')}",
                      rows)


def _table(title: str, rows: list[tuple[str, Path]]) -> str:
    width = max(len(name) for name, _ in rows)
    lines = [title]
    for name, path in rows:
        mark = " " if path.exists() else "x"
        lines.append(f"  [{mark}] {name:<{width}}  {path}")
    lines.append("  ([x] = does not exist yet)")
    return "\n".join(lines)
