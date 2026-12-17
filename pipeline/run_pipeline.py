"""Run trainings, generalisation and SHAP one after another, without opening a notebook.

A *plan* (a JSON file, e.g. pipeline/hvg_accuracy.json) lists the trainings to make. For
each training, in this order:

1. **train**: binn/binn_pipeline_nestedCV_noHVG.ipynb, with the training's parameters
   (N_HVGS, EVAL_METRIC, STOP_METRIC, LABEL, NOTE, ...) set in the notebook.
2. **generalize**: for every dataset x scaling in the plan's ``generalization``:
   preprocessing/preprocess_generalize.ipynb (a cohort run made for this training,
   ``SCALE_WITH`` = "cohort" or "training"), then binn/binn_generalize.ipynb on exactly
   that cohort run.
3. **shap**: gene-level and layer-wise SHAP per cell type (shap_analysis.shap_pipeline),
   with the beeswarm/violin plots and the top-n Sankey, each cell type in its own process.

The notebooks are run as they are in the repository, in a fresh kernel each, from their
own folder. Only the lines assigning the plan's parameters are replaced (``NAME = ...`` at
the start of a line, which must occur exactly once in the notebook), and
``project = Project.at(...)`` so that every step uses the same data root. The executed
notebooks are saved, with their outputs, as logs.

Everything about one pipeline goes in ``<data root>/pipelines/<pipeline_id>/``:
``state.json`` (the plan, each step's status and the ids it made) and ``logs/``.

Resuming: a stopped or failed pipeline is continued with ``--resume <pipeline_id>``.
Finished steps are skipped; an unfinished training is continued with
``RESUME_TRAINING_ID`` (its finished cell types are skipped); a failed cohort run or
evaluation is made again. The plan stored in state.json is used, not the file.

From the repository root, in the project's environment::

    python pipeline/run_pipeline.py pipeline/hvg_accuracy.json --dry-run   # show the steps
    python pipeline/run_pipeline.py pipeline/hvg_accuracy.json
    python pipeline/run_pipeline.py pipeline/hvg_accuracy.json --resume 261217_201500_isabell_hvg_accuracy
    python pipeline/run_pipeline.py pipeline/hvg_accuracy.json --resume ... --only generalize shap

At the end, also after failed steps, an HTML report (``python -m bbtx.report``) compares the
plan's finished trainings, with their generalisation and SHAP: ``report.html`` in the
pipeline's folder. The plan's ``report`` sets ``title``, extra ``args`` for bbtx.report
(e.g. ``["--no-figures"]``) or ``"enabled": false``; ``--no-report`` skips it once.
Resuming a finished pipeline makes the report again.

The data root is ``--location``, else the plan's ``"location"`` (e.g. "workstation"),
else BBTX_DATA_ROOT / BBTX_LOCATION. To resume, give the plan file as well, for its location
(or ``--location``); the plan stored in state.json is still the one that runs.

Options: ``--keep-going``
(after a failed step, go on with the steps that don't depend on it), ``--trainings KEY
...`` (only these trainings of the plan), ``--kernel`` (Jupyter kernel, default python3:
the Python running this script).

A training entry in the plan may give ``"training_id"`` instead of being trained, to run
generalisation and SHAP on an existing training.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
import traceback
import warnings
from datetime import datetime
from pathlib import Path

# notebooks saved without cell ids: harmless here
warnings.filterwarnings("ignore", message="Cell is missing an id field")

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from bbtx import Project  # noqa: E402
from bbtx.locations import current_user, resolve_root  # noqa: E402

NOTEBOOKS = {
    "train": REPO / "binn" / "binn_pipeline_nestedCV_noHVG.ipynb",
    "preprocess": REPO / "preprocessing" / "preprocess_generalize.ipynb",
    "evaluate": REPO / "binn" / "binn_generalize.ipynb",
}
STAGES = ("train", "generalize", "shap")
PROJECT_LINE = re.compile(r"^project\s*=\s*Project\.at\(.*\).*$", re.M)


class StepFailed(Exception):
    """A step failed; its error is in state.json and the log."""


def now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def say(text: str) -> None:
    print(f"\n[{datetime.now():%Y-%m-%d %H:%M:%S}] {text}", flush=True)


# --- notebooks ------------------------------------------------------------------------

def set_params(nb, params: dict, where: str) -> None:
    """Replace ``NAME = ...`` (start of a line, exactly once in the notebook) by the value,
    and the ``project = Project.at(...)`` line by ``Project.at()``, i.e. BBTX_DATA_ROOT."""
    code = [c for c in nb.cells if c.cell_type == "code"]
    for name, value in {"project": None, **params}.items():
        pattern = PROJECT_LINE if name == "project" else \
            re.compile(rf"^{re.escape(name)}\s*=(?!=).*$", re.M)
        line = ("project = Project.at()  # set by run_pipeline: BBTX_DATA_ROOT" if name == "project"
                else f"{name} = {value!r}  # set by run_pipeline")
        hits = sum(len(pattern.findall(c.source)) for c in code)
        if hits != 1:
            raise ValueError(f"{where}: expected one line assigning {name} at the start of a "
                             f"line, found {hits}")
        for c in code:
            c.source = pattern.sub(lambda _: line, c.source)


def check_params(kind: str, params: dict) -> None:
    import nbformat
    set_params(nbformat.read(NOTEBOOKS[kind], as_version=4), params, NOTEBOOKS[kind].name)


def run_notebook(kind: str, params: dict, log: Path, kernel: str) -> None:
    """Execute a copy of the notebook with ``params`` set; outputs are printed as they
    come and the executed notebook is saved to ``log`` after every cell."""
    import nbformat
    from nbclient import NotebookClient

    class LiveClient(NotebookClient):
        def output(self, outs, msg, display_id, cell_index):
            kind_ = msg["msg_type"]
            if kind_ == "stream":
                print(msg["content"]["text"], end="", flush=True)
            elif kind_ == "error":
                print("\n".join(msg["content"].get("traceback", [])), flush=True)
            return super().output(outs, msg, display_id, cell_index)

    path = NOTEBOOKS[kind]
    nb = nbformat.read(path, as_version=4)
    set_params(nb, params, path.name)
    log.parent.mkdir(parents=True, exist_ok=True)
    save = lambda **_: nbformat.write(nb, log)  # noqa: E731
    client = LiveClient(nb, timeout=None, kernel_name=kernel, on_cell_executed=save,
                        resources={"metadata": {"path": str(path.parent)}})
    say(f"running {path.relative_to(REPO)} (log: {log})")
    try:
        client.execute()
    finally:
        nbformat.write(nb, log)


# --- state ----------------------------------------------------------------------------

class Pipeline:
    def __init__(self, folder: Path, state: dict, args):
        self.dir, self.state, self.args = folder, state, args
        self.project = Project.at(state["root"])
        self.failures: list[str] = []

    @property
    def plan(self) -> dict:
        return self.state["plan"]

    def save(self) -> None:
        tmp = self.dir / "state.json.tmp"
        tmp.write_text(json.dumps(self.state, indent=2, default=str), encoding="utf-8")
        os.replace(tmp, self.dir / "state.json")

    def step(self, name: str) -> dict:
        return self.state["steps"].setdefault(name, {"status": "pending"})

    def log(self, name: str) -> Path:
        return self.dir / "logs" / (name.replace("/", "__") + ".ipynb")

    def rosmap_run(self):
        r = self.plan["rosmap_run"]
        if not self.state.get("rosmap_run_id"):
            run = self.project.find_run(r["variant"], r["params"], r.get("run_id"))
            self.state["rosmap_run_id"] = run.run_id
            self.save()
        return self.project.find_run(r["variant"], None, self.state["rosmap_run_id"])

    def attempt(self, name: str, fn, *a) -> object:
        """Run one step; record it as running, done or failed."""
        step = self.step(name)
        step.update(status="running", started=now(), ended=None)
        step.pop("error", None)
        self.save()
        try:
            result = fn(step, *a)
        except BaseException as exc:  # also Ctrl+C: recorded, then raised
            step.update(status="failed", ended=now(),
                        error="".join(traceback.format_exception_only(type(exc), exc)).strip())
            self.save()
            if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                raise
            say(f"FAILED {name}: {step['error']}")
            self.failures.append(name)
            raise StepFailed(name) from exc
        step.update(status="done", ended=now())
        self.save()
        say(f"done {name}")
        return result

    # --- steps --------------------------------------------------------------------
    def train(self, entry: dict):
        key = entry["key"]
        name = f"train/{key}"
        step = self.step(name)
        if entry.get("training_id"):
            step.update(status="done", training_id=entry["training_id"], given=True)
            self.save()
            return self.project.find_training("binn", entry["training_id"])
        if step.get("training_id"):
            training = self.project.find_training("binn", step["training_id"])
            if training.finished:
                say(f"skip {name}: {training.training_id} is finished")
                return training
        if "train" not in self.args.only:
            raise StepFailed(f"{name} is not finished and 'train' is not in --only")
        run = self.rosmap_run()

        def new_training() -> str | None:
            """The training this step started: on the run since the step began, and made
            by this pipeline (its note names it). None if there is none, or several."""
            found = [t.training_id for t in run.trainings()
                     if t.training_id not in step.get("trainings_before", [])
                     and f"[pipeline {self.dir.name}]" in (t.info.get("note") or "")]
            if len(found) > 1:
                step["candidates"] = found
            return found[0] if len(found) == 1 else None

        if not step.get("training_id") and "trainings_before" in step:
            # the pipeline was killed (out of memory, cancelled...) before it could note
            # the training's id: find it, so it is continued rather than started again
            step["training_id"] = new_training()
            self.save()

        def go(step):
            resume = step.get("training_id")
            params = {**self.plan.get("training_defaults", {}), **entry.get("params", {}),
                      "RUN_ID": run.run_id, "RUN_PARAMS": run.params,
                      "RESUME_TRAINING_ID": resume}
            params["NOTE"] = f"{params.get('NOTE') or ''} [pipeline {self.dir.name}]".strip()
            if not resume:
                step["trainings_before"] = [t.training_id for t in run.trainings()]
                self.save()
            try:
                run_notebook("train", params, self.log(name), self.args.kernel)
            finally:
                if not resume:
                    step["training_id"] = new_training()
                    self.save()
            if not step.get("training_id"):
                raise RuntimeError("the notebook ran, but its training was not found")
            training = self.project.find_training("binn", step["training_id"])
            if not training.finished:
                raise RuntimeError(f"training {training.training_id} did not finish")
            return training

        return self.attempt(name, go)

    def preprocess(self, key: str, training, dataset: str, scale: str):
        name = f"preprocess/{key}/{dataset}/{scale}"
        gen_project = self.project.with_dataset(dataset)
        step = self.step(name)
        if step.get("gen_run_id"):
            gen_run = gen_project.find_run(run_id=step["gen_run_id"])
            if gen_run.finished:
                say(f"skip {name}: {gen_run.run_id} is finished")
                return gen_run
            step.setdefault("unfinished_runs", []).append(step.pop("gen_run_id"))

        def go(step):
            params = {**self.plan["generalization"].get("preprocess_params", {}),
                      "GEN_DATASET": dataset, "TRAINING_ID": training.training_id,
                      "SCALE_WITH": scale, "LABEL": f"scaled_{scale}",
                      "NOTE": f"for {training.training_id}, scaled on {scale} "
                              f"[pipeline {self.dir.name}]"}
            variant = f"generalize_{training.run.variant}"
            before = {r.run_id for r in gen_project.runs(variant)}
            try:
                run_notebook("preprocess", params, self.log(name), self.args.kernel)
            finally:
                new = [r.run_id for r in gen_project.runs(variant, based_on=training)
                       if r.run_id not in before]
                if len(new) == 1:
                    step["gen_run_id"] = new[0]
                    self.save()
            if not step.get("gen_run_id"):
                raise RuntimeError("the notebook ran, but its cohort run was not found")
            gen_run = gen_project.find_run(run_id=step["gen_run_id"])
            if not gen_run.finished:
                raise RuntimeError(f"cohort run {gen_run.run_id} did not finish")
            return gen_run

        return self.attempt(name, go)

    def evaluate(self, key: str, training, dataset: str, scale: str, gen_run):
        name = f"evaluate/{key}/{dataset}/{scale}"
        step = self.step(name)
        if step.get("evaluation_id"):
            ev = training.find_evaluation(dataset, step["evaluation_id"], finished_only=False)
            if ev.finished and step.get("gen_run_id") == gen_run.run_id:
                say(f"skip {name}: {ev.evaluation_id} is finished")
                return ev
            step.setdefault("unfinished_evaluations", []).append(step.pop("evaluation_id"))

        def go(step):
            params = {**self.plan["generalization"].get("evaluate_params", {}),
                      "GEN_DATASET": dataset, "TRAINING_ID": training.training_id,
                      "GEN_RUN_ID": gen_run.run_id, "SCALE_WITH": None,
                      "NOTE": f"scaled on {scale} [pipeline {self.dir.name}]"}
            step["gen_run_id"] = gen_run.run_id
            before = {e.evaluation_id for e in training.evaluations(dataset)}
            try:
                run_notebook("evaluate", params, self.log(name), self.args.kernel)
            finally:
                new = [e.evaluation_id for e in training.evaluations(dataset)
                       if e.evaluation_id not in before]
                if len(new) == 1:
                    step["evaluation_id"] = new[0]
                    self.save()
            if not step.get("evaluation_id"):
                raise RuntimeError("the notebook ran, but its evaluation was not found")
            ev = training.find_evaluation(dataset, step["evaluation_id"], finished_only=False)
            if not ev.finished:
                raise RuntimeError(f"evaluation {ev.evaluation_id} did not finish")
            return ev

        return self.attempt(name, go)

    def shap(self, key: str, training) -> None:
        top_n = self.plan.get("shap", {}).get("sankey_top_n", 10)
        cell_types = [ct for ct in training.settings.get("cell_types", [])
                      if training.model_file(ct).exists()]
        failed = []
        for ct in cell_types:
            name = f"shap/{key}/{ct}"
            if self.step(name).get("status") == "done":
                say(f"skip {name}: done")
                continue

            def go(step, ct=ct):
                log = self.dir / "logs" / (name.replace("/", "__") + ".log")
                step["training_id"], step["log"] = training.training_id, str(log)
                say(f"running SHAP for {training.training_id} {ct} (log: {log})")
                cmd = [sys.executable, "-u", str(Path(__file__).resolve()), "--_shap",
                       training.training_id, ct, str(top_n)]
                with open(log, "w", encoding="utf-8") as out:
                    proc = subprocess.Popen(cmd, cwd=REPO, stdout=subprocess.PIPE,
                                            stderr=subprocess.STDOUT, text=True,
                                            encoding="utf-8", errors="replace")
                    for line in proc.stdout:
                        print(line, end="", flush=True)
                        out.write(line)
                    if proc.wait():
                        raise RuntimeError(f"SHAP exited with code {proc.returncode}")

            try:
                self.attempt(name, go)
            except StepFailed:
                failed.append(ct)
                if not self.args.keep_going:
                    raise
        if failed:
            raise StepFailed(f"shap/{key}: {', '.join(failed)}")

    # --- the whole plan -------------------------------------------------------------
    def entries(self) -> list[dict]:
        entries = self.plan["trainings"]
        if self.args.trainings:
            unknown = set(self.args.trainings) - {e["key"] for e in entries}
            if unknown:
                sys.exit(f"not in the plan: {', '.join(sorted(unknown))}")
            entries = [e for e in entries if e["key"] in self.args.trainings]
        return entries

    def run(self) -> int:
        gen = self.plan.get("generalization") or {}
        datasets, scales = gen.get("datasets", []), gen.get("scale_with", [])
        do_shap = self.plan.get("shap", {}).get("enabled", True)
        for entry in self.entries():
            key = entry["key"]
            try:
                training = self.train(entry)
                say(f"training {key}: {training.training_id}")
                if "generalize" in self.args.only:
                    for dataset in datasets:
                        for scale in scales:
                            try:
                                gen_run = self.preprocess(key, training, dataset, scale)
                                self.evaluate(key, training, dataset, scale, gen_run)
                            except StepFailed:
                                if not self.args.keep_going:
                                    raise
                if do_shap and "shap" in self.args.only:
                    self.shap(key, training)
            except StepFailed as exc:
                if str(exc) not in self.failures:
                    self.failures.append(str(exc))
                if not self.args.keep_going:
                    break
        if not self.args.no_report and self.plan.get("report", {}).get("enabled", True):
            try:
                self.attempt("report", self.report)
            except StepFailed:
                pass
        self.summary()
        return 1 if self.failures else 0

    def report(self, step: dict) -> None:
        """An HTML report (python -m bbtx.report) comparing the plan's finished trainings,
        with their generalisation and SHAP: <pipeline folder>/report.html."""
        ids = []
        for entry in self.plan["trainings"]:
            tid = entry.get("training_id") or self.step(f"train/{entry['key']}").get("training_id")
            if tid and self.project.find_training("binn", tid).finished:
                ids.append(tid)
        if not ids:
            raise RuntimeError("no finished training to report on")
        options = self.plan.get("report", {})
        # the report's summary box: what the pipeline was, and what is missing
        not_done = [n for n, st in self.state["steps"].items()
                    if n != "report" and st.get("status") != "done"]
        lines = [self.plan.get("note") or "",
                 f"Pipeline {self.dir.name}, plan {self.plan.get('name', '')}."]
        if not_done:
            lines += ["", "Steps that are not done, so missing from this report:"]
            lines += [f"- {n} ({self.state['steps'][n]['status']})" for n in not_done]
        summary = self.dir / "report_summary.md"
        summary.write_text("\n".join(lines).strip() + "\n", encoding="utf-8")
        out = self.dir / "report.html"
        cmd = [sys.executable, "-m", "bbtx.report", *ids, "--out", str(out),
               "--title", options.get("title") or f"Pipeline {self.plan.get('name', '')}",
               "--summary", str(summary), *options.get("args", [])]
        say("making the report: " + " ".join(cmd[1:]))
        proc = subprocess.run(cmd, cwd=REPO)
        if proc.returncode:
            raise RuntimeError(f"bbtx.report exited with code {proc.returncode}")
        step.update(report=str(out), trainings=ids)

    def summary(self) -> None:
        say(f"pipeline {self.dir.name}: "
            + ("FAILED: " + ", ".join(self.failures) if self.failures else "all steps done"))
        width = max(map(len, self.state["steps"]), default=0)
        for name, step in self.state["steps"].items():
            made = (step.get("training_id") or step.get("gen_run_id") if not name.startswith("eval")
                    else step.get("evaluation_id")) or ""
            if name == "report":
                made = step.get("report") or ""
            print(f"  {name:<{width}}  {step['status']:<8} {made}")
        ids = [s["training_id"] for n, s in self.state["steps"].items()
               if n.startswith("train/") and s.get("training_id")]
        report = self.state["steps"].get("report", {})
        if report.get("status") == "done":
            print(f"\nReport: {report['report']}")
        elif ids:
            print(f"\nCompare them: python -m bbtx.report {' '.join(ids)}")
        print(f"State and logs: {self.dir}")


def dry_run(plan: dict, args) -> None:
    gen = plan.get("generalization") or {}
    print(f"data root: {args.root}")
    for entry in plan["trainings"]:
        if args.trainings and entry["key"] not in args.trainings:
            continue
        key = entry["key"]
        if entry.get("training_id"):
            print(f"train/{key}: existing training {entry['training_id']}")
        elif "train" in args.only:
            params = {**plan.get("training_defaults", {}), **entry.get("params", {})}
            print(f"train/{key}: {NOTEBOOKS['train'].name} with {params}")
        if "generalize" in args.only:
            for dataset in gen.get("datasets", []):
                for scale in gen.get("scale_with", []):
                    print(f"  preprocess/{key}/{dataset}/{scale}, then evaluate/{key}/{dataset}/{scale}")
        if plan.get("shap", {}).get("enabled", True) and "shap" in args.only:
            print(f"  shap/{key}/<each cell type>")
    if not args.no_report and plan.get("report", {}).get("enabled", True):
        print("report: python -m bbtx.report on the finished trainings -> <pipeline folder>/report.html")


def check_plan(plan: dict, root: Path, stages) -> None:
    """Fail now, not after hours of training: the notebooks take the parameters, and the
    cohorts' input files are there."""
    names = {"RUN_ID": None, "RUN_PARAMS": None, "RESUME_TRAINING_ID": None, "NOTE": "",
             **plan.get("training_defaults", {})}
    keys = set()
    for entry in plan["trainings"]:
        if entry["key"] in keys:
            raise ValueError(f"training key {entry['key']!r} is in the plan twice")
        keys.add(entry["key"])
        if not entry.get("training_id"):
            check_params("train", {**names, **entry.get("params", {})})
    gen = plan.get("generalization") or {}
    if "generalize" not in stages:
        return
    if gen.get("datasets"):
        check_params("preprocess", {**gen.get("preprocess_params", {}), "GEN_DATASET": "",
                                    "TRAINING_ID": None, "SCALE_WITH": "", "LABEL": "", "NOTE": ""})
        check_params("evaluate", {**gen.get("evaluate_params", {}), "GEN_DATASET": "",
                                  "TRAINING_ID": None, "GEN_RUN_ID": None, "SCALE_WITH": None,
                                  "NOTE": ""})
    for scale in gen.get("scale_with", []):
        if scale not in ("cohort", "training"):
            raise ValueError(f"scale_with: {scale!r} is not 'cohort' or 'training'")
    for dataset in gen.get("datasets", []):
        raw = Project.at(root, dataset).raw
        if not (raw / "all_cells_combined.h5ad").exists():
            raise FileNotFoundError(f"{raw / 'all_cells_combined.h5ad'} does not exist: run "
                                    f"annotate_generalize.ipynb for {dataset} first")


def shap_cell_type(training_id: str, cell_type: str, top_n: int) -> None:
    """One cell type's SHAP and plots (run in its own process by Pipeline.shap)."""
    os.environ.setdefault("MPLBACKEND", "Agg")
    from shap_analysis import shap_pipeline
    from shap_analysis.plot_sankey import plot_top_n
    from shap_analysis.shap_utilities import plot_gene_level_shap

    training = Project.at().find_training("binn", training_id)
    print(training, flush=True)
    shap_pipeline.pipeline(training, cell_type)
    plot_gene_level_shap(training, cell_type)
    plot_top_n(training, cell_type, top_n)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("plan", nargs="?", type=Path,
                        help="the plan (JSON) for a new pipeline; with --resume only its "
                             "location is used")
    parser.add_argument("--resume", metavar="PIPELINE_ID", help="continue this pipeline")
    parser.add_argument("--location", help="name from bbtx/locations.py or a path (default: "
                                           "the plan's location, else BBTX_DATA_ROOT / "
                                           "BBTX_LOCATION)")
    parser.add_argument("--only", nargs="+", choices=STAGES, default=list(STAGES),
                        help="run only these stages (the others are skipped)")
    parser.add_argument("--trainings", nargs="+", metavar="KEY",
                        help="only these trainings of the plan")
    parser.add_argument("--keep-going", action="store_true",
                        help="after a failed step, go on with what doesn't depend on it")
    parser.add_argument("--kernel", default="python3", help="Jupyter kernel (default python3)")
    parser.add_argument("--dry-run", action="store_true", help="check the plan, show the steps")
    parser.add_argument("--no-report", action="store_true",
                        help="don't make the HTML report at the end")
    parser.add_argument("--_shap", nargs=3, help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args._shap:
        training_id, cell_type, top_n = args._shap
        shap_cell_type(training_id, cell_type, int(top_n))
        return 0

    if not args.plan and not args.resume:
        parser.error("give a plan (new pipeline) or --resume PIPELINE_ID")
    plan = json.loads(args.plan.read_text(encoding="utf-8")) if args.plan else {}
    # the data root: --location, else the plan's location, else the environment variables
    try:
        args.root = resolve_root(args.location or plan.get("location")).resolve()
    except (RuntimeError, ValueError, FileNotFoundError) as exc:
        hint = (" Give the plan too, to use its location: run_pipeline.py PLAN --resume ID."
                if args.resume and not args.plan else "")
        parser.error(f"{exc}{hint}")
    # one data root for this process, the notebooks' kernels and the SHAP processes
    os.environ["BBTX_DATA_ROOT"] = str(args.root)

    if args.resume:
        folder = args.root / "pipelines" / args.resume
        if not (folder / "state.json").exists():
            parser.error(f"no pipeline {args.resume!r} in {folder.parent}")
        state = json.loads((folder / "state.json").read_text(encoding="utf-8"))
        state.setdefault("resumed", []).append(now())
    else:
        state = {"plan": plan, "plan_file": str(args.plan.resolve()), "root": str(args.root),
                 "created": now(), "user": current_user(), "steps": {}}
    try:
        check_plan(state["plan"], args.root, args.only)
    except (ValueError, FileNotFoundError) as exc:
        sys.exit(f"The plan can't run: {exc}")

    if args.dry_run:
        dry_run(state["plan"], args)
        print("\nThe plan's parameters fit the notebooks.")
        return 0

    if not args.resume:
        name = re.sub(r"[^A-Za-z0-9_-]+", "-", state["plan"].get("name", "plan"))
        user = re.sub(r"[^A-Za-z0-9_-]", "", current_user()) or "user"
        folder = args.root / "pipelines" / f"{datetime.now():%y%m%d_%H%M%S}_{user}_{name}"
        folder.mkdir(parents=True)
        state["pipeline_id"] = folder.name
    pipeline = Pipeline(folder, state, args)
    pipeline.save()
    plan_arg = f"{state['plan_file']} " if state.get("plan_file") else ""
    say(f"pipeline {folder.name} (resume with: python {Path(__file__).relative_to(REPO)} "
        f"{plan_arg}--resume {folder.name})")
    start = time.time()
    code = pipeline.run()
    say(f"took {(time.time() - start) / 3600:.1f} h")
    return code


if __name__ == "__main__":
    sys.exit(main())
