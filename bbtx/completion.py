"""Tab completion of ids and dataset names in Jupyter notebooks.

Type any part of an id inside the quotes and press Tab::

    TRAINING_ID = "mito<Tab>         ->  "261212_143005_isabell_mito10"
    GEN_DATASET = "<Tab>             ->  every dataset, e.g. "gse157827"
    run = project.find_run(run_id="1203<Tab>
    !python -m bbtx.report mito<Tab>

The typed text can come from anywhere in the id (case ignored), so a label, a user name
or a date all work. What is offered depends on the name before the ``=``:

    ...DATASET...   dataset folders          ...EVAL...      evaluation ids
    ...TRAINING...  training ids             ...PARAMS...    run settings, e.g. mg_200_mc_200
    ...VARIANT...   pipelines, e.g. full_pipeline
    ...RUN...       run ids (RUN_ID, GEN_RUN_ID, run_id=...)

In any other string, and in ``!python -m bbtx ...`` lines, every run, training and
evaluation id containing what you typed is offered (after ``--run``, ``--training``,
``--evaluation`` or ``--dataset``, only that kind).

The ids come from the data root of the notebook's ``Project`` (the variable ``project``,
else any variable holding a ``Project``, else the BBTX_* environment variables), so run
the cell that creates it first. ``import bbtx`` turns this on in IPython / Jupyter;
``bbtx.completion.unregister()`` turns it off. New folders show up within
``CACHE_SECONDS``.
"""

from __future__ import annotations

import re
import time
from pathlib import Path

from IPython import get_ipython
from IPython.core.completer import CompletionContext, SimpleCompletion, context_matcher

from bbtx.paths import DEFAULT_DATASET, EVALUATION_FILE, RUN_FILE, TRAINING_FILE, Project

CACHE_SECONDS = 10

# kinds in the order they are tried against a variable name: "GEN_RUN_ID" is a run,
# "RUN_PARAMS" params, "RESUME_TRAINING_ID" a training
_KINDS_BY_NAME = (("DATASET", "dataset"), ("EVAL", "evaluation"), ("TRAINING", "training"),
                  ("PARAMS", "params"), ("VARIANT", "variant"), ("RUN", "run"))
_ID_KINDS = ("training", "run", "evaluation")  # offered when the context names no kind
_SHELL_OPTIONS = {"--run": "run", "--training": "training", "--evaluation": "evaluation",
                  "--dataset": "dataset"}

# NAME = "...  NAME = ["a", "...  name="...  (the last string so far is the one at the cursor)
_NAME_BEFORE_STRING = re.compile(
    r"""([A-Za-z_]\w*)\s*=\s*[\[(]?\s*(?:(?:"[^"]*"|'[^']*')\s*,\s*)*$""")

_cache: dict[Path, tuple[float, list[tuple[str, str, str]]]] = {}


def _scan(root: Path) -> list[tuple[str, str, str]]:
    """Every (kind, name, label) under ``root``. Globs the folders directly, as the
    record classes create output folders when accessed."""
    found: set[tuple[str, str, str]] = set()
    for ds in (root / "datasets").glob("*"):
        if not ds.is_dir():
            continue
        found.add(("dataset", ds.name, "dataset"))
        where = "" if ds.name == DEFAULT_DATASET else f"{ds.name} "
        for run_file in ds.glob(f"runs/*/*/*/{RUN_FILE}"):
            run = run_file.parent
            variant, params = run.parent.parent.name, run.parent.name
            found.add(("run", run.name, f"{where}run {variant}/{params}"))
            found.add(("variant", variant, f"{where}variant"))
            found.add(("params", params, f"{where}params"))
            for training_file in run.glob(f"trainings/*/{TRAINING_FILE}"):
                training = training_file.parent
                found.add(("training", training.name, f"{where}training on {variant}/{params}"))
                for eval_file in training.glob(f"generalization/*/*/{EVALUATION_FILE}"):
                    found.add(("evaluation", eval_file.parent.name,
                               f"evaluation on {eval_file.parent.parent.name}"))
    return sorted(found)


def candidates(root: Path) -> list[tuple[str, str, str]]:
    """(kind, name, label) of everything under ``root``, cached for ``CACHE_SECONDS``."""
    now = time.monotonic()
    hit = _cache.get(root)
    if hit is None or now - hit[0] > CACHE_SECONDS:
        hit = _cache[root] = (now, _scan(root))
    return hit[1]


def _project_root(namespace: dict) -> Path | None:
    project = namespace.get("project")
    if not isinstance(project, Project):
        project = next((v for v in namespace.values() if isinstance(v, Project)), None)
    if project is not None:
        return Path(project.root)
    try:
        return Project.at().root
    except Exception:  # no location set: nothing to offer
        return None


def _kind_for_name(name: str) -> str | None:
    upper = name.upper()
    return next((kind for key, kind in _KINDS_BY_NAME if key in upper), None)


def parse(line: str) -> tuple[str, tuple[str, ...]] | None:
    """What to complete at the end of ``line`` (the text before the cursor):
    (typed fragment, kinds to offer), or None when it is not an id position."""
    stripped = line.lstrip()
    if stripped.startswith("!") and "bbtx" in stripped:
        words = stripped.split(" ")
        fragment = words[-1]
        if fragment.startswith("-"):
            return None
        option = words[-2] if len(words) > 1 else ""
        return fragment, ((_SHELL_OPTIONS[option],) if option in _SHELL_OPTIONS else _ID_KINDS)

    # inside a string: the last quote before the cursor opens it
    pos = max(line.rfind('"'), line.rfind("'"))
    if pos < 0 or line[:pos + 1].count(line[pos]) % 2 == 0:
        return None
    fragment = line[pos + 1:]
    m = _NAME_BEFORE_STRING.search(line[:pos])
    kind = _kind_for_name(m.group(1)) if m else None
    if kind:
        return fragment, (kind,)
    # a string that names no kind (a list of ids, a path...): ids only once something
    # is typed, so ordinary strings are left alone
    return (fragment, _ID_KINDS) if fragment else None


def complete(root: Path, line: str) -> tuple[str, list[tuple[str, str]]]:
    """(typed fragment, [(completion, label), ...]) for ``line``, newest id first."""
    parsed = parse(line)
    if parsed is None:
        return "", []
    fragment, kinds = parsed
    needle = fragment.lower()
    matches = {(name, label) for kind, name, label in candidates(root)
               if kind in kinds and needle in name.lower()}
    # ids start with their date: reverse order puts the newest first
    newest_first = kinds[0] in _ID_KINDS
    return fragment, sorted(matches, reverse=newest_first)


@context_matcher()
def bbtx_id_matcher(context: CompletionContext) -> dict:
    ip = get_ipython()
    root = _project_root(ip.user_ns) if ip is not None else None
    if root is None:
        return {"completions": []}
    fragment, matches = complete(root, context.text_until_cursor)
    if not matches:
        return {"completions": []}
    return {
        "completions": [SimpleCompletion(name, type=label) for name, label in matches],
        "matched_fragment": fragment,  # replace all of it, not only the last word
        "suppress": True,  # no file names / Python names mixed in
        "ordered": True,
    }


def register(ip=None) -> bool:
    """Turn the completion on in the running IPython (no-op outside IPython)."""
    ip = ip or get_ipython()
    if ip is None or not hasattr(ip, "Completer"):
        return False
    matchers = ip.Completer.custom_matchers
    # drop an older copy, e.g. after importlib.reload
    matchers[:] = [m for m in matchers if getattr(m, "__name__", "") != bbtx_id_matcher.__name__]
    matchers.append(bbtx_id_matcher)
    return True


def unregister(ip=None) -> None:
    ip = ip or get_ipython()
    if ip is not None and hasattr(ip, "Completer"):
        ip.Completer.custom_matchers[:] = [
            m for m in ip.Completer.custom_matchers
            if getattr(m, "__name__", "") != bbtx_id_matcher.__name__]
