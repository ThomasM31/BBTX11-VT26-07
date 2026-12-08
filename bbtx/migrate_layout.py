"""Move data from the old PipelinePaths layout to the new bbtx.paths layout.

Dry run by default: prints every planned move and changes nothing.
Add --apply to move. Moves are renames (instant on the same filesystem); nothing
is copied or deleted, existing files are never overwritten, and a tab-separated
log of every move is written to <new root>/migration_log_<time>.tsv.

Anything that can't be attributed to one run (old results/, unkeyed train/test
split files, the shap figures) goes to datasets/<dataset>/legacy/ rather than
being guessed into a run.

Each old run becomes runs/<variant>/<params>/<YYMMDD_HHMMSS>_migrated/, dated by
its newest file, with a run.json marking it as migrated (code version unknown).
Runs already in the new layout but without a run id are upgraded the same way.

Model files saved directly in a run (models/binn/, results/binn/, results/shap/,
results/svm/, from before training folders existed) are grouped into
trainings/<YYMMDD_HHMM>00_migrated/ by the time stamp in their file names, e.g.
"261203_1422_best_model_exc1.pt". Files without a time stamp stay where they are.
If a run itself is being given a run id in the same go, run the command once more
to group its model files.

Examples (old layout -> new):

    # workstation: the shared folder, then each person's old workspace into shared
    python -m bbtx.migrate_layout --old-data /mnt/workspaces/shared/data --new-root /mnt/workspaces/shared
    python -m bbtx.migrate_layout --old-data /mnt/workspaces/$USER --new-root /mnt/workspaces/shared \\
        --tag migrated_$USER

    # the generalisability cohort, into the same root (PathwayData already moved)
    python -m bbtx.migrate_layout --old-data <old test data folder> --new-root /mnt/workspaces/shared \\
        --dataset gse157827 --no-pathways
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from datetime import datetime
from pathlib import Path

from bbtx.paths import DEFAULT_DATASET, DEFAULT_PARAMS, RUN_FILE, TRAINING_FILE

INTERIM = ["expr_counts", "filter_genes", "hvg_lists", "hvg_common"]
RUN_PLACEHOLDER = "<run_id>"
MERGED = Path("<merged>")  # marker used by expand()
OLD_FOLDERS = ["conv_data", "raw_data", "supplementary_data", "processed_data", "figures",
               "results", "PathwayData"]
RUN_CONTENTS = {"stratified", "processed", "masks", "models", "results", "figures", "params.json"}

# model files saved directly in a run: (folder in the run, model, folder in the training)
RUN_LEVEL_MODEL_FILES = [("models/binn", "binn", "models"), ("results/binn", "binn", "results"),
                         ("results/shap", "binn", "shap"), ("results/svm", "svm", "results")]
STAMP = re.compile(r"(?<!\d)(\d{6}_\d{4})(?!\d)")  # "%y%m%d_%H%M", as the notebooks use


def plan(old_data: Path, old_pathways: Path | None, new_root: Path, dataset: str,
         tag: str = "migrated") -> list[tuple[Path, Path]]:
    """Return (source, destination) pairs in the order they should be moved."""
    ds = new_root / "datasets" / dataset
    moves: list[tuple[Path, Path]] = []

    def add(src: Path, dst: Path) -> None:
        if src.exists():
            moves.append((src, dst))

    def run_dir(variant: str, params: str) -> Path:
        # the run id is filled in afterwards, from the dates of the files that end up in it
        return ds / "runs" / variant / params / RUN_PLACEHOLDER

    def per_run(base: Path, sub: str) -> None:
        """base/<variant>/<params>/... -> runs/<variant>/<params>/<sub>.
        Files directly in base/<variant>/ (no params) go to runs/<variant>/default/<sub>."""
        if not base.is_dir():
            return
        for variant in sorted(p for p in base.iterdir() if p.is_dir()):
            for item in sorted(variant.iterdir()):
                if item.is_dir():
                    dst = run_dir(variant.name, item.name) / sub
                    nested = item / item.name  # MaskCreator used to write <params>/<params>/
                    if nested.is_dir():
                        add(nested, dst)
                    add(item, dst)
                else:
                    add(item, run_dir(variant.name, DEFAULT_PARAMS) / sub / item.name)

    # inputs
    add(old_data / "conv_data", ds / "raw")
    add(old_data / "raw_data", ds / "raw")
    add(old_data / "supplementary_data", ds / "metadata")

    # intermediates
    pd_ = old_data / "processed_data"
    for name in INTERIM:
        add(pd_ / name, ds / "interim" / name)

    # per-run outputs
    per_run(pd_ / "completed", "processed")

    strat = pd_ / "stratified"
    if strat.is_dir():
        # train/test split files written directly in stratified/, without a run key
        for f in sorted(p for p in strat.iterdir() if p.is_file()):
            add(f, ds / "legacy" / "stratified" / f.name)
        per_run(strat, "stratified")

    # figures/<variant>/<params>/ belong to a run; any other figure folder stays dataset-level
    variants = {"full_pipeline", "danish", "hvg_non_pseudo", "pseudo_non_hvg"}
    for base in (pd_ / "completed", strat, (old_pathways or Path()) / "MaskMatrixLayers"):
        if base.is_dir():
            variants |= {p.name for p in base.iterdir() if p.is_dir()}
    figs = old_data / "figures"
    if figs.is_dir():
        for item in sorted(figs.iterdir()):
            if item.name in variants and item.is_dir():
                for sub in sorted(item.iterdir()):
                    if sub.is_dir():
                        add(sub, run_dir(item.name, sub.name) / "figures")
                    else:
                        add(sub, run_dir(item.name, DEFAULT_PARAMS) / "figures" / sub.name)
            elif item.name == "shap":  # shap figures were never keyed by run
                add(item, ds / "legacy" / "figures" / "shap")
            else:
                add(item, ds / "figures" / item.name)

    # results were never keyed by run
    add(old_data / "results", ds / "legacy" / "results")

    # reactome assets + masks
    if old_pathways is not None and old_pathways.is_dir():
        per_run(old_pathways / "MaskMatrixLayers", "masks")
        for item in sorted(old_pathways.iterdir()):
            if item.name != "MaskMatrixLayers":
                add(item, new_root / "reactome" / item.name)

    # runs already in the new layout but from before run ids existed:
    # runs/<variant>/<params>/processed/ -> runs/<variant>/<params>/<run_id>/processed/
    for params_dir in sorted(p for p in (ds / "runs").glob("*/*") if p.is_dir()):
        for child in sorted(params_dir.iterdir()):
            if child.name in RUN_CONTENTS:
                add(child, run_dir(params_dir.parent.name, params_dir.name) / child.name)

    return _assign_run_ids(moves, tag)


def _latest_mtime(path: Path) -> float | None:
    """Newest file time; None for a folder without files (a folder's own time is when
    it was created, possibly by an earlier migration, so it says nothing about the run)."""
    if path.is_file():
        return path.stat().st_mtime
    times = [f.stat().st_mtime for f in path.rglob("*") if f.is_file()]
    return max(times) if times else None


def _assign_run_ids(moves: list[tuple[Path, Path]], tag: str) -> list[tuple[Path, Path]]:
    """Replace the placeholder with "<YYMMDD_HHMMSS>_<tag>", dated by the newest file
    in that run, so migrated runs sort in time with new ones."""
    newest: dict[Path, float | None] = {}
    fallback: dict[Path, float] = {}
    for src, dst in moves:
        if RUN_PLACEHOLDER in dst.parts:
            base = Path(*dst.parts[:dst.parts.index(RUN_PLACEHOLDER)])
            t = _latest_mtime(src)
            newest[base] = max(newest.get(base) or 0.0, t or 0.0) or None
            fallback.setdefault(base, src.stat().st_mtime)  # only if the run has no files
    ids = {base: datetime.fromtimestamp(t or fallback[base]).strftime("%y%m%d_%H%M%S")
                 + f"_{tag}"
           for base, t in newest.items()}

    out = []
    for src, dst in moves:
        if RUN_PLACEHOLDER in dst.parts:
            i = dst.parts.index(RUN_PLACEHOLDER)
            base = Path(*dst.parts[:i])
            dst = base / ids[base] / Path(*dst.parts[i + 1:])
        out.append((src, dst))
    return out


def migrated_runs(moves: list[tuple[Path, Path]]) -> set[Path]:
    """Run folders that the moves create."""
    return {Path(*d.parts[:d.parts.index("runs") + 4])
            for _, d in moves if "runs" in d.parts and len(d.parts) > d.parts.index("runs") + 4}


def write_run_json(run_dir: Path, sources: list[str]) -> None:
    f = run_dir / RUN_FILE
    if f.exists():
        return
    variant, params, run_id = run_dir.parent.parent.name, run_dir.parent.name, run_dir.name
    started = datetime.strptime(run_id[:13], "%y%m%d_%H%M%S").astimezone()
    f.write_text(json.dumps({
        "run_id": run_id,
        "dataset": run_dir.parent.parent.parent.parent.name,
        "variant": variant,
        "params": params,
        "note": "migrated",
        "migration_note": "moved from the old folder layout; date = newest file, "
                          "code version unknown",
        "settings": {},
        "created": {"time": started.isoformat(timespec="seconds"), "user": None, "git": None},
        "finished": started.isoformat(timespec="seconds"),
        "steps": [],
        "migrated_from": sources,
    }, indent=2), encoding="utf-8")


def plan_trainings(dataset_dir: Path, tag: str = "migrated") -> tuple[list[tuple[Path, Path]],
                                                                       list[Path]]:
    """Group model files saved directly in a run into training folders, by the time
    stamp in their names. Returns the moves and the files that have no time stamp."""
    moves, unstamped = [], []
    for run_json in sorted(dataset_dir.glob(f"runs/*/*/*/{RUN_FILE}")):
        run_dir = run_json.parent
        for sub, model, dest in RUN_LEVEL_MODEL_FILES:
            folder = run_dir / sub
            if not folder.is_dir():
                continue
            for f in sorted(folder.iterdir()):
                m = STAMP.search(f.name)
                if not m:
                    unstamped.append(f)
                    continue
                training_id = f"{m.group(1)}00_{tag}" + ("" if model == "binn" else f"_{model}")
                moves.append((f, run_dir / "trainings" / training_id / dest / f.name))
    return moves, unstamped


def migrated_trainings(moves: list[tuple[Path, Path]]) -> set[Path]:
    """Training folders that the moves create."""
    return {Path(*d.parts[:d.parts.index("trainings") + 2])
            for _, d in moves if "trainings" in d.parts}


def write_training_json(training_dir: Path, sources: list[str]) -> None:
    f = training_dir / TRAINING_FILE
    if f.exists():
        return
    training_id = training_dir.name
    run_dir = training_dir.parent.parent
    model = "svm" if training_id.endswith("_svm") else "binn"
    started = datetime.strptime(training_id[:13], "%y%m%d_%H%M%S").astimezone()
    f.write_text(json.dumps({
        "training_id": training_id,
        "model": model,
        "run": f"{run_dir.parent.parent.name}/{run_dir.parent.name}/{run_dir.name}",
        "note": "migrated",
        "migration_note": "model files saved directly in the run, grouped by the time "
                          "stamp in their names; settings and code version unknown",
        "settings": {},
        "created": {"time": started.isoformat(timespec="seconds"), "user": None, "git": None},
        "finished": started.isoformat(timespec="seconds"),
        "steps": [],
        "notes": [],
        "migrated_from": sources,
    }, indent=2), encoding="utf-8")


def expand(src: Path, dst: Path) -> list[tuple[Path, Path]]:
    """Turn one planned move into concrete renames, merging into existing folders.
    Returns pairs whose destination does not exist yet, plus (src, None) for conflicts."""
    if not dst.exists():
        return [(src, dst)]
    if src.is_dir() and dst.is_dir():
        out = []
        for child in sorted(src.iterdir()):
            out += expand(child, dst / child.name)
        out.append((src, MERGED))  # remove src afterwards if it ended up empty
        return out
    return [(src, None)]  # file already exists at destination


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--old-data", type=Path, required=True,
                   help="old data folder (the one containing processed_data/, figures/, results/)")
    p.add_argument("--new-root", type=Path, required=True, help="new data root (see bbtx/locations.py)")
    p.add_argument("--dataset", default=DEFAULT_DATASET)
    p.add_argument("--old-pathways", type=Path,
                   help="old PathwayData folder (default: <old-data>/PathwayData)")
    p.add_argument("--no-pathways", action="store_true",
                   help="don't move PathwayData (e.g. it was already moved with the other dataset)")
    p.add_argument("--tag", default="migrated",
                   help="suffix for migrated run ids, e.g. migrated_<name> when moving a personal "
                        "workspace into shared (default: migrated)")
    p.add_argument("--apply", action="store_true", help="actually move (default: dry run)")
    args = p.parse_args()

    pathways = None if args.no_pathways else (args.old_pathways or args.old_data / "PathwayData")
    if not args.old_data.is_dir():
        sys.exit(f"--old-data {args.old_data} is not a directory")

    planned = plan(args.old_data, pathways, args.new_root, args.dataset, args.tag)
    training_moves, unstamped = plan_trainings(args.new_root / "datasets" / args.dataset, args.tag)
    planned += training_moves

    log_lines, conflicts, done = [], [], 0
    for src, dst in planned:
        if not src.exists():  # moved already as part of an earlier (nested) move
            continue
        print(f"{src}\n    -> {dst}")
        if not args.apply:
            continue
        for s, d in expand(src, dst):
            if d is None:
                conflicts.append(s)
                continue
            if d is MERGED:
                if s.is_dir() and not any(s.iterdir()):
                    s.rmdir()
                continue
            d.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(s), str(d))
            log_lines.append(f"{s}\t{d}")
            done += 1

    # only look in the old layout's own folders (old-data may also hold a repo clone, a venv...)
    old_dirs = [args.old_data / n for n in OLD_FOLDERS]
    if pathways is not None and not pathways.is_relative_to(args.old_data):
        old_dirs.append(pathways)
    leftovers = sorted(str(f) for d in old_dirs if d.is_dir() for f in d.rglob("*") if f.is_file())

    runs = sorted(migrated_runs(planned))
    trainings = sorted(migrated_trainings(training_moves))
    if not args.apply:
        print(f"\nDry run: {len(planned)} planned moves into {len(runs)} runs "
              f"and {len(trainings)} trainings. Nothing changed. Re-run with --apply.")
        _report_unstamped(unstamped)
        return

    for run_dir in runs:  # record the migrated runs so find_run() and `python -m bbtx` see them
        sources = sorted({str(s) for s, d in planned if d.is_relative_to(run_dir)
                          and not d.is_relative_to(run_dir / "trainings")})
        write_run_json(run_dir, sources)
    for training_dir in trainings:
        sources = sorted({str(s) for s, d in training_moves if d.is_relative_to(training_dir)})
        write_training_json(training_dir, sources)

    if log_lines:
        log = args.new_root / f"migration_log_{datetime.now():%y%m%d_%H%M%S}.tsv"
        log.write_text("source\tdestination\n" + "\n".join(log_lines) + "\n")
        print(f"\nMoved {done} items. Log: {log}")
    if conflicts:
        print(f"\n{len(conflicts)} items NOT moved because the destination already exists:")
        print("  " + "\n  ".join(map(str, conflicts)))
    if leftovers:
        print(f"\n{len(leftovers)} files left in the old folders (not part of the known layout):")
        print("  " + "\n  ".join(leftovers[:50]) + ("\n  ..." if len(leftovers) > 50 else ""))
    _report_unstamped(unstamped)
    print("\nEmpty old folders were left in place; remove them when you're happy.")


def _report_unstamped(unstamped: list[Path]) -> None:
    if unstamped:
        print(f"\n{len(unstamped)} model files in run folders have no time stamp in their "
              "name, so they stay where they are:")
        print("  " + "\n  ".join(map(str, unstamped[:50])) + ("\n  ..." if len(unstamped) > 50 else ""))


if __name__ == "__main__":
    main()
