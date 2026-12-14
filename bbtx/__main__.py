"""Show where the project's files are, which runs and trainings exist, and add notes.

    python -m bbtx                                   # layout + all runs
    python -m bbtx --variant full_pipeline           # only runs of one pipeline
    python -m bbtx --run full_pipeline mg_200_mc_200_mhvg1000 [RUN_ID]
                                                     # one run: folders, steps, trainings
                                                     # (latest run if no RUN_ID)
    python -m bbtx --run RUN_ID                      # one run, by its id alone
    python -m bbtx --run ... --training              # latest training on that run
    python -m bbtx --training TRAINING_ID            # one training, by its id alone
                                                     # (its run is found from it)
    python -m bbtx --training TRAINING_ID --evaluation [EVALUATION_ID]
                                                     # one evaluation of that training on
                                                     # another dataset (latest if no id)

Runs and trainings show as finished, FAILED (stopped with an error recorded by
``with run.recording():`` / ``with training.recording():``) or UNFINISHED (still
going, or killed before it could record why).

Add a note afterwards (the id of what it goes on must be given explicitly):

    python -m bbtx --run RUN_ID --note "use this one"
    python -m bbtx --training TRAINING_ID --note "diverged, don't use"
    python -m bbtx --training TRAINING_ID --step 2 --note "..."
                                                     # note on one step (numbers as shown)
    python -m bbtx --training TRAINING_ID --evaluation EVALUATION_ID --note "..."

Add --json to print the raw run.json / training.json / evaluation.json.

Compare trainings in a shareable HTML report (metrics, ROC, generalisation, SHAP):

    python -m bbtx.report [TRAINING_ID ...]          # see python -m bbtx.report --help
"""

from __future__ import annotations

import argparse
import json
import sys

from bbtx.paths import DEFAULT_DATASET, Project, Training, _Record


def _when(iso: str | None) -> str:
    return (iso or "?")[:16].replace("T", " ")


def _code(ctx: dict) -> str:
    git = ctx.get("git")
    if not git:
        return "unknown (no git information)"
    text = f"{(git.get('commit') or '')[:8]} on {git.get('branch') or '?'}"
    if git.get("dirty"):
        text += " + uncommitted changes"
        if ctx.get("uncommitted_diff"):
            text += f" (provenance/{ctx['uncommitted_diff']})"
    return text


def _notes(notes: list[dict], indent: str) -> list[str]:
    return [f"{indent}note {_when(n.get('time'))} {n.get('user') or ''}: {n.get('text')}"
            for n in notes or []]


def describe(rec: _Record) -> str:
    """The record's folders, then its history in readable form."""
    info = rec.info
    created = info.get("created") or {}
    lines = [str(rec), ""]
    lines.append(f"created   {_when(created.get('time'))} by {created.get('user') or '?'}"
                 f" on {created.get('host') or '?'}")
    lines.append(f"code      {_code(created)}")
    failures = info.get("failures") or []
    if info.get("finished"):
        finished = _when(info["finished"])
    else:
        finished = "NOT FINISHED, FAILED" if failures else "NOT FINISHED"
    lines.append(f"finished  {finished}")
    if info.get("note"):
        lines.append(f"note      {info['note']}")
    if info.get("settings"):
        lines.append("settings  " + json.dumps(info["settings"], default=str))
    lines += _notes(info.get("notes"), "")

    steps = info.get("steps") or []
    if steps:
        lines += ["", "Steps:"]
    for i, s in enumerate(steps, 1):
        lines.append(f"  {i}. {_when(s.get('time'))}  {s.get('step')}  by {s.get('user') or '?'}"
                     f"  code {_code(s)}")
        if s.get("note"):
            lines.append(f"     note: {s['note']}")
        if s.get("details"):
            lines.append("     " + json.dumps(s["details"], default=str))
        lines += _notes(s.get("notes"), "     ")

    if failures:
        lines += ["", "Failures (full tracebacks: --json):"]
    for i, f in enumerate(failures, 1):
        lines.append(f"  {i}. {_when(f.get('time'))}  {f.get('error')}  by {f.get('user') or '?'}"
                     f"  code {_code(f)}")
        if f.get("note"):
            lines.append(f"     note: {f['note']}")
        where = _last_frame(f.get("traceback") or "")
        if where:
            lines.append(f"     at {where}")
    return "\n".join(lines)


def _last_frame(tb: str) -> str:
    """The innermost 'File "...", line N, in f' line of a traceback."""
    frames = [line.strip() for line in tb.splitlines() if line.strip().startswith("File ")]
    return frames[-1] if frames else ""


def _is_run_id(project: Project, arg: str) -> bool:
    """Whether ``--run ARG`` names a run by id rather than a variant."""
    return (not (project.dir / "runs" / arg).is_dir()
            and any(r.run_id == arg for r in project.runs()))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--location", help="name from bbtx/locations.py or a path "
                                           "(default: BBTX_DATA_ROOT / BBTX_LOCATION)")
    parser.add_argument("--dataset", default=DEFAULT_DATASET)
    parser.add_argument("--variant", help="only list runs of this variant")
    parser.add_argument("--run", nargs="+", metavar="ARG",
                        help="VARIANT [PARAMS [RUN_ID]] or RUN_ID alone: show one run")
    parser.add_argument("--training", nargs="?", const="", metavar="TRAINING_ID",
                        help="show one training, by its id alone; without an id, the "
                             "latest training on the --run run")
    parser.add_argument("--evaluation", nargs="?", const="", metavar="EVALUATION_ID",
                        help="with --training: show one evaluation of that training on "
                             "another dataset (latest if no id)")
    parser.add_argument("--note", help="with --run RUN_ID or --training TRAINING_ID [--evaluation ID]: "
                                       "add this note")
    parser.add_argument("--step", type=int, help="with --note: put the note on this step")
    parser.add_argument("--json", action="store_true", help="print the raw JSON record")
    args = parser.parse_args()

    project = Project.at(args.location, args.dataset)

    if args.step and not args.note:
        parser.error("--step only goes with --note")
    if args.evaluation is not None and not args.training:
        parser.error("--evaluation needs --training TRAINING_ID")
    if args.note and args.evaluation == "":
        parser.error("to add a note, give the EVALUATION_ID explicitly")

    if not args.run and not args.training:
        if args.training is not None or args.note:
            parser.error("--training without an id, and --note, need --run ... RUN_ID "
                         "or --training TRAINING_ID")
        print(project)
        runs = project.runs(args.variant)
        print(f"\nRuns ({len(runs)}), oldest first:")
        for run in runs:
            print("  " + run.summary())
        return

    try:
        if args.training:
            # a training id alone is enough: find the run that holds it
            training = project.find_training(None, args.training, finished_only=False)
            run = training.run
            # --run is not needed, but if given it must fit
            path = [run.variant, run.params, run.run_id]
            if args.run and args.run not in ([run.run_id], path[:len(args.run)]):
                    sys.exit(f"Training {args.training!r} is on run "
                             f"{run.variant}/{run.params}/{run.run_id}, not {' '.join(args.run)}")
            rec: _Record = training
        else:
            if len(args.run) > 3:
                parser.error("--run takes VARIANT [PARAMS [RUN_ID]], or RUN_ID alone")
            if len(args.run) == 1 and _is_run_id(project, args.run[0]):
                variant, params, run_id = None, None, args.run[0]
            else:
                variant, params, run_id = (args.run + [None, None])[:3]
            if args.note and not run_id:
                parser.error("to add a note, give the RUN_ID explicitly (or --training "
                             "TRAINING_ID), so it can't land on the wrong one")
            run = project.find_run(variant, params, run_id, finished_only=False)
            rec = run
            if args.training is not None:  # without an id: the latest on this run
                if args.note:
                    parser.error("to add a note, give the TRAINING_ID explicitly")
                rec = training = run.find_training(None, None, finished_only=False)
        if args.evaluation is not None:
            rec = training.find_evaluation(None, args.evaluation or None, finished_only=False)
    except (FileNotFoundError, ValueError) as e:
        sys.exit(str(e))

    if args.note:
        try:
            rec.add_note(args.note, step=args.step)
        except IndexError as e:
            sys.exit(str(e))
        where = f"step {args.step} of " if args.step else ""
        print(f"Added note to {where}{rec.dir}")
        return

    if args.json:
        print(json.dumps(rec.info, indent=2))
        return
    print(describe(rec))
    if isinstance(rec, Training):
        evaluations = training.evaluations()
        if evaluations:
            print(f"\nEvaluations on other datasets ({len(evaluations)}), oldest first:")
            for e in evaluations:
                print("  " + e.summary())
    if rec is run:
        trainings = run.trainings()
        print(f"\nTrainings ({len(trainings)}), oldest first:")
        for t in trainings:
            print("  " + t.summary())


if __name__ == "__main__":
    main()
