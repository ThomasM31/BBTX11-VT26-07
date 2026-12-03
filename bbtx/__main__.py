"""Show where the project's files are and which runs exist.

    python -m bbtx                                   # layout + all runs
    python -m bbtx --variant full_pipeline           # only runs of one pipeline
    python -m bbtx --run full_pipeline mg_200_mc_200_mhvg1000 [RUN_ID]
                                                     # folders + run.json of one run
                                                     # (latest finished if no RUN_ID)
"""

import argparse
import json

from bbtx.paths import DEFAULT_DATASET, Project


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--location", help="name from bbtx/locations.py or a path "
                                           "(default: BBTX_DATA_ROOT / BBTX_LOCATION)")
    parser.add_argument("--dataset", default=DEFAULT_DATASET)
    parser.add_argument("--variant", help="only list runs of this variant")
    parser.add_argument("--run", nargs="+", metavar="ARG",
                        help="VARIANT PARAMS [RUN_ID]: show one run")
    args = parser.parse_args()

    project = Project.at(args.location, args.dataset)

    if args.run:
        variant, params, *rest = args.run + ([] if len(args.run) > 1 else ["default"])
        run = project.find_run(variant, params, rest[0] if rest else None, finished_only=False)
        print(run)
        print("\nrun.json:")
        print(json.dumps(run.info, indent=2))
        return

    print(project)
    runs = project.runs(args.variant)
    print(f"\nRuns ({len(runs)}), oldest first:")
    for run in runs:
        print("  " + run.summary())


if __name__ == "__main__":
    main()
