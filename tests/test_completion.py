"""Tab completion of ids (bbtx/completion.py): which kind is offered where, and matching
on any part of the id.

    python tests/test_completion.py      (or pytest tests/)
"""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from bbtx.completion import complete, parse


def _root() -> Path:
    root = Path(tempfile.mkdtemp())
    run = root / "datasets/rosmap/runs/full_pipeline/mg_200/261201_100000_anna"
    (run / "trainings/261202_100000_anna_mito10/generalization/gse157827/261203_100000_anna").mkdir(parents=True)
    (run / "run.json").write_text("{}")
    (run / "trainings/261202_100000_anna_mito10/training.json").write_text("{}")
    (run / "trainings/261202_100000_anna_mito10/generalization/gse157827/261203_100000_anna"
     / "evaluation.json").write_text("{}")
    (root / "datasets/gse157827").mkdir(parents=True)
    return root


def test_kind_from_name():
    assert parse('TRAINING_ID = "mi') == ("mi", ("training",))
    assert parse('RESUME_TRAINING_ID = "') == ("", ("training",))
    assert parse('GEN_RUN_ID = "12') == ("12", ("run",))
    assert parse('RUN_PARAMS = "mg') == ("mg", ("params",))
    assert parse('GEN_DATASET = "') == ("", ("dataset",))
    assert parse('project.find_run(run_id="12') == ("12", ("run",))
    assert parse('IDS = ["a", "mi') == ("mi", ("training", "run", "evaluation"))


def test_not_an_id_position():
    assert parse("TRAINING_ID = None") is None
    assert parse('x = "done" + y') is None   # the string is closed
    assert parse('x = "') is None            # unknown kind and nothing typed


def test_shell_lines():
    assert parse("!python -m bbtx.report mito")[0] == "mito"
    assert parse("!python -m bbtx --run 12") == ("12", ("run",))
    assert parse("!python -m bbtx --tr") is None


def test_matches_any_part():
    root = _root()
    assert complete(root, 'TRAINING_ID = "MITO')[1][0][0] == "261202_100000_anna_mito10"
    assert [n for n, _ in complete(root, 'GEN_DATASET = "')[1]] == ["gse157827", "rosmap"]
    assert complete(root, 'EVAL_ID = "1203')[1][0][0] == "261203_100000_anna"
    assert complete(root, 'TRAINING_ID = "nothing')[1] == []


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
    print("ok")
