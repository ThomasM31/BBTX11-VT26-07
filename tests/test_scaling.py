"""Standardizing a generalisation cohort with the training data's scaler
(preprocessing/preprocess.py, Training.scaler_file) and how the report tells the two
scalings apart.

    python tests/test_scaling.py      (or pytest tests/)
"""
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import anndata as ad
import joblib
import numpy as np
import pandas as pd
import scanpy as sc

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "preprocessing")]

import preprocess as pre  # noqa: E402
from bbtx import Project  # noqa: E402
from bbtx.report import Generalization, _name_cohorts  # noqa: E402

GENES = [f"G{i}" for i in range(12)]


def _cells(n_subjects: int = 8, seed: int = 0) -> ad.AnnData:
    rng = np.random.default_rng(seed)
    subjects = np.repeat([f"S{i}" for i in range(n_subjects)], 20)
    X = rng.poisson(rng.uniform(0.5, 5, len(GENES)), (len(subjects), len(GENES))).astype(np.float32)
    obs = pd.DataFrame({"subject": subjects, "label": "AD"},
                       index=[f"c{i}" for i in range(len(subjects))])
    return ad.AnnData(X=X, obs=obs, var=pd.DataFrame(index=GENES))


def _train_file(folder: Path, name: str = "Mic_combined") -> tuple[Path, object]:
    """A train file made as preprocess_full.ipynb makes it; returns it and its scaler."""
    train = pre.aggregate_to_pseudobulk(_cells(), bulk_by="mean")
    sc.pp.normalize_total(train, target_sum=1e4)
    sc.pp.log1p(train)
    train, scaler = pre.standardize(train)
    path = folder / f"{name}_train_preprocessed.h5ad"
    sc.write(path, train)
    return path, scaler


def test_rebuild_matches_the_preprocessing():
    path, scaler = _train_file(Path(tempfile.mkdtemp()))
    rebuilt = pre.scaler_from_train_file(path)
    assert rebuilt["gene"].tolist() == GENES
    assert np.allclose(rebuilt["mean"], scaler.mean_)
    assert np.allclose(rebuilt["scale"], scaler.scale_)


def test_standardize_with_matches_genes_by_name():
    a = pre.aggregate_to_pseudobulk(_cells(seed=1), bulk_by="mean")
    sc.pp.log1p(a)
    expected, scaler = pre.standardize(a.copy())
    stats = pre.scaler_frame(scaler, GENES).sample(frac=1, random_state=0)  # another order
    reordered = a[:, GENES[::-1]].copy()
    out = pre.standardize_with(reordered, stats)
    assert np.allclose(out.to_df()[GENES].to_numpy(), expected.X, atol=1e-5)

    try:
        pre.standardize_with(a.copy(), stats[stats["gene"] != "G3"])
    except ValueError as e:
        assert "G3" in str(e)
    else:
        raise AssertionError("a gene without mean and scale must be refused")


def test_training_scaler_sources():
    project = Project.at(Path(tempfile.mkdtemp()))
    run = project.new_run("full_pipeline", "mg_200")
    _, scaler = _train_file(run.processed)
    training = run.new_training("binn", settings={"started_as": "261201_1000"})

    stats, source = pre.training_scaler(training, "Mic_combined")  # old run: rebuilt
    assert source.startswith("rebuilt from") and np.allclose(stats["mean"], scaler.mean_)

    pre.save_scaler(scaler, GENES, training.scaler_file("Mic_combined"))  # new run: saved
    stats, source = pre.training_scaler(training, "Mic_combined")
    assert source == "Mic_combined_scaler.csv" and np.allclose(stats["scale"], scaler.scale_)

    # HVG selection inside CV: the scaler in the training's artifacts, fit on the HVGs
    hvg = run.new_training("binn", settings={"started_as": "261201_1100", "n_hvgs": 5})
    hvgs = GENES[7:2:-1]
    fitted = pre.StandardScaler().fit(np.random.default_rng(2).normal(3, 2, (10, len(hvgs))))
    joblib.dump({"hvgs": hvgs, "scaler": fitted}, hvg.artifacts_file("Mic_combined"))
    stats, source = pre.training_scaler(hvg, "Mic_combined")
    assert source.endswith(".joblib") and stats["gene"].tolist() == hvgs
    assert np.allclose(stats["mean"], fitted.mean_)
    assert hvg.scaler_file("Mic_combined").parent == hvg.models


def test_report_names_both_scalings():
    def gen(dataset, scale_with):
        return Generalization(None, dataset, {}, True, scale_with)

    a = SimpleNamespace(gens=[gen("gse157827", "cohort"), gen("other", "cohort")])
    b = SimpleNamespace(gens=[gen("gse157827", "training")])
    _name_cohorts([a])  # one scaling: just the dataset, as before
    assert [g.cohort for g in a.gens] == ["gse157827", "other"]
    _name_cohorts([a, b])
    assert a.gens[0].cohort == "gse157827 · scaled on itself"
    assert b.gens[0].cohort == "gse157827 · scaled with training data"
    assert a.gens[1].cohort == "other"


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
    print("ok")
