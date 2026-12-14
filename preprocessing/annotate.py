"""Cell type annotation of an external cohort by label transfer from ROSMAP.

A CellTypist model is trained on a subsample of ROSMAP cells, labelled with the
major cell types the BINNs are trained on (``major_cell_type`` in
``data_information/Cell_types.csv``: Exc, Inh, Ast, Oli, OPC, Mic, ...), and then
predicts a major cell type for every cell of the cohort. Predictions are smoothed
over clusters of the cohort (CellTypist's majority voting); cells whose probability
for the cluster's label is low are marked ``Unassigned`` and are left out of the
per-cell-type data (they still count for ``all_cells_combined``).

Used by ``preprocess_generalize.ipynb``.
"""
from __future__ import annotations

from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc

UNASSIGNED = "Unassigned"
ALL_CELLS = "all_cells"

# canonical markers of the major cell types, for checking the labels by eye
MARKERS = {
    "Exc": ["SLC17A7", "SATB2", "RBFOX3"],
    "Inh": ["GAD1", "GAD2"],
    "Ast": ["AQP4", "GFAP", "SLC1A2"],
    "Oli": ["MBP", "MOBP", "PLP1"],
    "OPC": ["PDGFRA", "VCAN"],
    "Mic": ["CSF1R", "P2RY12", "C3"],
    "End": ["CLDN5", "FLT1"],
}


def load_major_map(cell_types_csv: Path) -> dict[str, str]:
    """High-resolution cell type -> major cell type, from ``Cell_types.csv``."""
    df = pd.read_csv(cell_types_csv, skipinitialspace=True)
    df.columns = df.columns.str.strip()
    return dict(zip(df["cell_type_high_resolution"].str.strip(),
                    df["major_cell_type"].str.strip()))


def majors_of(cell_type: str) -> list[str] | None:
    """The major cell types a model's data is made of: ``"Inh_Exc_combined"`` ->
    ``["Inh", "Exc"]``. None for ``all_cells_combined`` (every cell)."""
    name = cell_type.removesuffix("_combined")
    return None if name == ALL_CELLS else name.split("_")


def _major_labels(obs: pd.DataFrame, file_stem: str, major_map: dict[str, str]) -> pd.Series:
    """Major cell type of each cell of one ROSMAP file."""
    if "major_cell_type" in obs:
        return obs["major_cell_type"].astype(str)
    if "cell_type_high_resolution" in obs:
        high = obs["cell_type_high_resolution"].astype(str).str.strip()
        unknown = sorted(set(high) - set(major_map))
        if unknown:
            raise ValueError(f"{file_stem}: high-resolution cell types not in Cell_types.csv: "
                             + ", ".join(unknown[:10]))
        return high.map(major_map)
    # a file of one cell type, e.g. Ast_combined.h5ad
    majors = majors_of(file_stem)
    if majors and len(majors) == 1:
        return pd.Series(majors[0], index=obs.index)
    raise ValueError(f"{file_stem}: no 'major_cell_type' or 'cell_type_high_resolution' column, "
                     "and the file name does not name a single cell type")


def build_reference(raw_dir: Path, files: list[str], major_map: dict[str, str],
                    cells_per_type: int = 3000, seed: int = 0) -> ad.AnnData:
    """At most ``cells_per_type`` cells of each major cell type from the ROSMAP files,
    raw counts, with ``obs['major_cell_type']``. Files are read backed, so only the
    sampled cells are loaded."""
    rng = np.random.default_rng(seed)
    labels_all = []
    for f in files:
        backed = ad.read_h5ad(raw_dir / f, backed="r")
        labels = _major_labels(backed.obs, Path(f).stem, major_map)
        labels_all.append(pd.DataFrame({"file": f, "pos": np.arange(len(labels)),
                                        "major_cell_type": labels.to_numpy()}))
        backed.file.close()
    labels_all = pd.concat(labels_all, ignore_index=True)
    print("ROSMAP cells per major cell type:\n"
          + labels_all["major_cell_type"].value_counts().to_string() + "\n")

    # the same number of cells of each type (or all of a rare one), over all files
    picked = (labels_all.iloc[rng.permutation(len(labels_all))]
              .groupby("major_cell_type").head(cells_per_type))

    parts = []
    for f, sel in picked.groupby("file"):
        backed = ad.read_h5ad(raw_dir / f, backed="r")
        sel = sel.sort_values("pos")
        part = backed[sel["pos"].to_numpy()].to_memory()
        backed.file.close()
        part.obs = pd.DataFrame({"major_cell_type": sel["major_cell_type"].to_numpy()},
                                index=part.obs_names)
        parts.append(part)
    ref = ad.concat(parts, join="inner", index_unique="-")
    print(f"Reference: {ref.n_obs} cells, {ref.n_vars} genes\n"
          + ref.obs["major_cell_type"].value_counts().to_string() + "\n")
    return ref


def _log_normalized(adata: ad.AnnData) -> ad.AnnData:
    """A copy, normalized to 10,000 counts per cell and log1p: what CellTypist expects."""
    out = ad.AnnData(X=adata.X.copy(), obs=adata.obs[[]].copy(), var=adata.var[[]].copy())
    sc.pp.normalize_total(out, target_sum=1e4)
    sc.pp.log1p(out)
    return out


def train_model(reference: ad.AnnData, top_genes: int = 300, alpha: float = 0.1, seed: int = 0):
    """A CellTypist model predicting ``major_cell_type``, trained on the reference
    (raw counts). Two rounds: all genes, then the ``top_genes`` most informative
    genes of each cell type. ``alpha``: L2 regularization of the SGD logistic
    regression. CellTypist's default (1e-4) gives probabilities of almost only 0 or 1,
    which makes the confidence threshold in ``annotate`` meaningless; 0.1 gives graded
    probabilities."""
    import celltypist

    ref = _log_normalized(reference)
    ref.obs["major_cell_type"] = reference.obs["major_cell_type"].to_numpy()
    np.random.seed(seed)
    model = celltypist.train(ref, labels="major_cell_type", feature_selection=True,
                             top_genes=top_genes, n_jobs=-1,
                             # SGD: CellTypist's plain logistic regression passes
                             # multi_class, which scikit-learn >= 1.8 no longer accepts
                             use_SGD=True, mini_batch=True, alpha=alpha,
                             details="ROSMAP major cell types (bbtx)")
    print(f"Model: {len(model.cell_types)} cell types, {len(model.features)} genes\n")
    return model


def annotate(adata: ad.AnnData, model, min_confidence: float = 0.5) -> pd.DataFrame:
    """Predict the major cell type of every cell of ``adata`` (raw counts).

    Returns one row per cell (same order as ``adata``): ``predicted`` (per cell),
    ``majority`` (the label of its cluster), ``confidence`` (the cell's probability
    for the cluster's label) and ``cell_type``: the cluster's label, or
    ``Unassigned`` when ``confidence < min_confidence``.
    """
    import celltypist

    query = _log_normalized(adata)
    found = query.var_names.isin(model.features)
    print(f"{int(found.sum())} of {len(model.features)} model genes found in the cohort")
    if found.sum() < 0.5 * len(model.features):
        raise ValueError("Fewer than half of the model's genes are in the cohort: "
                         "check that both use gene symbols")

    res = celltypist.annotate(query, model=model, majority_voting=True)
    labels = res.predicted_labels
    prob = res.probability_matrix
    majority = labels["majority_voting"].astype(str).to_numpy()
    # probability of the cluster's label (best match: one-vs-rest, each in [0, 1])
    col = pd.Index(prob.columns).get_indexer(majority)
    confidence = prob.to_numpy()[np.arange(len(prob)), col]

    out = pd.DataFrame({"predicted": labels["predicted_labels"].astype(str).to_numpy(),
                        "majority": majority,
                        "over_clustering": labels["over_clustering"].astype(str).to_numpy(),
                        "confidence": confidence}, index=adata.obs_names)
    out["cell_type"] = np.where(out["confidence"] >= min_confidence, out["majority"], UNASSIGNED)
    n_un = int((out["cell_type"] == UNASSIGNED).sum())
    print(f"Unassigned (confidence < {min_confidence}): {n_un} of {len(out)} cells "
          f"({n_un / len(out):.1%})\n")
    print(out["cell_type"].value_counts().to_string() + "\n")
    return out


def marker_dotplot(adata: ad.AnnData, labels: pd.Series, save_to: Path) -> None:
    """Dotplot of the canonical markers by assigned cell type, saved to ``save_to``.
    A clean diagonal means the labels agree with the markers."""
    markers = {t: [g for g in genes if g in adata.var_names] for t, genes in MARKERS.items()}
    markers = {t: g for t, g in markers.items() if g}
    # normalized by each cell's total over all genes, as for the annotation
    totals = np.asarray(adata.X.sum(axis=1)).ravel()
    q = adata[:, sorted({g for gs in markers.values() for g in gs})]
    X = q.X.toarray() if hasattr(q.X, "toarray") else np.asarray(q.X)
    X = np.log1p(X / np.maximum(totals, 1)[:, None] * 1e4)
    q = ad.AnnData(X=X.astype(np.float32), var=pd.DataFrame(index=q.var_names))
    q.obs["cell_type"] = pd.Categorical(labels.to_numpy())
    dp = sc.pl.dotplot(q, markers, groupby="cell_type", standard_scale="var",
                       show=False, return_fig=True)
    dp.savefig(save_to, bbox_inches="tight")


def expresses_all(adata: ad.AnnData, genes: list[str]) -> np.ndarray:
    """Cells with at least one count of every gene in ``genes`` (False for all cells if
    a gene is missing): e.g. ``["CLDN5", "FLT1"]`` for endothelial-like cells."""
    if not all(g in adata.var_names for g in genes):
        return np.zeros(adata.n_obs, dtype=bool)
    X = adata[:, genes].X
    X = X.toarray() if hasattr(X, "toarray") else np.asarray(X)
    return (X > 0).all(axis=1)


def write_cell_type_files(adata: ad.AnnData, annotation: pd.DataFrame, raw_dir: Path,
                          groups: dict[str, list[str] | None], provenance: dict,
                          overwrite: bool = False) -> dict[str, int]:
    """Write one raw-count file per group of major cell types to ``raw_dir``, named like
    the ROSMAP ones: ``{"Ast_combined": ["Ast"], "Inh_Exc_combined": ["Inh", "Exc"],
    "all_cells_combined": None}``; None = every assigned cell (no ``Unassigned``).

    The cells get ``obs['major_cell_type']`` and ``obs['annotation_confidence']``;
    ``provenance`` (e.g. the annotation run) is stored in ``uns['annotation']``.
    Returns the number of cells per file."""
    files = {name: raw_dir / f"{name}.h5ad" for name in groups}
    existing = [f.name for f in files.values() if f.exists()]
    if existing and not overwrite:
        raise FileExistsError(f"Already in {raw_dir}: {', '.join(existing)}. "
                              "Set OVERWRITE = True to replace them.")
    labels = annotation["cell_type"].reindex(adata.obs_names)
    assigned = (labels != UNASSIGNED).to_numpy()
    n_cells = {}
    for name, majors in groups.items():
        keep = assigned if majors is None else labels.isin(majors).to_numpy()
        part = adata[keep].copy()
        part.obs["major_cell_type"] = labels[keep].to_numpy()
        part.obs["annotation_confidence"] = annotation["confidence"].reindex(
            part.obs_names).to_numpy()
        part.uns["annotation"] = provenance
        part.write_h5ad(files[name], compression="gzip")
        n_cells[name] = int(part.n_obs)
        print(f"{files[name].name}: {part.n_obs} cells")
        del part
    return n_cells
