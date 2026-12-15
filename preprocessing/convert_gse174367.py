"""Convert GSE174367 (Morabito et al. 2021, prefrontal cortex snRNA-seq) into one h5ad
laid out like GSE157827_merged.h5ad, the input of annotate_generalize.ipynb.

Input, in datasets/gse174367/raw/ (as downloaded from GEO; a file may also sit in a
folder of the same name):
    GSE174367_snRNA-seq_filtered_feature_bc_matrix.h5   10x counts, all 18 samples
    GSE174367_snRNA-seq_cell_meta.csv                   the authors' cells and metadata

Output: datasets/gse174367/raw/GSE174367_merged.h5ad
    X     raw counts (int), cells x genes, genes by symbol (made unique)
    obs   sample_id, subject, batch, AD_status (1 = AD, 0 = Control), and the authors'
          braak (Tangle.Stage), plaque_stage, age, sex, pmi, rin, author_cell_type,
          author_cluster
    var   gene_ids (Ensembl, without version)

Only the cells in the authors' metadata are kept: those that passed their QC.

Usage (from the repo root):
    python preprocessing/convert_gse174367.py --location workstation_user
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import scanpy as sc

from bbtx import Project

DATASET = "gse174367"
MATRIX = "GSE174367_snRNA-seq_filtered_feature_bc_matrix.h5"
META = "GSE174367_snRNA-seq_cell_meta.csv"
OUTPUT = "GSE174367_merged.h5ad"
AD_STATUS = {"AD": 1, "Control": 0}


def find_input(raw: Path, name: str) -> Path:
    """``raw/name``, or ``raw/name/name`` when the download put the file in a folder."""
    for p in (raw / name, raw / name / name):
        if p.is_file():
            return p
    raise FileNotFoundError(f"{name} not found in {raw}")


def stage_number(s: pd.Series) -> pd.Series:
    """'Stage 6' -> 6; missing stays missing."""
    return pd.to_numeric(s.str.extract(r"(\d+)")[0], errors="coerce").astype("Int64")


def convert(raw: Path, overwrite: bool = False) -> Path:
    out = raw / OUTPUT
    if out.exists() and not overwrite:
        raise FileExistsError(f"{out} exists: pass --overwrite to replace it")

    adata = sc.read_10x_h5(find_input(raw, MATRIX))  # var_names = symbols, var['gene_ids']
    adata.var_names_make_unique()                     # ~1.6k symbols repeat
    adata.var["gene_ids"] = adata.var["gene_ids"].str.split(".").str[0]
    adata.var = adata.var[["gene_ids"]]

    meta = pd.read_csv(find_input(raw, META)).set_index("Barcode")
    missing = meta.index.difference(adata.obs_names)
    if len(missing):
        raise ValueError(f"{len(missing)} metadata cells are not in the matrix")
    print(f"{adata.n_obs} cells in the matrix, {len(meta)} kept (passed the authors' QC)")
    adata = adata[meta.index].copy()

    unknown = set(meta["Diagnosis"]) - set(AD_STATUS)
    if unknown:
        raise ValueError(f"Unknown diagnoses: {unknown}")
    adata.obs = pd.DataFrame({
        "sample_id": meta["SampleID"].astype(str),
        "subject": meta["SampleID"].astype(str),
        "batch": meta["Batch"].astype(str),
        "AD_status": meta["Diagnosis"].map(AD_STATUS).astype(int),
        "braak": stage_number(meta["Tangle.Stage"]),
        "plaque_stage": meta["Plaque.Stage"].str.replace("Stage ", "", regex=False),
        "age": meta["Age"],
        "sex": meta["Sex"],
        "pmi": meta["PMI"],
        "rin": meta["RIN"],
        "author_cell_type": meta["Cell.Type"],
        "author_cluster": meta["cluster"],
    }, index=meta.index)
    for col in ("sample_id", "subject", "batch", "plaque_stage", "sex",
                "author_cell_type", "author_cluster"):
        adata.obs[col] = adata.obs[col].astype("category")
    adata.X = adata.X.astype(np.int32)  # 10x counts; read_10x_h5 gives float32
    adata.uns["source"] = {"geo": "GSE174367", "matrix": MATRIX, "metadata": META}

    subjects = adata.obs.drop_duplicates("subject")
    print(f"{adata.n_obs} cells x {adata.n_vars} genes, {len(subjects)} subjects:")
    print(subjects.groupby("AD_status")["subject"].count()
          .rename(index={1: "AD", 0: "Control"}).to_string())
    print(adata.obs["author_cell_type"].value_counts().to_string())

    adata.write_h5ad(out, compression="gzip")
    print(f"Wrote {out}")
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--location", default=None,
                        help="name from bbtx/locations.py or a data root; "
                             "default: BBTX_DATA_ROOT / BBTX_LOCATION")
    parser.add_argument("--overwrite", action="store_true",
                        help=f"replace an existing {OUTPUT}")
    args = parser.parse_args()
    convert(Project.at(args.location, DATASET).raw, overwrite=args.overwrite)
