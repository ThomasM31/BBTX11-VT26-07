"""Node and edge importance of a layered SHAP table, shared by the Sankey plots and the report.

A layered table (``shap/shap_explanation_layered_<cell_type>.pkl``, from
shap_analysis.shap_utilities.layerwise_shap) has one row per mask edge: Source, Target,
Source_Layer, Target_Layer and SHAP_Weight, the source node's signed weight repeated on
each of its edges. Tables written since the node/edge columns were added also carry

    Node_Importance  mean over patients of |activation x gradient| of the source node
    Edge_Importance  mean over patients of |a_i * W_ji * d out / d z_j|, the part of the
                     source's attribution that passes through this edge

``node_flows`` turns either kind into one importance per node and a flow per edge whose
flows add up to the node's importance, so a node counts once however many pathways it
feeds. With ``gene_importance`` the genes (layer 0) take the gene-level SHAP instead
(mean |SHAP| from real_shap_values_<cell_type>.csv), so the genes of a Sankey are the
genes of the gene-level SHAP plots.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

LAYERED_COLUMNS = {"Source", "Target", "SHAP_Weight", "Source_Layer", "Target_Layer"}


def gene_importance(shap_values: pd.DataFrame) -> pd.Series:
    """Mean |SHAP| per gene from a patients x genes SHAP table, largest first."""
    return shap_values.abs().mean().sort_values(ascending=False)


def read_gene_importance(shap_dir: Path, cell_type: str) -> pd.Series | None:
    path = Path(shap_dir) / f"real_shap_values_{cell_type}.csv"
    return gene_importance(pd.read_csv(path)) if path.exists() else None


def node_flows(df: pd.DataFrame, gene_importance: pd.Series | None = None) -> pd.DataFrame:
    """The layered table with two added columns.

    node_importance  the source node's importance (one value per node)
    flow             the edge's share of it; the flows of a node sum to its importance
    """
    d = df.copy()
    if "Node_Importance" in d.columns:
        d["node_importance"] = d["Node_Importance"].abs()
    else:  # tables from before Node_Importance: |mean activation x gradient|
        d["node_importance"] = d["SHAP_Weight"].abs()
    if gene_importance is not None:
        genes = d["Source_Layer"] == 0
        d.loc[genes, "node_importance"] = (d.loc[genes, "Source"].map(gene_importance)
                                           .fillna(0.0).to_numpy())

    raw = d["Edge_Importance"].abs() if "Edge_Importance" in d.columns else pd.Series(1.0, d.index)
    key = [d["Source"], d["Source_Layer"]]
    total = raw.groupby(key).transform("sum")
    degree = raw.groupby(key).transform("size")
    share = (raw / total).where(total > 0, 1.0 / degree)  # no edge signal: split evenly
    d["flow"] = d["node_importance"] * share
    return d


def node_table(df: pd.DataFrame, gene_importance: pd.Series | None = None) -> pd.DataFrame:
    """One row per source node: node, layer, weight (signed), importance; largest first."""
    d = node_flows(df, gene_importance)
    nodes = (d.groupby(["Source", "Source_Layer"], as_index=False)
              .agg(weight=("SHAP_Weight", "first"), importance=("node_importance", "first"))
              .rename(columns={"Source": "node", "Source_Layer": "layer"}))
    return nodes.sort_values("importance", ascending=False).reset_index(drop=True)


def top_nodes(df: pd.DataFrame, n_top: int, gene_importance: pd.Series | None = None
              ) -> dict[int, list[str]]:
    """The n_top most important source nodes of every layer, most important first."""
    nodes = node_table(df, gene_importance)
    return {int(layer): list(g["node"].head(n_top)) for layer, g in nodes.groupby("layer")}


def check_top_genes(df: pd.DataFrame, gene_importance: pd.Series, n_top: int,
                    ) -> tuple[list[str], list[str]]:
    """Genes in the top n_top of the gene-level SHAP but not of the Sankey's gene column,
    and the reverse. Both empty when the two agree."""
    sankey = set(top_nodes(df, n_top, gene_importance).get(0, []))
    genes = set(gene_importance.index[:n_top])
    return sorted(genes - sankey), sorted(sankey - genes)
