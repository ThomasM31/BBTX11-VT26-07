"""The Sankey's genes are the genes of the gene-level SHAP, and a node counts once.

    python tests/test_shap_flow.py      (or pytest tests/)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import torch

from bbtx.report import sankey_flows
from bbtx.shap_flow import check_top_genes, node_flows, top_nodes


def _layered() -> pd.DataFrame:
    """HUB feeds 4 pathways with a small weight; SOLO feeds 1 with a larger one."""
    rows = [("HUB", f"P{j}", 0.1, 0) for j in range(4)] + [("SOLO", "P0", 0.3, 0),
                                                             ("MINOR", "P1", -0.05, 0)]
    rows += [(f"P{j}", "OUT", 0.2 - 0.04 * j, 1) for j in range(4)]
    return pd.DataFrame([{"Source": s, "Target": t, "SHAP_Weight": w,
                          "Source_Layer": l, "Target_Layer": l + 1} for s, t, w, l in rows])


def test_node_counts_once():
    d = node_flows(_layered())
    per_node = d.groupby("Source")["flow"].sum()
    assert np.isclose(per_node["HUB"], 0.1) and np.isclose(per_node["SOLO"], 0.3)
    # before: HUB summed to 0.4 over its 4 edges and outranked SOLO
    assert top_nodes(_layered(), 1)[0] == ["SOLO"]


def test_gene_column_follows_gene_shap():
    genes = pd.Series({"MINOR": 0.9, "HUB": 0.5, "SOLO": 0.1})
    assert top_nodes(_layered(), 2, genes)[0] == ["MINOR", "HUB"]
    assert check_top_genes(_layered(), genes, 2) == ([], [])

    gene_shap = pd.DataFrame({"gene": genes.index, "importance": genes.values,
                              "direction": [-0.5, 0.2, 0.0]})
    nodes, links = sankey_flows(_layered(), 2, gene_shap)
    layer0 = nodes[nodes["layer"] == 0].set_index("node")
    assert {"MINOR", "HUB"} <= set(layer0.index) and "SOLO" not in layer0.index
    assert np.isclose(layer0.at["MINOR", "weight"], -0.5)       # coloured by direction
    assert np.isclose(layer0.at["MINOR", "value"], 0.9 / 1.5)   # share of the gene layer
    assert np.isclose(links.groupby(links["source"].map(lambda k: k[1]))["value"].sum(), 1).all()


def test_edge_importance_splits_the_node():
    df = _layered()
    df["Node_Importance"] = df["SHAP_Weight"].abs() * 2
    df["Edge_Importance"] = [1, 3, 0, 0, 1, 1, 1, 1, 1, 1]
    d = node_flows(df).query("Source == 'HUB'")
    assert np.allclose(d["flow"], [0.05, 0.15, 0, 0])


def test_layerwise_edges_add_up():
    """The signed edge terms of a node sum to its activation x gradient, so the
    stored Edge_Importance is at least the Node_Importance, and the table has every
    mask edge."""
    from binn.binn_model import BINN
    from shap_analysis.shap_utilities import layerwise_shap

    torch.manual_seed(0)
    genes, paths = ["G0", "G1", "G2"], ["P0", "P1"]
    df0 = pd.DataFrame([[1, 0], [1, 1], [0, 1]], index=genes, columns=paths)
    df1 = pd.DataFrame([[1], [1]], index=paths, columns=["out"])
    masks = {"df0": df0, "df1": df1}
    tmasks = [torch.tensor(m.to_numpy().T, dtype=torch.float32) for m in (df0, df1)]
    model = BINN(3, [2, 1], tmasks, dropout=0.0)
    x = torch.randn(20, 3)
    out = layerwise_shap(model, x, x, masks, "cpu")

    assert len(out) == int(df0.to_numpy().sum() + df1.to_numpy().sum())
    assert {"Node_Importance", "Edge_Importance"} <= set(out.columns)
    g = out[out["Source_Layer"] == 0].groupby("Source")
    assert (g["Edge_Importance"].sum() >= g["Node_Importance"].first() - 1e-6).all()
    # G0 has a single edge: its edge term is its whole attribution
    g0 = out[out["Source"] == "G0"].iloc[0]
    assert np.isclose(g0["Edge_Importance"], g0["Node_Importance"], rtol=1e-4)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
