"""Compare trainings in one self-contained HTML report, to share with collaborators.

    python -m bbtx.report                              # every training that logged results
    python -m bbtx.report TRAINING_ID [TRAINING_ID ...]  # these trainings, in this order
    python -m bbtx.report --run RUN_ID                 # every training on one run
    python -m bbtx.report --latest 4                   # the 4 newest trainings with results
    python -m bbtx.report ... --cell-types test1_combined test2_combined
    python -m bbtx.report ... --title "BINN vs SVM, December" --summary takeaways.md

The report is a single .html file (charts are inline SVG, no internet needed), written to
``<dataset>/figures/reports/`` unless ``--out`` is given. Open it in any browser, or
attach it to an e-mail / Teams message.

What goes in, per training and cell type:
  * the record: label, note, notes, who / when / which commit, settings, hyperparameters
  * cross-validation scores (logged in training.json) and held-out test metrics
    (computed from the ``*_test_results_*.csv`` predictions: ROC AUC, average precision,
    balanced accuracy, F1, MCC, confusion matrix, ROC curve)
  * generalisation: every evaluation of the training on another dataset
  * SHAP: top genes (``shap/real_shap_values_<cell_type>.csv``) and top pathways per BINN
    layer (``shap/shap_explanation_layered_<cell_type>.pkl``), a Sankey of the SHAP flow
    from genes through the layers to the output (same file, built like
    shap_analysis/plot_sankey.py), and how the ranks compare across trainings

``--summary FILE``: a text file with your own takeaways, shown at the top. Blank lines
separate paragraphs; lines starting with "- " become bullet points.
"""

from __future__ import annotations

import argparse
import base64
import html
import math
import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from bbtx import provenance
from bbtx.locations import REPO_ROOT
from bbtx.paths import DEFAULT_DATASET, Evaluation, Project, Training
from bbtx.shap_flow import LAYERED_COLUMNS, check_top_genes, node_flows, node_table, top_nodes

TOP_GENES = 10
TOP_PATHWAYS = 10
SANKEY_TOP = 8  # nodes per layer in the Sankey; the rest merge into "other"
HEATMAP_ROWS = 20
N_RESAMPLE = 2000  # bootstrap / permutation draws for AUC confidence intervals and p-values
TOP_K = 20  # size of the top sets compared between trainings (Jaccard overlap)
RANK_DEPTH = {"genes": 75, "pathways": 50}  # ranks deeper than this show as "not in top"

CV_KEYS = [  # (mean key, std key, fold-scores key, label) as logged by the pipelines
    # ROC AUC per outer fold, logged whatever the tuning metric was: preferred, so trainings
    # tuned on accuracy compare with the rest. Older records only have nested_cv_* (below),
    # which is in the training's eval_metric
    ("nested_auc_mean", "nested_auc_std", "outer_aucs", "nested CV"),
    ("nested_cv_mean", "nested_cv_std", "outer_scores", "nested CV"),
    ("cv_score_mean", "cv_score_std", None, "CV"),
    ("cv_mean", "cv_std", "cv_scores", "CV"),
]
HP_KEYS = ["hp_lr", "hp_weight_decay", "hp_dropout", "hp_epochs", "final_epochs",
           "cv_best_epoch", "hp_cv_score", "n_genes"]
SETTING_KEYS = ["folds_outer", "folds_inner", "max_epochs", "n_trials", "n_hvgs",
                "batch_size", "n_layers", "train_size", "eval_metric"]


def esc(value) -> str:
    return html.escape(str(value), quote=True)


def fmt(value, digits: int = 3) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "–"
    if isinstance(value, (int, np.integer)):
        return str(value)
    if isinstance(value, (float, np.floating)):
        if value != 0 and (abs(value) < 1e-3 or abs(value) >= 1e5):
            return f"{value:.2e}"
        return f"{value:.{digits}f}"
    return str(value)


# =========================================================================== data

# how a cohort was standardized (its run's settings["scale_with"]): runs made before the
# setting existed were standardized on the cohort itself
SCALINGS = {"cohort": "scaled on itself", "training": "scaled on training data"}


@dataclass
class Generalization:
    evaluation: Evaluation
    dataset: str
    metrics: dict
    finished: bool
    scale_with: str = "cohort"
    prediction_file: Path | None = None
    metrics_cal: dict = field(default_factory=dict)   # metrics after temperature scaling
    # what charts and tables group by: the dataset, plus its scaling where evaluations of
    # both kinds are shown (set by collect, see _name_cohorts)
    cohort: str = ""

    def __post_init__(self):
        self.cohort = self.cohort or self.dataset

    @property
    def scaling(self) -> str:
        return SCALINGS.get(self.scale_with, f"scaled with {self.scale_with}")


@dataclass
class Entry:
    """One training on one cell type."""

    training: Training
    cell_type: str
    logged: dict
    color: int = 0                       # palette slot of the training, 0 = gray
    cv_kind: str = ""
    cv_metric: str = "roc_auc"           # the metric of cv_mean / folds
    cv_mean: float = math.nan
    cv_std: float = math.nan
    folds: list[float] = field(default_factory=list)
    test: dict = field(default_factory=dict)       # metrics from the predictions file
    prediction_file: Path | None = None
    gens: list[Generalization] = field(default_factory=list)
    gene_shap: pd.DataFrame | None = None          # gene, importance, direction
    pathway_shap: pd.DataFrame | None = None       # node, layer, weight, importance
    layered: pd.DataFrame | None = None            # shap_explanation_layered edges
    # temperature scaling (see calibrate): T fitted on the nested CV out-of-fold predictions,
    # and the test metrics with the scaled probabilities; None where not fitted
    temperature: float | None = None
    oof_file: Path | None = None
    test_cal: dict = field(default_factory=dict)

    @property
    def cv_is_auc(self) -> bool:
        return self.cv_metric == "roc_auc" and not math.isnan(self.cv_mean)

    @property
    def cv_auc(self) -> float:
        """The CV estimate of the ROC AUC: the number to compare trainings by."""
        return self.cv_mean if self.cv_is_auc else math.nan

    @property
    def oof(self) -> tuple[float, list | None]:
        """Pooled out-of-fold AUC of a nested CV and its 95% bootstrap interval."""
        return _num(self.logged.get("oof_auc")), self.logged.get("oof_auc_ci")

    @property
    def reference_auc(self) -> tuple[float, str]:
        """The training's own AUC to hold an external AUC against: the CV estimate when
        there is one, else the single held-out split."""
        if self.cv_is_auc:
            return self.cv_auc, f"{self.cv_kind} AUC"
        return self.test_auc, "test AUC"

    @property
    def test_auc(self) -> float:
        auc = self.test.get("roc_auc")
        return auc if auc is not None else _num(self.logged.get("test_auc"))

    @property
    def auc_mismatch(self) -> bool:
        logged, computed = _num(self.logged.get("test_auc")), self.test.get("roc_auc")
        return (computed is not None and not math.isnan(logged) and not math.isnan(computed)
                and abs(logged - computed) > 1e-6)


def _num(value) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return math.nan


def _state(rec) -> str:
    info = rec.info
    if info.get("finished"):
        return "finished"
    return "failed" if info.get("failures") else "unfinished"


def _state_badge(state: str) -> str:
    """Only flag what is not done: finished is the normal case and gets no badge."""
    return "" if state == "finished" else _badge(state, state)


def _find_predictions(folder: Path, model: str, cell_type: str, started_as: str | None
                      ) -> Path | None:
    """``[<started_as>_]<model>_test_results_<cell_type>[_<params>].csv``."""
    if not folder.is_dir():
        return None
    pattern = re.compile(rf"(^|_){re.escape(model)}_test_results_{re.escape(cell_type)}(_.*)?\.csv$",
                         re.IGNORECASE)
    found = sorted(f for f in folder.glob("*.csv") if pattern.search(f.name))
    own = [f for f in found if started_as and f.name.startswith(started_as)]
    return (own or found or [None])[-1]


def _auc_rows(y: np.ndarray, s: np.ndarray) -> np.ndarray:
    """ROC AUC of every row of labels y against scores s (both k x n), ties averaged."""
    from scipy.stats import rankdata
    r = rankdata(s, axis=1)
    n_pos = y.sum(axis=1)
    n_neg = y.shape[1] - n_pos
    with np.errstate(invalid="ignore", divide="ignore"):
        return ((r * y).sum(axis=1) - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


def auc_uncertainty(y_true: np.ndarray, y_prob: np.ndarray, auc: float) -> dict:
    """95% bootstrap interval of the AUC, and a permutation p-value against chance."""
    rng = np.random.default_rng(0)  # the same numbers every time the report is made
    n = len(y_true)
    idx = rng.integers(0, n, (N_RESAMPLE, n))
    boot = _auc_rows(y_true[idx], y_prob[idx])
    boot = boot[~np.isnan(boot)]  # resamples with one class only
    perm = _auc_rows(rng.permuted(np.tile(y_true, (N_RESAMPLE, 1)), axis=1),
                     np.tile(y_prob, (N_RESAMPLE, 1)))
    return {"auc_ci": (float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5)))
            if len(boot) else None,
            "auc_p": float((1 + (perm >= auc).sum()) / (1 + N_RESAMPLE))}


def prediction_metrics(df: pd.DataFrame) -> dict:
    from sklearn import metrics as m

    y_true = df["y_true"].to_numpy().astype(int)
    y_prob = df["y_prob"].to_numpy().astype(float)
    y_pred = (y_prob >= 0.5).astype(int)
    both = len(np.unique(y_true)) == 2
    out = {
        "n": int(len(y_true)), "n_pos": int(y_true.sum()),
        "roc_auc": m.roc_auc_score(y_true, y_prob) if both else math.nan,
        "average_precision": m.average_precision_score(y_true, y_prob) if both else math.nan,
        "balanced_accuracy": m.balanced_accuracy_score(y_true, y_pred),
        "accuracy": m.accuracy_score(y_true, y_pred),
        "f1": m.f1_score(y_true, y_pred, zero_division=0),
        "mcc": m.matthews_corrcoef(y_true, y_pred),
        "cm": m.confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist(),
        # calibration: how far the probabilities are from the truth, not just their order
        "log_loss": m.log_loss(y_true, np.clip(y_prob, 1e-7, 1 - 1e-7), labels=[0, 1]),
        "brier": m.brier_score_loss(y_true, y_prob),
    }
    ids = df["subject"].astype(str).tolist() if "subject" in df.columns else [None] * len(y_true)
    out["points"] = list(zip(ids, y_true.tolist(), y_prob.tolist()))  # (subject, y_true, y_prob)
    if "subject" in df.columns:
        out["subjects"] = {str(sub): int(y) for sub, y in zip(df["subject"], y_true)}
        wrong = df.loc[y_pred != y_true, ["subject", "y_true", "y_prob"]]
        out["wrong"] = sorted(((str(r.subject), int(r.y_true), float(r.y_prob))
                               for r in wrong.itertuples()), key=lambda w: abs(w[1] - w[2]),
                              reverse=True)  # most confidently wrong first
    if both:
        out.update(auc_uncertainty(y_true, y_prob, out["roc_auc"]))
        fpr, tpr, _ = m.roc_curve(y_true, y_prob)
        out["roc"] = (fpr.tolist(), tpr.tolist())
    return out


def _read_df(path: Path | None) -> pd.DataFrame | None:
    """A predictions file with y_true and y_prob, or None."""
    if path is None:
        return None
    try:
        df = pd.read_csv(path)
        return df if {"y_true", "y_prob"} <= set(df.columns) else None
    except Exception as e:  # a broken file must not stop the whole report
        print(f"bbtx.report: could not read {path}: {e}", file=sys.stderr)
        return None


def _read_predictions(path: Path | None, temperature: float | None = None) -> dict:
    df = _read_df(path)
    if df is None:
        return {}
    try:
        return prediction_metrics(df if temperature is None else scale_predictions(df, temperature))
    except Exception as e:
        print(f"bbtx.report: could not read {path}: {e}", file=sys.stderr)
        return {}


# Trainings tuned by these metrics get a temperature fitted (see calibrate) and a switch in the
# report to show their probabilities with and without it
TEMPERATURE_FOR = ("accuracy",)


def _logit(p) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p))


def fit_temperature(y_true, y_prob) -> float:
    """The T that minimises the log loss of sigmoid(logit(p) / T): T > 1 softens
    overconfident probabilities. The order of the subjects, and so the AUC, stays the same,
    and so does the side of 0.5 each one is on. Searched in [0.05, 20]."""
    from scipy.optimize import minimize_scalar
    y, z = np.asarray(y_true, dtype=float), _logit(y_prob)

    def nll(log_t: float) -> float:
        s = z / math.exp(log_t)
        return float(np.mean(np.logaddexp(0, s) - y * s))   # binary cross-entropy, stable

    r = minimize_scalar(nll, bounds=(math.log(0.05), math.log(20)), method="bounded")
    return float(math.exp(r.x))


def scale_predictions(df: pd.DataFrame, temperature: float) -> pd.DataFrame:
    out = df.copy()
    out["y_prob"] = 1 / (1 + np.exp(-_logit(df["y_prob"]) / temperature))
    return out


def _find_oof(folder: Path, cell_type: str, started_as: str | None) -> Path | None:
    """``<started_as>_oof_predictions_<cell_type>[_<params>].csv`` of a nested CV."""
    if not folder.is_dir():
        return None
    pattern = re.compile(rf"(^|_)oof_predictions_{re.escape(cell_type)}(_.*)?\.csv$", re.IGNORECASE)
    found = sorted(f for f in folder.glob("*.csv") if pattern.search(f.name))
    own = [f for f in found if started_as and f.name.startswith(started_as)]
    return (own or found or [None])[-1]


def calibrate(e: "Entry", started_as: str | None) -> None:
    """Temperature scaling of one training x cell type: T is fitted on the out-of-fold
    predictions of its nested CV (every training subject predicted by a model that did not
    see it), never on the test split or a cohort, then applied to both."""
    e.oof_file = _find_oof(e.training.dir / "results", e.cell_type, started_as)
    df = _read_df(e.oof_file)
    if df is None or df["y_true"].nunique() < 2:
        return
    e.temperature = fit_temperature(df["y_true"].to_numpy(), df["y_prob"].to_numpy())
    e.test_cal = _read_predictions(e.prediction_file, e.temperature)
    for g in e.gens:
        computed = _read_predictions(g.prediction_file, e.temperature)
        if computed:
            g.metrics_cal = {**g.metrics, **computed}


def _gene_shap(folder: Path, cell_type: str) -> pd.DataFrame | None:
    shap_file = folder / f"real_shap_values_{cell_type}.csv"
    if not shap_file.exists():
        return None
    shap = pd.read_csv(shap_file)
    out = pd.DataFrame({"gene": shap.columns, "importance": shap.abs().mean().to_numpy()})
    expr_file = folder / f"real_expression_values_{cell_type}.csv"
    out["direction"] = math.nan
    if expr_file.exists():
        expr = pd.read_csv(expr_file)
        if list(expr.columns) == list(shap.columns) and len(expr) == len(shap) > 2:
            # does higher expression push the prediction towards class 1?
            with np.errstate(invalid="ignore", divide="ignore"):
                out["direction"] = [np.corrcoef(expr[g], shap[g])[0, 1] for g in shap.columns]
    return out.sort_values("importance", ascending=False).reset_index(drop=True)


def _layered(folder: Path, cell_type: str) -> pd.DataFrame | None:
    files = sorted(folder.glob(f"*shap_explanation_layered_{cell_type}*.pkl"))
    exact = folder / f"shap_explanation_layered_{cell_type}.pkl"
    path = exact if exact.exists() else (files[-1] if files else None)
    if path is None:
        return None
    df = pd.read_pickle(path)  # the project's own output
    return df if isinstance(df, pd.DataFrame) and LAYERED_COLUMNS <= set(df.columns) else None


def _pathway_shap(df: pd.DataFrame | None) -> pd.DataFrame | None:
    if df is None:
        return None
    nodes = node_table(df)  # the importance the Sankey ranks by
    nodes = nodes[nodes["layer"] >= 1]  # layer 0 = genes, shown from the gene-level SHAP
    return nodes.reset_index(drop=True)


def _cv(entry: Entry) -> None:
    for mean_key, std_key, folds_key, kind in CV_KEYS:
        if mean_key in entry.logged:
            entry.cv_kind = kind
            entry.cv_metric = ("roc_auc" if mean_key == "nested_auc_mean" else
                               entry.logged.get("eval_metric") or entry.logged.get("hp_metric")
                               or entry.training.settings.get("eval_metric") or "roc_auc")
            entry.cv_mean = _num(entry.logged.get(mean_key))
            entry.cv_std = _num(entry.logged.get(std_key))
            entry.folds = [_num(v) for v in entry.logged.get(folds_key) or []] if folds_key else []
            return


def _generalizations(training: Training, cell_type: str) -> list[Generalization]:
    out = []
    for ev in training.evaluations():
        logged = ev.results_by().get(cell_type)
        if logged is None:
            continue
        metrics = {k[len("gen_"):]: v for k, v in logged.items() if k.startswith("gen_")}
        metrics["n"] = logged.get("n_subjects")
        path = _find_predictions(ev.dir / "results", training.model, cell_type, None)
        computed = _read_predictions(path)
        metrics.update({k: v for k, v in computed.items() if v is not None})
        out.append(Generalization(ev, ev.dataset, metrics, bool(ev.info.get("finished")),
                                  _scale_with(ev), prediction_file=path))
    return out


def _scale_with(ev: Evaluation) -> str:
    """How the cohort data of an evaluation was standardized: "cohort" or "training"."""
    if ev.settings.get("scale_with"):
        return ev.settings["scale_with"]
    try:
        return ev.data_run.settings.get("scale_with") or "cohort"
    except Exception:  # its cohort run renamed or not copied
        return "cohort"


def _name_cohorts(entries: list[Entry]) -> None:
    """A dataset evaluated with more than one scaling becomes one cohort per scaling, e.g.
    "gse157827 · scaled on itself" and "gse157827 · scaled with training data", so charts
    and tables show them side by side instead of only the latest."""
    gens = [g for e in entries for g in e.gens]
    for dataset in {g.dataset for g in gens}:
        same = [g for g in gens if g.dataset == dataset]
        if len({g.scale_with for g in same}) > 1:
            for g in same:
                g.cohort = f"{dataset} · {g.scaling}"


def collect(trainings: list[Training], cell_types: list[str] | None) -> list[Entry]:
    entries = []
    slot = 0
    for training in trainings:
        results = training.results_by()
        names = [c for c in results if not cell_types or c in cell_types]
        if not names:
            continue
        slot += 1
        started_as = training.settings.get("started_as")
        for cell_type in names:
            e = Entry(training, cell_type, results[cell_type], color=slot if slot <= 8 else 0)
            _cv(e)
            e.prediction_file = _find_predictions(training.dir / "results", training.model,
                                                  cell_type, started_as)
            e.test = _read_predictions(e.prediction_file)
            e.gens = _generalizations(training, cell_type)
            if training.settings.get("eval_metric") in TEMPERATURE_FOR:
                calibrate(e, started_as)
            shap_dir = training.dir / "shap"
            if shap_dir.is_dir():
                e.gene_shap = _gene_shap(shap_dir, cell_type)
                e.layered = _layered(shap_dir, cell_type)
                e.pathway_shap = _pathway_shap(e.layered)
            entries.append(e)
    _name_cohorts(entries)
    return entries


def pathway_names(project: Project) -> dict[str, str]:
    for path in (project.reactome / "ReactomePathways.txt",
                 REPO_ROOT / "pathways" / "ReactomePathways.txt"):
        if path.exists():
            names = {}
            for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
                parts = line.split("\t")
                if len(parts) >= 2:
                    names[parts[0]] = parts[1]
            return names
    return {}


def training_name(t: Training, show_user: bool) -> str:
    """Its label, else "<MODEL> dd/mm HH:MM" (+ user when trainings come from several)."""
    tid = t.training_id
    m = re.match(r"(\d{2})(\d{2})(\d{2})_(\d{2})(\d{2})\d{2}_([^_]+)", tid)
    if t.info.get("label"):
        name = t.info["label"]
    elif m:
        name = f"{t.model.upper()} {m[3]}/{m[2]} {m[4]}:{m[5]}"
    else:
        name = tid
    if show_user and m and not t.info.get("label"):
        name += f" ({m[6]})"
    return name


# ====================================================================== SVG charts

class Svg:
    def __init__(self, width: int, height: int, label: str):
        self.w, self.h, self.parts = width, height, []
        self.label = label

    def add(self, s: str) -> None:
        self.parts.append(s)

    def __str__(self) -> str:
        return (f'<svg class="chart" viewBox="0 0 {self.w} {self.h}" width="{self.w}" '
                f'role="img" aria-label="{esc(self.label)}">' + "".join(self.parts) + "</svg>")


def _c(slot: int) -> str:
    return f'style="--c:var(--s{slot})"'


def _diamond(x: float, y: float, r: float) -> str:
    return f"M{x:.1f},{y - r:.1f} L{x + r:.1f},{y:.1f} L{x:.1f},{y + r:.1f} L{x - r:.1f},{y:.1f} Z"


def _auc_axis(svg: Svg, x0: float, w: float, y_top: float, y_bottom: float,
              lo: float = 0.0, hi: float = 1.0, title: str = "ROC AUC") -> None:
    ticks = [round(lo + i * (hi - lo) / 4, 3) for i in range(5)]
    for t in ticks:
        x = x0 + (t - lo) / (hi - lo) * w
        svg.add(f'<line class="grid" x1="{x:.1f}" x2="{x:.1f}" y1="{y_top}" y2="{y_bottom}"/>')
        svg.add(f'<text class="tick" x="{x:.1f}" y="{y_bottom + 16}" text-anchor="middle">{t:g}</text>')
    if lo < 0.5 < hi:
        x = x0 + (0.5 - lo) / (hi - lo) * w
        svg.add(f'<line class="chance" x1="{x:.1f}" x2="{x:.1f}" y1="{y_top}" y2="{y_bottom}"/>')
        svg.add(f'<text class="tick" x="{x + 4:.1f}" y="{y_top + 10}">chance</text>')
    svg.add(f'<text class="axis-title" x="{x0 + w / 2:.1f}" y="{y_bottom + 34}" '
            f'text-anchor="middle">{esc(title)}</text>')


def _dataset_of(cohort: str) -> str:
    """The dataset of a cohort name: "gse157827 · scaled on itself" -> "gse157827"."""
    return cohort.split(" · ")[0]


def _gen_tone(cohort: str, gen_datasets: list[str]) -> str:
    """CSS class of an external cohort, the same in every chart and card, by its dataset
    (both scalings of one dataset share it): first the light slate (g0), second taupe
    (g1); neutral, so they never look like a training's colour."""
    datasets = list(dict.fromkeys(_dataset_of(c) for c in gen_datasets))
    ds = _dataset_of(cohort)
    return f"g{datasets.index(ds) % 2}" if ds in datasets else ""


def _gen_mark(cx: float, cy: float, scale_with: str, cls: str, tip: str = "",
              r: float = 5) -> str:
    """The mark of an external AUC: + where the cohort was scaled on itself, x where it was
    scaled with the training data."""
    if scale_with == "training":
        d = (f"M{cx - r:.1f} {cy - r:.1f}L{cx + r:.1f} {cy + r:.1f}"
             f"M{cx - r:.1f} {cy + r:.1f}L{cx + r:.1f} {cy - r:.1f}")
    else:
        r *= 1.2  # a + looks smaller than an x of the same reach
        d = f"M{cx - r:.1f} {cy:.1f}H{cx + r:.1f}M{cx:.1f} {cy - r:.1f}V{cy + r:.1f}"
    tip = f' data-tip="{esc(tip)}"' if tip else ""
    return f'<path class="gen {cls}" d="{d}"{tip}/>'


def score_chart(entries: list[Entry], names: dict, gen_datasets: list[str]) -> str:
    """Per training: fold scores, CV mean ± sd, held-out test AUC, external AUC."""
    row, left, right, top = 34, 210, 30, 12
    w_plot = 400
    height = top + row * len(entries) + 48
    svg = Svg(left + w_plot + right, height, "Cross-validation and test ROC AUC per training")
    x = lambda v: left + v * w_plot  # noqa: E731
    _auc_axis(svg, left, w_plot, top - 4, top + row * len(entries))
    for i, e in enumerate(entries):
        y = top + row * i + row / 2
        name = names[e.training.training_id]
        # no CV mark on this AUC axis: say why under the name, rather than leave it out silently
        why = ""
        if not e.cv_is_auc:
            if not math.isnan(e.cv_mean):  # older records of trainings tuned on another metric
                why = (f"CV {e.cv_metric} {fmt(e.cv_mean, 2)} ± {fmt(e.cv_std, 2)}, no AUC",
                       f"{name} · this training logged its CV score only in {e.cv_metric}, "
                       f"which is not an AUC: rerun it to get the nested CV AUC")
            else:
                why = ("no CV score logged", f"{name} · no cross-validation score in training.json")
        label_y = y + (-2 if why else 4)
        svg.add(f'<text class="row-label" x="{left - 12}" y="{label_y:.1f}" text-anchor="end">'
                f'{esc(name)}</text>')
        if why:
            svg.add(f'<text class="value" x="{left - 12}" y="{y + 11:.1f}" text-anchor="end" '
                    f'data-tip="{esc(why[1])}">{esc(why[0])}</text>')
        g = [f'<g {_c(e.color)}>']
        if e.cv_is_auc:  # a CV score in another metric (accuracy) does not belong on this axis
            sd = 0 if math.isnan(e.cv_std) else e.cv_std
            lo, hi = max(0, e.cv_mean - sd), min(1, e.cv_mean + sd)
            tip = f"{name} · {e.cv_kind} {fmt(e.cv_mean)} ± {fmt(e.cv_std)}"
            g.append(f'<line class="range" x1="{x(lo):.1f}" x2="{x(hi):.1f}" y1="{y}" y2="{y}"/>')
            for k, f in enumerate(e.folds):
                if not math.isnan(f):
                    g.append(f'<circle class="fold" cx="{x(f):.1f}" cy="{y}" r="4" '
                             f'data-tip="{esc(name)} · fold {k + 1}: {fmt(f)}"/>')
            g.append(f'<circle class="cvmean" cx="{x(e.cv_mean):.1f}" cy="{y}" r="6" '
                     f'data-tip="{esc(tip)}"/>')
        if not math.isnan(e.test_auc):
            ci = e.test.get("auc_ci")
            ci_text = f" [{fmt(ci[0], 2)}, {fmt(ci[1], 2)}]" if ci else ""
            g.append(f'<path class="test" d="{_diamond(x(e.test_auc), y, 7)}" '
                     f'data-tip="{esc(name)} · held-out test AUC {fmt(e.test_auc)}{ci_text}, '
                     f'one split of {e.test.get("n", "?")} subjects"/>')
        for gen in e.gens:
            auc = _num(gen.metrics.get("roc_auc"))
            if not math.isnan(auc):
                g.append(_gen_mark(x(auc), y, gen.scale_with, _gen_tone(gen.cohort, gen_datasets),
                                   f"{name} · {gen.cohort} AUC {fmt(auc)}"))
        g.append("</g>")
        svg.add("".join(g))
    return str(svg)


def score_legend(gen_datasets: list[str]) -> str:
    items = [
        '<svg width="14" height="14"><circle class="fold" cx="7" cy="7" r="4" style="--c:var(--muted-foreground)"/></svg> CV fold',
        '<svg width="34" height="14"><line class="range" x1="2" x2="32" y1="7" y2="7" style="--c:var(--muted-foreground)"/>'
        '<circle class="cvmean" cx="17" cy="7" r="5" style="--c:var(--muted-foreground)"/></svg> CV mean ± sd',
        f'<svg width="16" height="16"><path class="test" d="{_diamond(8, 8, 7)}" style="--c:var(--muted-foreground)"/></svg> held-out test',
    ]
    # colour: the dataset; mark: its scaling (+ on itself, x with the training data)
    for ds in dict.fromkeys(_dataset_of(c) for c in gen_datasets):
        items.append(f'<i class="swatch gen-swatch {_gen_tone(ds, gen_datasets)}"></i> external cohort {esc(ds)}')
    for scale_with, label in SCALINGS.items():
        items.append(f'<svg width="14" height="14">{_gen_mark(7, 7, scale_with, "", r=4.5)}</svg> {esc(label)}')
    return '<div class="legend">' + "".join(f"<span>{i}</span>" for i in items) + "</div>"


ROC_DASH = ("", "7 4", "1.5 4")  # held-out test, then the cohorts in gen_datasets order


def _latest_gen(e: Entry, dataset: str, key: str) -> Generalization | None:
    """The entry's last evaluation on the cohort (``Generalization.cohort``) that has
    ``key`` in its metrics."""
    found = [g for g in e.gens if g.cohort == dataset and key in g.metrics]
    return found[-1] if found else None


def _dash(dash: str) -> str:
    return f' stroke-dasharray="{dash}"' if dash else ""


def roc_legend(gen_datasets: list[str]) -> str:
    items = [("held-out test", ROC_DASH[0])] + [
        (f"external cohort {ds}", ROC_DASH[1 + i % 2]) for i, ds in enumerate(gen_datasets)]
    return '<div class="legend">' + "".join(
        f'<span><svg width="30" height="10"><line class="roc-key" x1="1" x2="29" y1="5" y2="5"'
        f'{_dash(dash)}/></svg> {esc(label)}</span>' for label, dash in items) + '</div>'


def roc_chart(entries: list[Entry], names: dict, cell_type: str,
              gen_datasets: list[str] = ()) -> str:
    """Per training: the held-out test curve (solid) and one per external cohort (dashed,
    dotted), all in the training's colour."""
    size, pad = 300, 44
    svg = Svg(size + pad + 16, size + pad + 12, f"ROC curves, {cell_type}")
    x = lambda v: pad + v * size  # noqa: E731
    y = lambda v: 8 + (1 - v) * size  # noqa: E731
    for t in (0, 0.25, 0.5, 0.75, 1):
        svg.add(f'<line class="grid" x1="{x(t):.1f}" x2="{x(t):.1f}" y1="{y(0)}" y2="{y(1)}"/>')
        svg.add(f'<line class="grid" x1="{x(0)}" x2="{x(1)}" y1="{y(t):.1f}" y2="{y(t):.1f}"/>')
        svg.add(f'<text class="tick" x="{x(t):.1f}" y="{y(0) + 16}" text-anchor="middle">{t:g}</text>')
        svg.add(f'<text class="tick" x="{x(0) - 6}" y="{y(t) + 4:.1f}" text-anchor="end">{t:g}</text>')
    svg.add(f'<line class="chance" x1="{x(0)}" y1="{y(0)}" x2="{x(1)}" y2="{y(1)}"/>')
    svg.add(f'<text class="axis-title" x="{x(0.5)}" y="{y(0) + 34}" text-anchor="middle">'
            f'false positive rate</text>')
    svg.add(f'<text class="axis-title" transform="translate(12 {y(0.5)}) rotate(-90)" '
            f'text-anchor="middle">true positive rate</text>')
    for e in entries:
        curves = []
        if "roc" in e.test:
            curves.append(("held-out test", e.test, ROC_DASH[0]))
        for i, ds in enumerate(gen_datasets):
            g = _latest_gen(e, ds, "roc")
            if g is not None:
                curves.append((ds, g.metrics, ROC_DASH[1 + i % 2]))
        if not curves:
            continue
        paths = []
        for label, m, dash in curves:
            fpr, tpr = m["roc"]
            d = "M" + " L".join(f"{x(a):.1f},{y(b):.1f}" for a, b in zip(fpr, tpr))
            tip = f"{names[e.training.training_id]} · {label}: AUC {fmt(m['roc_auc'])} (n={m['n']})"
            paths.append(f'<path class="roc"{_dash(dash)} d="{d}"/>'
                         f'<path class="hit" d="{d}" data-tip="{esc(tip)}"/>')
        svg.add(f'<g class="series" data-key="{esc(e.training.training_id)}" {_c(e.color)}>'
                + "".join(paths) + '</g>')
    return str(svg)


def series_legend(entries: list[Entry], names: dict, value=None, interactive: bool = False) -> str:
    """One item per training. interactive: buttons that highlight (hover) or hide (click) a series."""
    seen, items = set(), []
    for e in entries:
        tid = e.training.training_id
        if tid in seen:
            continue
        seen.add(tid)
        extra = f' <span class="muted">{esc(value(e))}</span>' if value else ""
        inner = f'<i class="swatch" {_c(e.color)}></i>{esc(names[tid])}{extra}'
        items.append(f'<button type="button" class="lg-item" data-key="{esc(tid)}" aria-pressed="true" '
                     f'title="Hover to highlight, click to hide or show">{inner}</button>'
                     if interactive else f'<span>{inner}</span>')
    return '<div class="legend">' + "".join(items) + "</div>"


def bar_chart(rows: list[tuple[str, float, float, str]], label: str, value_title: str) -> str:
    """Horizontal bars: (name, value, direction -1..1 or nan, tooltip)."""
    row, left, w_plot, right = 22, 290, 210, 60
    svg = Svg(left + w_plot + right, row * len(rows) + 30, label)
    top = max((r[1] for r in rows), default=1) or 1
    for i, (name, value, direction, tip) in enumerate(rows):
        y = 4 + i * row
        short = name if len(name) <= 46 else name[:44] + "…"
        cls = "pos" if direction > 0.1 else "neg" if direction < -0.1 else "neu"
        w = max(2.0, value / top * w_plot)
        svg.add(f'<text class="row-label" x="{left - 8}" y="{y + 13}" text-anchor="end">'
                f'<title>{esc(name)}</title>{esc(short)}</text>')
        svg.add(f'<path class="bar {cls}" d="M{left},{y + 3} h{w - 4:.1f} a4,4 0 0 1 4,4 v6 '
                f'a4,4 0 0 1 -4,4 h-{w - 4:.1f} Z" data-tip="{esc(tip)}"/>')
        svg.add(f'<text class="value" x="{left + w + 6:.1f}" y="{y + 13}">{fmt(value)}</text>')
    svg.add(f'<text class="axis-title" x="{left}" y="{row * len(rows) + 22}">{esc(value_title)}</text>')
    return str(svg)


def _rank_cell(svg: Svg, x0: float, y: float, w: float, h: float, r: float, tip: str,
               text: str, depth: int, outline: bool = False) -> None:
    if outline and (math.isinf(r) or r > depth):
        svg.add(f'<rect class="cell-outline none" x="{x0 + 2}" y="{y + 2}" width="{w - 4}" '
                f'height="{h - 4}" rx="3" data-tip="{esc(tip)}"/>')
        svg.add(f'<text class="cell-text plain" x="{x0 + w / 2}" y="{y + 15}" '
                f'text-anchor="middle">{esc(text)}</text>')
        return
    if math.isinf(r) or r > depth:
        svg.add(f'<rect class="cell empty" x="{x0 + 1}" y="{y + 1}" width="{w - 2}" '
                f'height="{h - 2}" rx="3" data-tip="{esc(tip)}"/>')
        return
    step = min(6, int(math.log2(max(r, 1))))  # rank 1 darkest
    if outline:  # summary column: the colour as a border, so it reads apart from the ranks
        svg.add(f'<rect class="cell-outline q{step}" x="{x0 + 2}" y="{y + 2}" width="{w - 4}" '
                f'height="{h - 4}" rx="3" data-tip="{esc(tip)}"/>')
        svg.add(f'<text class="cell-text plain" x="{x0 + w / 2}" y="{y + 15}" '
                f'text-anchor="middle">{esc(text)}</text>')
        return
    svg.add(f'<rect class="cell q{step}" x="{x0 + 1}" y="{y + 1}" width="{w - 2}" '
            f'height="{h - 2}" rx="3" data-tip="{esc(tip)}"/>')
    svg.add(f'<text class="cell-text q{step}" x="{x0 + w / 2}" y="{y + 15}" '
            f'text-anchor="middle">{esc(text)}</text>')


def rank_heatmap(entries: list[Entry], names: dict, ranks: dict[str, pd.Series],
                 rows: list["Consensus"], label: str, depth: int) -> str:
    """Rows: genes / pathways; columns: trainings; cell: rank within that training.

    Two summary columns on the right: the median rank over the trainings and in how many
    of them the row is in the top `depth`. The first row (the overall top) gets a star.
    """
    cell_w, cell_h, left, top, gap, bar_w = 64, 22, 300, 150, 18, 90
    n = len(entries)
    sx = left + cell_w * n + gap  # summary columns
    svg = Svg(sx + cell_w + 8 + bar_w + 60, top + cell_h * len(rows) + 8, label)
    for j, e in enumerate(entries):
        cx = left + j * cell_w + cell_w / 2
        col = f"{names[e.training.training_id]} · {e.cell_type}"
        svg.add(f'<text class="col-label" transform="translate({cx:.1f} {top - 8}) rotate(-35)">'
                f'<title>{esc(col)}</title>{esc(col if len(col) <= 44 else col[:42] + "…")}</text>')
    for x, text in ((sx + cell_w / 2, "median rank"), (sx + cell_w + 8 + bar_w / 2, f"in top {depth}")):
        svg.add(f'<text class="col-label strong" transform="translate({x:.1f} {top - 8}) rotate(-35)">'
                f'{esc(text)}</text>')
    svg.add(f'<line class="sep" x1="{sx - gap / 2}" x2="{sx - gap / 2}" y1="{top - 4}" '
            f'y2="{top + cell_h * len(rows)}"/>')
    for i, row in enumerate(rows):
        y = top + i * cell_h
        shown = row.name
        short = shown if len(shown) <= 44 else shown[:42] + "…"
        star = i == 0 and row.hits > 0
        svg.add(f'<text class="row-label{" strong" if star else ""}" x="{left - 8}" y="{y + 15}" '
                f'text-anchor="end"><title>{esc(shown)}</title>{"★ " if star else ""}{esc(short)}</text>')
        for j, e in enumerate(entries):
            r = ranks[_entry_key(e)].get(row.key)
            col = f"{names[e.training.training_id]} · {e.cell_type}"
            tip = f"{shown} · {col}: " + ("not in this model" if r is None else f"rank {r}")
            _rank_cell(svg, left + j * cell_w, y, cell_w, cell_h,
                       math.inf if r is None else r, tip, str(r), depth)
        med = row.median
        med_text = f">{depth}" if med > depth else f"{med:g}"
        _rank_cell(svg, sx, y, cell_w, cell_h, med,
                   f"{shown}: median rank {med_text} over {n} trainings", med_text, depth, outline=True)
        bw = bar_w * row.hits / n
        svg.add(f'<rect class="track" x="{sx + cell_w + 8}" y="{y + 7}" width="{bar_w}" height="8" rx="4"/>')
        if bw:
            svg.add(f'<rect class="bar neu-strong" x="{sx + cell_w + 8}" y="{y + 7}" width="{bw:.1f}" '
                    f'height="8" rx="4" data-tip="{esc(shown)}: in the top {depth} of '
                    f'{row.hits} of {n} trainings"/>')
        svg.add(f'<text class="value" x="{sx + cell_w + 8 + bar_w + 6}" y="{y + 15}">'
                f'{row.hits}/{n}</text>')
    return str(svg)


def jaccard_heatmap(entries: list[Entry], names: dict, sets: list[set], kind: str,
                    label: str) -> str:
    """Trainings x trainings; cell: Jaccard overlap |A ∩ B| / |A ∪ B| of their top sets."""
    cell, left, top = 58, 300, 150
    n = len(entries)
    svg = Svg(left + cell * n + 160, top + cell * n + 8, label)
    cols = [f"{names[e.training.training_id]} · {e.cell_type}" for e in entries]
    for j, col in enumerate(cols):
        cx = left + j * cell + cell / 2
        svg.add(f'<text class="col-label" transform="translate({cx:.1f} {top - 8}) rotate(-35)">'
                f'<title>{esc(col)}</title>{esc(col if len(col) <= 44 else col[:42] + "…")}</text>')
    for i, row in enumerate(cols):
        y = top + i * cell
        svg.add(f'<text class="row-label" x="{left - 8}" y="{y + cell / 2 + 4}" text-anchor="end">'
                f'<title>{esc(row)}</title>{esc(row if len(row) <= 46 else row[:44] + "…")}</text>')
        for j, col in enumerate(cols):
            a, b = sets[i], sets[j]
            union = len(a | b)
            jac = len(a & b) / union if union else math.nan
            x0 = left + j * cell
            if i == j or math.isnan(jac):  # the diagonal is always 1
                svg.add(f'<rect class="cell empty" x="{x0 + 1}" y="{y + 1}" width="{cell - 2}" '
                        f'height="{cell - 2}" rx="3"/>')
                continue
            step = 6 - round(jac * 6)  # full overlap darkest
            tip = (f"{row} vs {col}: {len(a & b)} of the top {kind} shared "
                   f"({len(a)} and {len(b)} in the sets), Jaccard {jac:.2f}")
            svg.add(f'<rect class="cell q{step}" x="{x0 + 1}" y="{y + 1}" width="{cell - 2}" '
                    f'height="{cell - 2}" rx="3" data-tip="{esc(tip)}"/>')
            svg.add(f'<text class="cell-text q{step}" x="{x0 + cell / 2}" y="{y + cell / 2 + 4}" '
                    f'text-anchor="middle">{jac:.2f}</text>')
    return str(svg)


OTHER, OUTPUT = "\0other", "\0output"


def sankey_flows(df: pd.DataFrame, n_top: int = SANKEY_TOP,
                 gene_shap: pd.DataFrame | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Flows through the BINN as shap_analysis/plot_sankey.py builds them.

    Per layer the n_top sources by importance (one value per node, see bbtx.shap_flow)
    keep their own node, the rest merge into "other"; a node's importance is split over
    its edges and each layer's flow is normalised to 1. With gene_shap (the report's
    gene table) the genes take its mean |SHAP| and are signed by its direction, so they
    are the genes of the "Top genes" bars. Returns (nodes, links): nodes has node,
    layer, weight (signed: the node's SHAP weight, for genes with gene_shap the
    expression/SHAP correlation), importance, value; links has source, target (both
    (node, layer) tuples) and value.
    """
    genes = None if gene_shap is None else gene_shap.set_index("gene")
    d = node_flows(df, None if genes is None else genes["importance"])
    out_layer = int(d["Target_Layer"].max())
    keep = {layer: set(names) for layer, names in
            top_nodes(df, n_top, None if genes is None else genes["importance"]).items()}

    def node(name, layer):
        layer = int(layer)
        if layer == out_layer:
            return (OUTPUT, layer)
        return (name if name in keep.get(layer, ()) else OTHER, layer)

    d["s"] = [node(n, l) for n, l in zip(d["Source"], d["Source_Layer"])]
    d["t"] = [node(n, l) for n, l in zip(d["Target"], d["Target_Layer"])]
    total = d.groupby("Source_Layer")["flow"].transform("sum").replace(0, np.nan)
    d["value"] = (d["flow"] / total).fillna(0)
    links = (d.groupby(["s", "t"], sort=False).agg(value=("value", "sum")).reset_index()
               .rename(columns={"s": "source", "t": "target"}))
    links = links[links["value"] > 0]

    own = d.groupby("s")["SHAP_Weight"].first()  # every edge of a node carries its weight
    imp = d.groupby("s")["node_importance"].first()
    if genes is not None:
        for name, direction in genes["direction"].items():
            if (name, 0) in own.index:
                own[(name, 0)] = direction
    out_v = links.groupby("source")["value"].sum()
    in_v = links.groupby("target")["value"].sum()
    keys = list(dict.fromkeys(list(links["source"]) + list(links["target"])))
    named = [k[0] not in (OTHER, OUTPUT) for k in keys]
    nodes = pd.DataFrame({
        "key": keys,
        "node": [k[0] for k in keys],
        "layer": [k[1] for k in keys],
        "weight": [own.get(k, math.nan) if n else math.nan for k, n in zip(keys, named)],
        "importance": [imp.get(k, math.nan) if n else math.nan for k, n in zip(keys, named)],
        "value": [max(out_v.get(k, 0), in_v.get(k, 0)) for k in keys],
    })
    nodes["other"] = nodes["node"] == OTHER
    nodes = (nodes.sort_values(["layer", "other", "value"], ascending=[True, True, False])
                  .drop(columns="other").reset_index(drop=True))
    return nodes, links


def sankey_chart(df: pd.DataFrame, pnames: dict, pos: str, label: str,
                 n_top: int = SANKEY_TOP, gene_shap: pd.DataFrame | None = None) -> str:
    """Layered SHAP flow from genes through pathway layers to the output, as an SVG."""
    nodes, links = sankey_flows(df, n_top, gene_shap)
    if nodes.empty:
        return ""
    layers = sorted(nodes["layer"].unique())
    width, top, bottom, node_w, pad = 1500, 26, 8, 12, 14
    tallest = int(nodes.groupby("layer").size().max())
    height = top + bottom + max(360, tallest * 40)
    col_total = nodes.groupby("layer")["value"].sum().max() or 1
    scale = (height - top - bottom - pad * (tallest - 1)) / col_total
    gap = (width - node_w) / max(1, len(layers) - 1)
    last = layers[-1]

    def title(n) -> str:
        if n == OUTPUT:
            return f"output ({pos})"
        if n == OTHER:
            return "other"
        return pnames.get(n, n)

    pos_xy: dict[tuple, list[float]] = {}  # key -> [x, y, h, out_offset, in_offset]
    for li, layer in enumerate(layers):
        col = nodes[nodes["layer"] == layer]
        used = col["value"].sum() * scale + pad * (len(col) - 1)
        y = top + (height - top - bottom - used) / 2
        for r in col.itertuples():
            h = max(r.value * scale, 1.5)
            pos_xy[r.key] = [li * gap, y, h, 0.0, 0.0]
            y += h + pad

    svg = Svg(width, height, label)
    for li, layer in enumerate(layers):
        name = "genes" if layer == 0 else (f"output ({pos})" if layer == last else f"layer {layer}")
        anchor = "start" if li == 0 else "end" if layer == last else "middle"
        x = li * gap + (0 if li == 0 else node_w if layer == last else node_w / 2)
        svg.add(f'<text class="axis-title" x="{x:.1f}" y="12" text-anchor="{anchor}">{esc(name)}</text>')

    # links leave and enter their nodes in the order of the node at the other end
    links = links.assign(sy=[pos_xy[k][1] for k in links["source"]],
                         ty=[pos_xy[k][1] for k in links["target"]],
                         sk=links["source"].map(str), tk=links["target"].map(str))
    out_order = links.sort_values(["sk", "ty"]).index
    in_order = links.sort_values(["tk", "sy"]).index
    y0s, y1s = {}, {}
    for i in out_order:
        s = pos_xy[links.at[i, "source"]]
        y0s[i] = s[1] + s[3]
        s[3] += links.at[i, "value"] * scale
    for i in in_order:
        t = pos_xy[links.at[i, "target"]]
        y1s[i] = t[1] + t[4]
        t[4] += links.at[i, "value"] * scale
    def sign_cls(key, w) -> str:
        if key[0] == OTHER or math.isnan(w):
            return "neu"
        if key[1] == 0 and gene_shap is not None:  # a correlation, as in the gene bars
            return "pos" if w > 0.1 else "neg" if w < -0.1 else "neu"
        return "pos" if w > 0 else "neg"

    sign = dict(zip(nodes["key"], nodes["weight"]))
    for i in links.sort_values("value").index:  # big flows on top
        src, tgt = links.at[i, "source"], links.at[i, "target"]
        v, w = links.at[i, "value"], sign.get(src, math.nan)
        h = max(v * scale, 0.6)
        x0, x1 = pos_xy[src][0] + node_w, pos_xy[tgt][0]
        y0, y1, xm = y0s[i], y1s[i], (x0 + x1) / 2
        cls = sign_cls(src, w)
        tip = f"{title(src[0])} → {title(tgt[0])}: {v:.1%} of the layer {src[1]} flow"
        svg.add(f'<path class="sk-link {cls}" d="M{x0:.1f},{y0:.1f} C{xm:.1f},{y0:.1f} {xm:.1f},{y1:.1f} '
                f'{x1:.1f},{y1:.1f} V{y1 + h:.1f} C{xm:.1f},{y1 + h:.1f} {xm:.1f},{y0 + h:.1f} '
                f'{x0:.1f},{y0 + h:.1f} Z" data-tip="{esc(tip)}"/>')

    for r in nodes.itertuples():
        x, y, h = pos_xy[r.key][:3]
        full = title(r.node)
        cls = sign_cls(r.key, r.weight)
        ident = "" if r.node in (OTHER, OUTPUT) or full == r.node else f" ({r.node})"
        if r.layer == 0 and gene_shap is not None:
            extra = (f", mean |SHAP| {fmt(r.importance)}"
                     + ("" if math.isnan(r.weight) else f", corr(expression, SHAP) {fmt(r.weight, 2)}"))
        else:
            extra = (("" if math.isnan(r.importance) else f", importance {fmt(r.importance)}")
                     + ("" if math.isnan(r.weight) else f", SHAP weight {fmt(r.weight)}"))
        tip = f"{full}{ident}, layer {r.layer}: {r.value:.1%} of the flow{extra}"
        svg.add(f'<rect class="sk-node {cls}" x="{x:.1f}" y="{y:.1f}" width="{node_w}" '
                f'height="{h:.1f}" rx="2" data-tip="{esc(tip)}"/>')
        if r.layer == last:
            continue  # named in the column title
        short = full if len(full) <= 40 else full[:38] + "…"
        svg.add(f'<text class="sk-label" x="{x + node_w + 4:.1f}" y="{y + h / 2 + 4:.1f}">'
                f'<title>{esc(full)}</title>{esc(short)}</text>')
    return str(svg)


def _entry_key(e: Entry) -> str:
    return f"{e.training.training_id}|{e.cell_type}"


# ========================================================================= HTML

def _badge(text: str, kind: str = "") -> str:
    return f'<span class="badge {kind}">{esc(text)}</span>'


def _commit(ctx: dict) -> str:
    git = (ctx or {}).get("git") or {}
    if not git:
        return "unknown"
    text = f"{(git.get('commit') or '')[:8]} on {git.get('branch') or '?'}"
    return text + (" + uncommitted changes" if git.get("dirty") else "")


def _when(iso: str | None) -> str:
    return (iso or "?")[:16].replace("T", " ")


def _figure(path: Path) -> str:
    data = base64.b64encode(path.read_bytes()).decode("ascii")
    return (f'<figure><img loading="lazy" src="data:image/png;base64,{data}" alt="{esc(path.stem)}">'
            f'<figcaption>{esc(path.name)}</figcaption></figure>')


def _confusion(cm: list[list[int]], pos: str, neg: str, tone: str = "") -> str:
    """2x2 confusion matrix with counts and the share of each true class (row), shaded
    white to blue by that share (to green / orange with tone "g0" / "g1")."""
    (tn, fp), (fn, tp) = cm

    def cell(count: int, total: int, true: str, pred: str) -> str:
        share = count / total if total else math.nan
        ok = true == pred
        pct = "–" if math.isnan(share) else f"{share:.0%}"
        tint = 0 if math.isnan(share) else round(70 * share)
        tip = (f"{count} of {total} true {true} predicted {pred} ({pct}): "
               + ("correct" if ok else "wrong"))
        return (f'<td class="{"ok" if ok else ""}" style="--a:{tint}%" data-tip="{esc(tip)}">'
                f'<b>{count}</b><span>{pct}</span></td>')

    n_neg, n_pos = tn + fp, fn + tp
    return (f'<table class="cm {tone}"><tr><th></th><th>pred. {esc(neg)}</th><th>pred. {esc(pos)}</th></tr>'
            f'<tr><th>true {esc(neg)} <span class="muted">({n_neg})</span></th>'
            f'{cell(tn, n_neg, neg, neg)}{cell(fp, n_neg, neg, pos)}</tr>'
            f'<tr><th>true {esc(pos)} <span class="muted">({n_pos})</span></th>'
            f'{cell(fn, n_pos, pos, neg)}{cell(tp, n_pos, pos, pos)}</tr></table>')


METRIC_COLS = [  # key in Entry.test, header, tooltip
    ("roc_auc", "Test AUC", "ROC AUC on the held-out test subjects, with its 95% bootstrap "
                            "interval: one small split, so compare trainings by CV AUC"),
    ("average_precision", "AP", "average precision (area under precision-recall)"),
    ("balanced_accuracy", "Bal. acc.", "balanced accuracy at threshold 0.5"),
    ("f1", "F1", "F1 score at threshold 0.5"),
    ("mcc", "MCC", "Matthews correlation coefficient at threshold 0.5"),
]


def _tv(e: Entry, raw: str, cal: str) -> str:
    """raw, or with a temperature both: the training's switch shows one or the other."""
    if e.temperature is None:
        return raw
    return (f'<span class="tsv" data-ts="{esc(e.training.training_id)}"><span class="raw">{raw}</span>'
            f'<span class="cal">{cal}</span></span>')


def _ts_switch(es: list[Entry]) -> str:
    """The switch of a training between its raw and temperature-scaled probabilities. Every
    switch of a training toggles all of its places in the report together."""
    es = [e for e in es if e.temperature is not None]
    if not es:
        return ""
    ts = ", ".join(f"{e.cell_type} {e.temperature:.2f}" for e in es)
    tip = ("Temperature scaling: p becomes sigmoid(logit(p) / T), T fitted on the nested CV "
           f"out-of-fold predictions (T {ts}). It changes the probabilities, log loss and "
           "Brier; the AUC and everything at the 0.5 cut-off stay the same.")
    return (f'<button type="button" class="ts-switch" data-ts-btn="{esc(es[0].training.training_id)}" '
            f'aria-pressed="false" data-tip="{esc(tip)}">T-scaled</button>')


def metrics_table(entries: list[Entry], names: dict, gen_datasets: list[str]) -> str:
    head = ["Training", "Model", "Preprocessing", "Cell type", "CV AUC"]
    head_tips = ["", "", "variant / params of the run", "",
                 "the estimate to compare trainings by: ROC AUC, mean ± sd over the outer "
                 "folds; below it the pooled out-of-fold AUC with its 95% bootstrap interval. "
                 "Highlighted: best per cell type"]
    for _, h, tip in METRIC_COLS:
        head.append(h)
        head_tips.append(tip)
    head.append("n test")
    head_tips.append("test subjects (class 1 / total)")
    # one column per cohort: the dataset on the first line, its scaling on the second
    scale_of = {g.cohort: g.scaling for e in entries for g in e.gens}
    head = [esc(h) for h in head]
    for ds in gen_datasets:
        scaling = scale_of.get(ds, "")
        head.append(f"{esc(_dataset_of(ds))}<br><span class=muted>{esc(scaling)}</span>")
        head_tips.append(f"ROC AUC of the model on {_dataset_of(ds)}, {scaling} (generalisation)")

    # best CV AUC within each cell type. Only the CV estimate is highlighted: the test
    # and external columns are single small samples, whose maximum is mostly luck
    best: dict[tuple[str, str], float] = {}
    for e in entries:
        if not math.isnan(e.cv_auc):
            best[(e.cell_type, "cv")] = max(best.get((e.cell_type, "cv"), -math.inf), e.cv_auc)

    def cell(e: Entry, key: str, value: float, text: str | None = None, extra: str = "") -> str:
        is_best = (not math.isnan(value) and len(entries) > 1
                   and value == best.get((e.cell_type, key)))
        cls = ' class="num best"' if is_best else ' class="num"'
        sort = "" if math.isnan(value) else f' data-sort="{value}"'
        return f"<td{cls}{sort}>{text if text is not None else fmt(value)}{extra}</td>"

    rows = []
    for e in entries:
        t = e.training
        r = [f'<td data-sort="{esc(names[t.training_id])}"><i class="swatch" {_c(e.color)}></i>'
             f'<a href="#t-{esc(t.training_id)}">{esc(names[t.training_id])}</a></td>',
             f"<td>{esc(t.model.upper())}</td>",
             f'<td>{esc(t.run.variant)}<br><span class="muted">{esc(t.run.params)}</span></td>',
             f"<td>{esc(e.cell_type)}</td>"]
        if e.cv_is_auc:
            cv_text = f"{fmt(e.cv_mean)} <span class='muted'>± {fmt(e.cv_std)}</span>"
        elif not math.isnan(e.cv_mean):  # older nested CV records: only the tuning metric
            cv_text = (f"<span class='muted' data-tip='no AUC was logged for this CV, only "
                       f"{esc(e.cv_metric)}: rerun to compare it'>{esc(e.cv_metric)} "
                       f"{fmt(e.cv_mean)} ± {fmt(e.cv_std)}</span>")
        else:
            cv_text = "–"
        oof_auc, oof_ci = e.oof
        sub = []
        if not math.isnan(oof_auc):
            sub.append(f"pooled {fmt(oof_auc)}" + (f" [{fmt(oof_ci[0], 2)}, {fmt(oof_ci[1], 2)}]"
                                                   if oof_ci else ""))
        if e.cv_kind:
            sub.append(f'{esc(e.cv_kind)}{f", {len(e.folds)} folds" if e.folds else ""}')
        r.append(cell(e, "cv", e.cv_auc, cv_text,
                      "".join(f'<br><span class="muted">{t}</span>' for t in sub)))
        for k, _, _ in METRIC_COLS:
            if k == "roc_auc":
                v = e.test_auc
                text = _auc_ci(e.test) if e.test.get("roc_auc") is not None else None
            else:
                v, text = _num(e.test.get(k)), None
            warn = (' <span class="warn" data-tip="test_auc in training.json is '
                    f'{fmt(_num(e.logged.get("test_auc")))}, the predictions file gives '
                    f'{fmt(e.test.get("roc_auc"))}">⚠</span>') if k == "roc_auc" and e.auc_mismatch else ""
            r.append(cell(e, k, v, text, extra=warn))
        r.append(f'<td class="num">{e.test["n_pos"]}/{e.test["n"]}</td>' if e.test
                 else '<td class="num">–</td>')
        for ds in gen_datasets:
            r.append(cell(e, ds, _gen_auc(e, ds)))
        rows.append("<tr>" + "".join(r) + "</tr>")
    n_text = 4  # Training, Model, Preprocessing, Cell type; the rest are numbers, right-aligned
    ths = "".join(f'<th{" class=num" if i >= n_text else ""}'
                  + (f' data-tip="{esc(tip)}"' if tip else "") + f'>{h}</th>'
                  for i, (h, tip) in enumerate(zip(head, head_tips)))
    return (f'<div class="table-wrap top-scroll"><table class="metrics sortable"><thead><tr>{ths}</tr></thead>'
            f'<tbody>{"".join(rows)}</tbody></table></div>')


def _gen_auc(e: Entry, dataset: str) -> float:
    aucs = [_num(g.metrics.get("roc_auc")) for g in e.gens if g.cohort == dataset]
    aucs = [a for a in aucs if not math.isnan(a)]
    return aucs[-1] if aucs else math.nan


def stat_tiles(entries: list[Entry], names: dict) -> str:
    trainings = {e.training.training_id for e in entries}
    tiles = [(str(len(trainings)), "trainings compared"),
             (str(len({e.cell_type for e in entries})), "cell types")]
    # the CV estimate leads; no "best test AUC": the best of several single small splits
    # is mostly the luckiest split. The best-CV model's test AUC is shown with its interval
    with_cv = [e for e in entries if e.cv_is_auc]
    if with_cv:
        b = max(with_cv, key=lambda e: e.cv_auc)
        tiles.append((f"{fmt(b.cv_auc)} ± {fmt(b.cv_std, 2)}",
                      f"best {b.cv_kind} AUC · {names[b.training.training_id]}, {b.cell_type}"))
        if b.test.get("roc_auc") is not None:
            ci = b.test.get("auc_ci")
            tiles.append((fmt(b.test_auc),
                          f"its held-out test AUC (one split, n={b.test.get('n')}"
                          + (f", 95% CI {fmt(ci[0], 2)}–{fmt(ci[1], 2)}" if ci else "") + ")"))
    gens = [(e, g) for e in entries for g in e.gens if not math.isnan(_num(g.metrics.get("roc_auc")))]
    if gens:
        e, g = max(gens, key=lambda p: _num(p[1].metrics.get("roc_auc")))
        tiles.append((fmt(_num(g.metrics.get("roc_auc"))),
                      f"best external AUC ({g.cohort}) · {names[e.training.training_id]}"))
    return '<div class="tiles">' + "".join(
        f'<div class="tile"><div class="big">{esc(v)}</div><div class="muted">{esc(t)}</div></div>'
        for v, t in tiles) + "</div>"


def summary_html(path: Path | None) -> str:
    if path is None:
        return ""
    blocks = re.split(r"\n\s*\n", path.read_text(encoding="utf-8").strip())
    out = []
    for block in blocks:
        lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
        if lines and all(ln.startswith(("- ", "* ")) for ln in lines):
            out.append("<ul>" + "".join(f"<li>{esc(ln[2:])}</li>" for ln in lines) + "</ul>")
        elif lines and lines[0].startswith("#"):
            out.append(f"<h3>{esc(lines[0].lstrip('# '))}</h3>"
                       + (f"<p>{esc(' '.join(lines[1:]))}</p>" if lines[1:] else ""))
        else:
            out.append(f"<p>{esc(' '.join(lines))}</p>")
    return f'<section class="summary"><h2>Takeaways</h2>{"".join(out)}</section>'


def _auc_ci(metrics: dict) -> str:
    """'0.84 [0.67, 0.98]': the AUC and its 95% bootstrap interval."""
    auc = _num(metrics.get("roc_auc"))
    ci = metrics.get("auc_ci")
    return fmt(auc) + (f' <span class="muted">[{fmt(ci[0], 2)}, {fmt(ci[1], 2)}]</span>' if ci else "")


def _p(value) -> str:
    v = _num(value)
    return "–" if math.isnan(v) else f"{v:.3f}" if v >= 0.001 else "<0.001"


def _always_wrong(runs: list[dict]) -> tuple[int, dict[str, int], set[str] | None] | None:
    """Over the runs (metric dicts) that list subjects: how many there are, the subjects every
    run gets wrong ({subject: y_true}) and the subjects every run predicted (None if a run does
    not say); None if no run lists subjects."""
    runs = [m for m in runs if "wrong" in m]
    if not runs:
        return None
    common = set.intersection(*({w[0] for w in m["wrong"]} for m in runs))
    y = {w[0]: w[1] for w in runs[0]["wrong"]}
    seen = (set.intersection(*(set(m["subjects"]) for m in runs))
            if all("subjects" in m for m in runs) else None)
    return len(runs), {sub: y[sub] for sub in common}, seen


def _natural(text: str) -> list:
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", text)]


def _common_affix(names: list[str], suffix: bool = False) -> str:
    """The prefix (or suffix) all names share, cut back to just after (or before) a
    separator; "" if it would leave a name empty."""
    if len(names) < 2:
        return ""
    texts = [n[::-1] for n in names] if suffix else names
    common = os.path.commonprefix(texts)
    cut = max(common.rfind(c) for c in "-_. ") + 1
    common = common[:cut]
    if not common or any(len(t) == len(common) for t in texts):
        return ""
    return common[::-1] if suffix else common


def _miss_grid(title: str, models: list[tuple], names: dict, pos: str, neg: str,
               missing: str) -> str:
    """A subjects x models grid: a dot where the model always gets the subject wrong.
    models: (entry, runs, {subject: y_true} wrong, subjects predicted or None)."""
    missed: dict[str, int] = {}
    for _, _, wrong, _ in models:
        missed.update(wrong)

    def tested(sub, seen):
        return seen is None or sub in seen

    count = {sub: sum(sub in w for _, _, w, _ in models) for sub in missed}
    of = {sub: sum(tested(sub, seen) for _, _, _, seen in models) for sub in missed}
    subjects = sorted(missed, key=lambda sub: (-count[sub] / max(of[sub], 1), -count[sub], _natural(sub)))
    prefix = _common_affix(subjects)
    suffix = _common_affix([e.cell_type for e, _, _, _ in models], suffix=True)
    groups = []                                    # one header group per training
    for e, *_ in models:
        if groups and groups[-1][0] is e.training:
            groups[-1][1] += 1
        else:
            groups.append([e.training, 1, e.color])
    firsts, k = set(), 0
    for _, span, _ in groups:
        firsts.add(k)
        k += span
    gs = lambda i: " gs" if i in firsts else ""  # noqa: E731
    head1 = ('<tr><th rowspan="2">Subject</th><th rowspan="2" class="num" data-tip="how many of '
             'the models that predicted this subject get it wrong">Missed</th>'
             + "".join(f'<th colspan="{span}" class="gs"><i class="swatch" {_c(color)}></i>'
                       f'{esc(names[t.training_id])}</th>' for t, span, color in groups) + '</tr>')
    head2 = '<tr>' + "".join(
        f'<th class="vt{gs(i)}" data-col="{i}" data-tip="{esc(e.cell_type)}'
        f'{f" ({runs} runs: subjects every run gets wrong)" if runs > 1 else ""}">'
        f'<span>{esc(e.cell_type[:len(e.cell_type) - len(suffix)] if suffix else e.cell_type)}</span></th>'
        for i, (e, runs, _, _) in enumerate(models)) + '</tr>'
    body = []
    for sub in subjects:
        y = missed[sub]
        kind, tip = (("fn", f"false negative: {pos}, predicted {neg}") if y == 1 else
                     ("fp", f"false positive: {neg}, predicted {pos}"))
        cells = []
        for i, (e, _, w, seen) in enumerate(models):
            who = f"{esc(names[e.training.training_id])} · {esc(e.cell_type)}"
            mark = (f'<i class="d {kind}" data-tip="{who}: {esc(tip)}"></i>' if sub in w else
                    "" if tested(sub, seen) else f'<i class="na" data-tip="{who}: {esc(missing)}"></i>')
            cells.append(f'<td class="dot{gs(i)}" data-col="{i}">{mark}</td>')
        body.append(f'<tr><td><b>{esc(sub[len(prefix):])}</b> '
                    f'<span class="muted" data-tip="{esc(tip)}">{kind.upper()}</span></td>'
                    f'<td class="num"><span class="cnt"><i style="width:'
                    f'{100 * count[sub] / max(of[sub], 1):.0f}%"></i></span>{count[sub]}/{of[sub]}</td>'
                    + "".join(cells) + '</tr>')
    if not body:
        body.append(f'<tr><td colspan="{len(models) + 2}" class="muted">no subject is '
                    'misclassified by any model</td></tr>')
    note = []
    if prefix:
        note.append(f'subject IDs without “{esc(prefix)}”')
    if suffix:
        note.append(f'cell types without “{esc(suffix)}”')
    note = "; ".join(note)
    return ('<div class="miss-grid">' + (f'<h4>{title}</h4>' if title else "")
            + (f'<p class="muted small">{note[:1].upper() + note[1:]}.</p>' if note else "")
            + '<div class="table-wrap"><table class="metrics miss"><thead>' + head1 + head2
            + '</thead><tbody>' + "".join(body) + '</tbody></table></div></div>')


def misclassified_section(entries: list[Entry], names: dict, pos: str = "AD",
                          neg: str = "control") -> str:
    """One grid per generalisation cohort."""
    order = {}
    for e in entries:
        order.setdefault(e.training.training_id, len(order))
    ordered = sorted(entries, key=lambda e: (order[e.training.training_id], _natural(e.cell_type)))

    def models(runs_of):
        out = []
        for e in ordered:
            aw = _always_wrong(runs_of(e))
            if aw is not None:
                out.append((e, *aw))
        return out

    grids = []
    for d in sorted({g.cohort for e in entries for g in e.gens}):
        cohort = models(lambda e: [g.metrics for g in e.gens if g.cohort == d])
        if cohort:
            grids.append(_miss_grid(esc(d), cohort, names, pos, neg, "not predicted on this cohort"))
    if not grids:
        return ('<p class="callout">No subject-level generalisation predictions found: the '
                'predictions files need a subject column.</p>')
    return ('<p class="muted">One grid per cohort: a dot where a model gets the subject wrong '
            '(where a model was evaluated on a cohort more than once: wrong in every run). '
            'Subjects most models miss come first; those are worth a look (metadata, cell counts, '
            f'cell-type composition). <i class="d fp"></i> FP: false positive, a {esc(neg)} '
            f'subject predicted {esc(pos)}. <i class="d fn"></i> FN: false negative, an {esc(pos)} '
            f'subject predicted {esc(neg)}. <i class="na"></i> the model did not predict this '
            'subject. Subjects no model gets wrong are not listed.</p>'
            f'<div class="miss-grids">{"".join(grids)}</div>')


def prob_chart(dataset: str, models: list[tuple[Entry, Generalization]], names: dict,
               pos: str, neg: str) -> str:
    """A row per model, a dot per subject at its predicted probability of the positive class,
    coloured by its true class; the 0.5 cut-off as a line. Dots on the wrong side of it are
    the misclassified subjects. Rows are grouped by training: a heading, a colour bar at the
    left edge (away from the dots, whose colours are the classes) and alternate bands."""
    row, head, gap, left, w_plot, right, top = 20, 22, 8, 130, 380, 14, 4
    suffix = _common_affix([e.cell_type for e, _ in models], suffix=True)
    groups = []                                     # [training, color, [(entry, gen)]]
    for e, g in models:
        if groups and groups[-1][0] is e.training:
            groups[-1][2].append((e, g))
        else:
            groups.append([e.training, e.color, [(e, g)]])
    x = lambda v: left + v * w_plot  # noqa: E731
    parts, yy = [], top
    for k, (training, color, rows) in enumerate(groups):
        y0 = yy
        h = head + row * len(rows)
        if k % 2 == 0:
            parts.append(f'<rect class="band" x="0" y="{y0}" width="{left + w_plot + right}" '
                         f'height="{h}" rx="6"/>')
        name = names[training.training_id]
        scaled = any(e.temperature is not None and g.metrics_cal.get("points") for e, g in rows)
        short = name if len(name) <= 40 else name[:39] + "…"
        group = [f'<rect class="gbar" {_c(color)} x="0" y="{y0 + 3}" width="4" height="{h - 6}" rx="2"/>'
                 f'<text class="ghead" x="12" y="{y0 + 15}" data-tip="{esc(name)}">{esc(short)}'
                 + ('<tspan class="cal ts-mark"> · T-scaled</tspan>' if scaled else '') + '</text>']
        yy += head
        for e, g in rows:
            cy = yy + row / 2
            ct = e.cell_type[:len(e.cell_type) - len(suffix)] if suffix else e.cell_type
            cal = {(sub, i): p for i, (sub, _, p) in enumerate(g.metrics_cal.get("points") or [])}
            dots = []
            for i, (sub, y, prob) in enumerate(g.metrics["points"]):
                truth = pos if y == 1 else neg
                wrong = (prob >= 0.5) != (y == 1)
                variants = [("", prob, "")]
                if e.temperature is not None and (sub, i) in cal:
                    variants = [(" raw", prob, ""),
                                (" cal", cal[(sub, i)], f" (unscaled {prob:.2f}, T = {e.temperature:.2f})")]
                for kind, p, extra in variants:
                    tip = (f"{name} · {e.cell_type}: {sub + ', ' if sub else ''}{truth}, "
                           f"p({pos}) = {p:.2f}{extra}" + (" (misclassified)" if wrong else ""))
                    dots.append(f'<circle class="pdot {"pos" if y == 1 else "neg"}{kind}" '
                                f'cx="{x(p):.1f}" cy="{cy:.1f}" r="4" data-tip="{esc(tip)}"/>')
            group.append(f'<line class="rowline" x1="{x(0)}" x2="{x(1)}" y1="{cy:.1f}" y2="{cy:.1f}"/>'
                         f'<text class="tick" x="20" y="{cy + 4:.1f}" data-tip="{esc(e.cell_type)}">'
                         f'{esc(ct if len(ct) <= 18 else ct[:17] + "…")}</text>' + "".join(dots))
            yy += row
        parts.append(f'<g data-ts="{esc(training.training_id)}">{"".join(group)}</g>' if scaled
                     else "".join(group))
        yy += gap
    yy -= gap
    svg = Svg(left + w_plot + right, int(yy + 40), f"Predicted probabilities on {dataset}")
    for t in (0, 0.25, 0.5, 0.75, 1):
        svg.add(f'<line class="{"thr" if t == 0.5 else "grid"}" x1="{x(t):.1f}" x2="{x(t):.1f}" '
                f'y1="{top}" y2="{yy + 2}"/>')
        svg.add(f'<text class="tick" x="{x(t):.1f}" y="{yy + 16}" text-anchor="middle">{t:g}</text>')
    svg.add(f'<text class="axis-title" x="{x(0.5):.1f}" y="{yy + 33}" text-anchor="middle">'
            f'predicted probability of {esc(pos)}</text>')
    # bands first, then grid and cut-off, then the rows on top
    svg.parts = [p for p in parts if 'class="band"' in p] + svg.parts + [
        p for p in parts if 'class="band"' not in p]
    return str(svg)


def probability_section(entries: list[Entry], names: dict, pos: str, neg: str) -> str:
    order = {}
    for e in entries:
        order.setdefault(e.training.training_id, len(order))
    ordered = sorted(entries, key=lambda e: (order[e.training.training_id], _natural(e.cell_type)))
    charts = []
    for d in sorted({g.cohort for e in entries for g in e.gens}):
        models = [(e, g) for e in ordered if (g := _latest_gen(e, d, "points")) is not None]
        if models:
            charts.append(f'<div class="panel"><h4>{esc(d)}</h4>'
                          f'{prob_chart(d, models, names, pos, neg)}</div>')
    if not charts:
        return ""
    by_training = {}
    for e in ordered:
        by_training.setdefault(e.training.training_id, []).append(e)
    switches = [f'<span class="ts-item"><i class="swatch" {_c(es[0].color)}></i>{esc(names[tid])}{sw}</span>'
                for tid, es in by_training.items() if (sw := _ts_switch(es))]
    switch_row = ('<p class="small ts-row"><span class="muted">Temperature scaling, fitted on the '
                  'nested CV out-of-fold predictions; the cut-off and the order of the subjects '
                  'stay the same:</span> ' + " ".join(switches) + '</p>') if switches else ""
    return ('<h3>Predicted probabilities</h3>'
            f'<p class="muted small">A dot per subject at the probability the model gives {esc(pos)} '
            f'(<i class="d fp"></i> true {esc(pos)}, <i class="d fn"></i> true {esc(neg)}); the '
            'line marks the 0.5 cut-off, so dots on the wrong side of it are misclassified. Many '
            'subjects of one class on the wrong side while the classes are still in the right '
            'order (good AUC) means the cut-off, not the ranking, fails on this cohort. The latest '
            'evaluation per model and cohort.</p>' + switch_row +
            f'<div class="charts probs">{"".join(charts)}</div>')


def generalization_section(entries: list[Entry], names: dict, pos: str = "AD",
                           neg: str = "control") -> str:
    rows = []
    for e in entries:
        for g in e.gens:
            auc = _num(g.metrics.get("roc_auc"))
            ref, ref_kind = e.reference_auc
            delta = auc - ref if not (math.isnan(auc) or math.isnan(ref)) else math.nan
            cls = "neg-text" if delta < -0.05 else "pos-text" if delta > 0.05 else ""
            ref_note = "" if e.cv_is_auc else ' <span class="muted" data-tip="no CV AUC logged: Δ is against the single test split">(test)</span>'
            rows.append(
                f'<tr><td><i class="swatch" {_c(e.color)}></i>{esc(names[e.training.training_id])}'
                f'{_ts_switch([e])}</td>'
                f'<td>{esc(e.cell_type)}</td><td>{esc(g.cohort)}</td>'
                f'<td class="num" data-sort="{ref}">{fmt(ref)}{ref_note}</td>'
                f'<td class="num">{_auc_ci(e.test) if e.test.get("roc_auc") is not None else fmt(e.test_auc)}</td>'
                f'<td class="num" data-sort="{auc}">{_auc_ci(g.metrics)}</td>'
                f'<td class="num {cls}">{"" if math.isnan(delta) or delta < 0 else "+"}{fmt(delta)}</td>'
                f'<td class="num">{_p(g.metrics.get("auc_p"))}</td>'
                f'<td class="num">{fmt(_num(g.metrics.get("balanced_accuracy")))}</td>'
                f'<td class="num">{fmt(_num(g.metrics.get("mcc")))}</td>'
                f'<td class="num" data-sort="{_num(g.metrics.get("log_loss"))}">'
                f'{_tv(e, fmt(_num(g.metrics.get("log_loss")), 2), fmt(_num(g.metrics_cal.get("log_loss")), 2))}</td>'
                f'<td class="num">{fmt(g.metrics.get("n"))}</td>'
                f'<td>{_state_badge(_state(g.evaluation))} '
                f'<a href="#t-{esc(e.training.training_id)}" class="muted">{esc(g.evaluation.evaluation_id)}</a></td></tr>')
    if not rows:
        return ('<p class="callout">No generalisation evaluations are recorded for these trainings '
                'yet. Run <code>binn/binn_generalize.ipynb</code> for a training and it will show '
                'up here.</p>')
    return ('<div class="table-wrap"><table class="metrics sortable"><thead><tr><th>Training</th>'
            '<th>Cell type</th><th>Cohort</th>'
            '<th data-tip="the CV estimate of the ROSMAP AUC (mean over the outer folds)">ROSMAP CV AUC</th>'
            '<th data-tip="one held-out split, with its 95% bootstrap interval">ROSMAP test AUC</th>'
            '<th data-tip="AUC on the external cohort, with its 95% bootstrap interval">External AUC</th>'
            '<th data-tip="external minus ROSMAP CV AUC (minus test AUC where no CV AUC was logged)">Δ AUC</th>'
            f'<th data-tip="permutation test: chance of an AUC this high with shuffled labels ({N_RESAMPLE} shuffles)">p</th>'
            '<th>Bal. acc.</th><th>MCC</th>'
            '<th data-tip="calibration: lower is better; overconfident wrong predictions raise it">Log loss</th>'
            '<th>n</th><th>Evaluation</th></tr></thead><tbody>' + "".join(rows)
            + "</tbody></table></div>"
            '<p class="muted small">With few subjects the intervals are wide: overlapping '
            'intervals mean the models cannot be ranked on this cohort.</p>'
            + probability_section(entries, names, pos, neg))


def _shap_legend(pos: str, neg: str) -> str:
    return (f'<div class="legend"><span><i class="swatch pos"></i>higher expression → {esc(pos)}</span>'
            f'<span><i class="swatch neg"></i>higher expression → {esc(neg)}</span>'
            '<span><i class="swatch neu"></i>no clear direction</span></div>')


def shap_entry(e: Entry, name: str, pnames: dict, pos: str) -> str:
    """One training x cell type: top genes, top pathways per layer and the Sankey."""
    out = ['<div class="grid2">']
    if e.gene_shap is not None:
        top = e.gene_shap.head(TOP_GENES)
        rows = [(r.gene, r.importance, _num(r.direction),
                 f"{r.gene}: mean |SHAP| {fmt(r.importance)}"
                 + ("" if math.isnan(_num(r.direction)) else
                    f", corr(expression, SHAP) {fmt(r.direction, 2)}"))
                for r in top.itertuples()]
        out.append(f'<div><h4>Top {len(rows)} genes</h4>'
                   f'{bar_chart(rows, f"Top genes by mean absolute SHAP, {name}", "mean |SHAP|")}</div>')
    if e.pathway_shap is not None:
        for layer, grp in e.pathway_shap.groupby("layer"):
            top = grp.head(TOP_PATHWAYS)
            rows = [(pnames.get(r.node, r.node), r.importance, float(np.sign(r.weight)),
                     f"{pnames.get(r.node, r.node)} ({r.node}), layer {layer}: "
                     f"importance {fmt(r.importance)}, SHAP weight {fmt(r.weight)}")
                    for r in top.itertuples()]
            out.append(f'<div><h4>Layer {layer}: top {len(rows)} pathways</h4>'
                       + bar_chart(rows, f"Top pathways in layer {layer}, {name}",
                                   "importance") + "</div>")
    out.append("</div>")
    if e.layered is not None:
        chart = sankey_chart(e.layered, pnames, pos, f"SHAP flow through the network, {name}",
                             gene_shap=e.gene_shap)
        mismatch = _sankey_gene_mismatch(e)
        if mismatch:
            out.append(f'<p class="muted small">{esc(mismatch)}</p>')
        if chart:
            out.append(f'<h4>Flow through the network: top {SANKEY_TOP} nodes per layer</h4>'
                       f'<p class="muted small">Band width: share of each layer\'s total '
                       f'importance, each node counted once and split over its edges; the '
                       f'genes are those of the bars above (mean |SHAP|). Colour: as in the '
                       f'bars; grey = the other nodes of that layer merged. Hover for names '
                       f'and values.</p>'
                       f'<div class="sankey">{chart}</div>')
    return "".join(out)


def _sankey_gene_mismatch(e: Entry) -> str:
    """A note when the Sankey's top genes are not the top genes of the gene-level SHAP."""
    if e.layered is None or e.gene_shap is None:
        return ""
    imp = e.gene_shap.set_index("gene")["importance"]
    only_bars, only_sankey = check_top_genes(e.layered, imp, SANKEY_TOP)
    if not only_bars and not only_sankey:
        return ""
    msg = (f"{e.training.training_id} {e.cell_type}: the Sankey's top {SANKEY_TOP} genes differ "
           f"from the gene-level SHAP (only in the bars: {', '.join(only_bars) or '-'}; "
           f"only in the Sankey: {', '.join(only_sankey) or '-'}). These genes have no "
           f"edge in the layered SHAP table.")
    print(f"bbtx.report: {msg}", file=sys.stderr)
    return msg


def _chip(text: str, direction: float, tip: str) -> str:
    cls = "pos" if direction > 0.1 else "neg" if direction < -0.1 else "neu"
    short = text if len(text) <= 40 else text[:38] + "…"
    return f'<span class="chip" data-tip="{esc(tip)}"><i class="swatch {cls}"></i>{esc(short)}</span>'


def shap_preview(e: Entry, pnames: dict, n_genes: int = 3) -> str:
    """One line for a closed SHAP block: the top genes and the top pathway."""
    parts = []
    if e.gene_shap is not None and len(e.gene_shap):
        chips = "".join(_chip(r.gene, _num(r.direction), f"{r.gene}: mean |SHAP| {fmt(r.importance)}")
                        for r in e.gene_shap.head(n_genes).itertuples())
        parts.append(f'<span class="pv"><span class="muted">top genes</span>{chips}</span>')
    if e.pathway_shap is not None and len(e.pathway_shap):
        r = e.pathway_shap.iloc[0]  # sorted by importance over all layers
        name = pnames.get(r.node, r.node)
        parts.append(f'<span class="pv"><span class="muted">top pathway</span>'
                     + _chip(name, float(np.sign(r.weight)),
                             f"{name} ({r.node}), layer {r.layer}: SHAP weight {fmt(r.weight)}")
                     + '</span>')
    return "".join(parts)


def _has_shap(e: Entry) -> bool:
    return e.gene_shap is not None or e.pathway_shap is not None


def shap_section(entries: list[Entry], names: dict, pnames: dict, pos: str, neg: str) -> str:
    with_shap = [e for e in entries if _has_shap(e)]
    if not with_shap:
        return ('<p class="callout">None of these trainings has SHAP values yet. Run '
                '<code>python shap_analysis/shap_pipeline.py --training TRAINING_ID</code> '
                'and regenerate the report.</p>')
    ids = list(dict.fromkeys(e.training.training_id for e in with_shap))
    links = ", ".join(f'<a href="#shap-{esc(t)}">{esc(names[t])}</a>' for t in ids)
    compared = sum(e.gene_shap is not None for e in with_shap) >= 2 or \
        sum(e.pathway_shap is not None for e in with_shap) >= 2
    out = [f'<p class="muted">Which genes and pathways the models rely on, and how far they agree. '
           f'Genes are ranked by mean |SHAP| over the test subjects; pathways by the importance '
           f'(activation × gradient) of each BINN node, all layers together. '
           f'SHAP values exist for {len(with_shap)} training × cell type result'
           f'{"s" if len(with_shap) != 1 else ""}; each one\'s top genes, pathways and network '
           f'flow are in its card under Trainings: {links}.</p>']
    if not compared:
        out.append('<p class="callout">Comparing trainings needs SHAP values for at least two of '
                   'them.</p>')
    out.append(_shap_comparison(with_shap, names, pnames))
    return "".join(out)


@dataclass
class Consensus:
    """One gene / pathway summarised over the compared trainings."""

    key: str
    name: str
    median: float   # median rank, inf where missing in most trainings
    hits: int       # trainings with it in the top RANK_DEPTH[kind]
    in_top_k: int   # trainings with it in the top TOP_K
    score: float    # mean reciprocal rank, the last tie-break


def consensus(ranks: list[pd.Series], pnames: dict, depth: int) -> list[Consensus]:
    """Every gene / pathway in some training's top `depth`, most consistent first."""
    keys = dict.fromkeys(k for r in ranks for k in r.index[:depth])
    out = []
    for k in keys:
        rs = [float(r[k]) if k in r.index else math.inf for r in ranks]
        out.append(Consensus(k, pnames.get(k, k), float(np.median(rs)),
                             sum(x <= depth for x in rs), sum(x <= TOP_K for x in rs),
                             float(np.mean([1 / x for x in rs]))))
    return sorted(out, key=lambda c: (c.median, -c.hits, -c.score))


def _names(cs: list[Consensus], limit: int = 8) -> str:
    shown = ", ".join(esc(c.name) for c in cs[:limit])
    return shown + (f" and {len(cs) - limit} more" if len(cs) > limit else "")


def _shared_text(cs: list[Consensus], n: int, kind: str) -> str:
    every = [c for c in cs if c.in_top_k == n]
    text = ""
    if every or n < 3:  # with many trainings an empty "every" says little: skip it
        text = f"In the top {TOP_K} of every training: <b>{len(every)}</b>"
        text += f" ({_names(every)})." if every else "."
    if n >= 3:  # with many trainings "every" is rarely anyone: say how widely shared instead
        half = math.ceil(n / 2)
        most = [c for c in cs if c.in_top_k >= half]
        if most:
            most.sort(key=lambda c: (-c.in_top_k, c.median))
            text += (f" In the top {TOP_K} of at least half of them ({half} of {n}): "
                     f"<b>{len(most)}</b> ({_names(most)}).")
        else:
            best = max((c.in_top_k for c in cs), default=0)
            widest = sorted((c for c in cs if c.in_top_k == best), key=lambda c: c.median)
            if best:
                text += (f" Most widely shared {kind}: {_names(widest)}, in the top {TOP_K} of "
                         f"{best} of {n} trainings ({best / n:.0%}).")
    return text


def _shap_comparison(with_shap: list[Entry], names: dict, pnames: dict) -> str:
    html_parts = []
    for kind, attr, key_col in (("genes", "gene_shap", "gene"), ("pathways", "pathway_shap", "node")):
        es = [e for e in with_shap if getattr(e, attr) is not None]
        if len(es) < 2:
            continue
        ranks = {}
        for e in es:
            df = getattr(e, attr)
            r = pd.Series(np.arange(1, len(df) + 1), index=df[key_col].to_numpy())
            ranks[_entry_key(e)] = r[~r.index.duplicated()]
        series = [ranks[_entry_key(e)] for e in es]
        depth = RANK_DEPTH[kind]
        cs = consensus(series, pnames, depth)
        n = len(es)
        top_sets = [set(r.index[:TOP_K]) for r in series]
        pairs = [len(a & b) / len(a | b) for i, a in enumerate(top_sets)
                 for b in top_sets[i + 1:] if a | b]
        best = cs[0] if cs and cs[0].hits else None
        star = ""
        if best:
            med = f">{depth}" if best.median > depth else f"{best.median:g}"
            ident = "" if best.name == best.key else f" <code>{esc(best.key)}</code>"
            star = (f'<p class="callout star">★ Overall top {kind[:-1]}: <b>{esc(best.name)}</b>{ident}. '
                    f'Median rank {med} over {n} trainings; in the top {depth} of '
                    f'{best.hits} of them ({best.hits / n:.0%}) and the top {TOP_K} of '
                    f'{best.in_top_k}.</p>')
        html_parts.append(
            f'<div class="panel shap-kind"><h3>{kind.capitalize()} across trainings</h3>' + star
            + f'<div class="pair"><div><h4>Rank in each training</h4><p class="muted">Rank of each {kind[:-1]} within each training (1 = most important; '
            f'empty = below rank {depth} or not in that model). Right: the median rank over '
            f'the trainings (a missing rank counts as worst) and in how many of them the {kind[:-1]} '
            f'is in the top {depth}. Rows are sorted by median rank, then by that count. '
            + _shared_text(cs, n, kind) + '</p>'
            + rank_heatmap(es, names, ranks, cs[:HEATMAP_ROWS], f"Rank of top {kind} across trainings", depth)
            + f'</div><div><h4>Overlap of the top {TOP_K} {kind}</h4>'
            f'<p class="muted">Jaccard index of each pair\'s top-{TOP_K} sets: shared {kind} '
            f'divided by all {kind} in either set (1 = same set, 0 = nothing shared). '
            f'Mean over pairs: <b>{fmt(float(np.mean(pairs)) if pairs else math.nan, 2)}</b>.</p>'
            + jaccard_heatmap(es, names, top_sets, kind, f"Jaccard overlap of top {kind}") + '</div></div></div>')
    return f'<div class="panels">{"".join(html_parts)}</div>' if html_parts else ""


def _cohort_run(g: Generalization) -> str:
    """The cohort's preprocessing run and what it recorded about its genes and subjects."""
    try:
        run = g.evaluation.data_run
    except Exception:  # renamed or not copied: the evaluation itself is still shown
        ref = g.evaluation.info.get("data_run") or {}
        return (f'cohort run <code>{esc(ref.get("run", "?"))}</code> <span class="muted">(not found)'
                f'</span> · {esc(g.scaling)}')
    bits = [f'cohort run <code>{esc(run.run_id)}</code>', esc(g.scaling)]
    genes_from = run.settings.get("genes_from")
    prep = next((st.get("details") or {} for st in reversed(run.info.get("steps") or [])
                 if st.get("step") == "preprocessed"), {})
    if prep.get("n_genes"):
        bits.append(f'{esc(prep["n_genes"])} model genes')
    if genes_from:
        bits.append(f'genes from {esc(genes_from)}')
    if run.info.get("note"):
        bits.append(esc(run.info["note"]))
    return " · ".join(bits)


def _kv(rows: list[tuple], cls: str = "") -> str:
    """Label / value pairs as a small grid; values are HTML. A third item True: the value takes
    the rest of the row (in a two-pairs-per-row grid)."""
    return (f'<dl class="kv {cls}">' + "".join(
        f'<dt>{esc(r[0])}</dt><dd{" class=wide" if len(r) > 2 and r[2] else ""}>{r[1]}</dd>'
        for r in rows) + '</dl>') if rows else ""


def _file_line(label: str, path: Path | None) -> str:
    """A file name on one line, cut with … when long; the whole name on hover."""
    if path is None:
        return f'<p class="file muted">no {esc(label)} file found</p>'
    return f'<p class="file muted" data-tip="{esc(path.name)}">{esc(label)}: {esc(path.name)}</p>'


def _generalization_box(e: Entry, g: Generalization, pos: str, neg: str,
                        gen_datasets: list[str]) -> str:
    m = g.metrics
    ev = g.evaluation
    state = _state(ev)
    tone = _gen_tone(g.cohort, gen_datasets)
    cm = _confusion(m["cm"], pos, neg, tone) if m.get("cm") else ""
    auc = _num(m.get("roc_auc"))
    ref, ref_kind = e.reference_auc
    delta = auc - ref if not (math.isnan(auc) or math.isnan(ref)) else math.nan
    rows = []
    if not math.isnan(auc):
        rows.append(("AUC", _auc_ci(m), True))
        rows.append(("p", _p(m.get("auc_p"))))
        if not math.isnan(delta):
            rows.append((f"vs ROSMAP {ref_kind}", f'{"+" if delta >= 0 else ""}{fmt(delta, 2)}'))
    if "log_loss" in m:
        rows += [("bal. acc.", fmt(_num(m.get("balanced_accuracy")), 2)),
                 ("MCC", fmt(_num(m.get("mcc")), 2)),
                 ("log loss", _tv(e, fmt(_num(m.get("log_loss")), 2),
                                  fmt(_num(g.metrics_cal.get("log_loss")), 2))),
                 ("Brier", _tv(e, fmt(_num(m.get("brier")), 2),
                               fmt(_num(g.metrics_cal.get("brier")), 2)))]
    lines = []
    wrong = m.get("wrong")
    if wrong is not None:
        label = lambda y: pos if y == 1 else neg  # noqa: E731
        cal = dict((sub, prob) for sub, _, prob in g.metrics_cal.get("wrong") or [])
        lines.append(f'<span class="muted">misclassified ({len(wrong)}):</span> ' + (", ".join(
            f'{esc(sub)} <span class="muted">({esc(label(y))}, p='
            + _tv(e, f"{prob:.2f}", f"{cal[sub]:.2f}" if sub in cal else f"{prob:.2f}") + ')</span>'
            for sub, y, prob in wrong) or "none"))
    if ev.info.get("note"):
        lines.append(f'<span class="muted">note:</span> {esc(ev.info["note"])}')
    lines.append(_cohort_run(g))
    return (f'<div class="ct gen"><h4>{esc(g.cohort)} · {esc(e.cell_type)} {_state_badge(state)}</h4>'
            f'{cm}{_kv(rows, "pairs")}' + "".join(f'<p class="small">{line}</p>' for line in lines)
            + f'<p class="file muted">evaluation {esc(ev.evaluation_id)}</p></div>')


def training_card(t: Training, es: list[Entry], name: str, pos: str, neg: str,
                  figures: bool, pnames: dict, gen_datasets: list[str]) -> str:
    info = t.info
    created = info.get("created")
    created = created if isinstance(created, dict) else {}
    state = _state(t)
    slot = es[0].color
    settings = {k: t.settings[k] for k in SETTING_KEYS if k in t.settings}
    rows = [("id", f"<code>{esc(t.training_id)}</code>"),
            ("run", f"{esc(t.run.variant)} / {esc(t.run.params)} / <code>{esc(t.run.run_id)}</code>"),
            ("created", f"{esc(_when(created.get('time')))} by {esc(created.get('user') or '?')}"),
            ("code", esc(_commit(created))),
            ("finished", esc(_when(info.get("finished"))) if info.get("finished") else "–")]
    if info.get("note"):
        rows.append(("note", esc(info["note"])))
    run_note = t.run.info.get("note")
    if run_note:
        rows.append(("run note", esc(run_note)))
    notes = info.get("notes") or []
    for n in [notes] if isinstance(notes, (str, dict)) else notes:
        if isinstance(n, dict):  # {"time", "user", "text"} as add_note writes them
            rows.append(("note", f"{esc(n.get('text'))} <span class='muted'>"
                                 f"{esc(_when(n.get('time')))} {esc(n.get('user') or '')}</span>"))
        elif n:  # older records keep notes as plain text
            rows.append(("note", esc(n)))
    if settings:
        rows.append(("settings", " · ".join(f"{esc(k)} {esc(v)}" for k, v in settings.items())))
    if info.get("failures"):
        rows.append(("failures", f"{len(info['failures'])} recorded "
                                 f"(<code>python -m bbtx --training {esc(t.training_id)}</code>)"))
    dl = "".join(f"<dt>{k}</dt><dd>{v}</dd>" for k, v in rows)

    per_ct = []
    for e in es:
        hp = [(k.removeprefix("hp_"), esc(fmt(e.logged[k]))) for k in HP_KEYS if k in e.logged]
        cm = _confusion(e.test["cm"], pos, neg) if e.test.get("cm") else ""
        oof_auc, oof_ci = e.oof
        cv = []
        if e.cv_is_auc:
            cv.append((f"{e.cv_kind} AUC", f"{fmt(e.cv_mean)} ± {fmt(e.cv_std, 2)}", True))
        if not math.isnan(oof_auc):
            cv.append(("pooled out-of-fold", fmt(oof_auc) + (
                f' <span class="muted">[{fmt(oof_ci[0], 2)}, {fmt(oof_ci[1], 2)}]</span>'
                if oof_ci else ""), True))
        # an AUC with its interval is too long to share a row with another pair
        test = cv + ([("test AUC (one split)", _auc_ci(e.test), True),
                 ("log loss", _tv(e, fmt(_num(e.test.get("log_loss")), 2),
                                  fmt(_num(e.test_cal.get("log_loss")), 2))),
                 ("Brier", _tv(e, fmt(_num(e.test.get("brier")), 2),
                               fmt(_num(e.test_cal.get("brier")), 2)))]
                if e.test.get("roc_auc") is not None else [])
        if e.temperature is not None:
            test.append(("temperature", f'{e.temperature:.2f} <span class="muted">(from '
                         f'{esc(e.oof_file.name)})</span>', True))
        per_ct.append(f'<div class="ct"><h4>{esc(e.cell_type)}</h4>{cm}{_kv(test, "pairs")}'
                      + (f'<p class="kv-title">hyperparameters</p>{_kv(hp, "pairs")}' if hp else
                         '<p class="small muted">no hyperparameters logged</p>')
                      + _file_line("predictions", e.prediction_file) + '</div>')
    gens = [_generalization_box(e, g, pos, neg, gen_datasets) for e in es for g in e.gens]
    figs = ""
    if figures:
        started = t.settings.get("started_as") or ""
        curves = sorted(f for f in (t.dir / "results").glob(f"{started}*training_curves_*.png")
                        if any(f"_{e.cell_type}_" in f.name or f.name.endswith(f"_{e.cell_type}.png")
                               for e in es)) if (t.dir / "results").is_dir() else []
        if curves:
            figs = ("<details><summary>Training curves</summary><div class='figs'>"
                    + "".join(_figure(f) for f in curves) + "</div></details>")
    shap_es = [e for e in es if _has_shap(e)]
    shap = ""
    if shap_es:
        explain = (_shap_legend(pos, neg)
                   + '<p class="muted small">Genes: mean |SHAP| over the test subjects; colour from the '
                   'correlation between a gene\'s expression and its SHAP value. Pathways: layer-wise '
                   f'SHAP weight of each BINN node; colour is its sign (positive → {esc(pos)}).</p>')
        # closed by default: a line with the top genes and pathway, the charts on click
        shap = (f'<div class="shap-blocks" id="shap-{esc(t.training_id)}"><h4 class="sub">SHAP</h4>'
                + "".join(f'<details class="shap"><summary><b>{esc(e.cell_type)}</b>'
                          f'{shap_preview(e, pnames)}</summary>{explain}'
                          + shap_entry(e, f"{name} · {e.cell_type}", pnames, pos) + '</details>'
                          for e in shap_es) + '</div>')
    if len(per_ct) == 1 and len(gens) == 1:  # one of each: side by side, labelled
        boxes = ('<div class="cts">'
                 + per_ct[0].replace('<div class="ct">', '<div class="ct"><span class="kicker">'
                                     'Held-out test</span>', 1)
                 + gens[0].replace('<div class="ct gen">', '<div class="ct gen"><span class="kicker">'
                                   'Generalisation</span>', 1) + '</div>')
    else:
        boxes = (f'<div class="cts">{"".join(per_ct)}</div>'
                 + (f'<h4 class="sub">Generalisation</h4><div class="cts">{"".join(gens)}</div>'
                    if gens else ""))
    wide = len(per_ct) + len(gens) > 3  # an open SHAP block widens the card in CSS
    return (f'<article class="card{" wide" if wide else ""}" id="t-{esc(t.training_id)}">'
            f'<header><i class="swatch big" {_c(slot)}></i><h3>{esc(name)}</h3>'
            f'<span class="label">{esc(t.model.upper())}</span>{_state_badge(state)}'
            f'{_ts_switch(es)}</header>'
            f'<dl>{dl}</dl>' + boxes
            + shap + f'{figs}</article>')


CSS = """
:root{--gen0:#3b4250;--gen1:#9b7b62;color-scheme:light;--background:#faf8f5;--card:#ffffff;--secondary:#f0ebe3;--border:#ddd5cb;
--foreground:#2c2824;--muted-foreground:#716761;--primary:#197775;
--badge-pending-bg:#fef0dc;--badge-pending-fg:#8c3e00;--badge-rejected-bg:#fee2e2;--badge-rejected-fg:#991b1b;--badge-draft-bg:#ede8e1;--badge-draft-fg:#6b6056;
--s0:#9c9c9c;--s1:#257de0;--s2:#f47230;--s3:#00b894;--s4:#f2a600;--s5:#ee7fac;--s6:#008a17;--s7:#6a4ce2;--s8:#ec4647;
--pos:#ec4647;--neg:#257de0;--neu:#b4b4b4;
--q0:#0e3d7e;--q1:#1757ac;--q2:#2370cd;--q3:#519ced;--q4:#84b9f3;--q5:#b6d5f8;--q6:#cce3fd;--badge-offer-fg:#065f46;--destructive:#c43b3b;
--qt-strong:#ffffff;--qt-dark:#191919}
@media (prefers-color-scheme:dark){:root:where(:not([data-theme="light"])){color-scheme:dark;--background:#1a1816;
--card:#231f1c;--secondary:#2e2926;--border:#3d3830;--foreground:#f0ebe3;--muted-foreground:#958c84;--primary:#2db8b4;
--badge-pending-bg:#2e1a00;--badge-pending-fg:#f5a84b;--badge-rejected-bg:#300a0a;--badge-rejected-fg:#f87171;--badge-draft-bg:#2a2521;--badge-draft-fg:#a09080;
--s0:#6b6b6b;--s1:#338ced;--s2:#e76624;--s3:#00a888;--s4:#d28e05;--s5:#e24d8b;--s6:#0aac23;--s7:#9887ef;--s8:#eb6263;--gen0:#d6dbe4;--gen1:#b89a80;
--pos:#eb6263;--neg:#338ced;--neu:#5c5c5c;
--q0:#0e3d7e;--q1:#1757ac;--q2:#2370cd;--q3:#519ced;--q4:#84b9f3;--q5:#b6d5f8;--q6:#cce3fd;--badge-offer-fg:#34d399;--destructive:#f87171;--qt-strong:#ffffff;--qt-dark:#191919}}
:root[data-theme="dark"]{color-scheme:dark;--background:#1a1816;--card:#231f1c;--secondary:#2e2926;--border:#3d3830;
--foreground:#f0ebe3;--muted-foreground:#958c84;--primary:#2db8b4;
--badge-pending-bg:#2e1a00;--badge-pending-fg:#f5a84b;--badge-rejected-bg:#300a0a;--badge-rejected-fg:#f87171;--badge-draft-bg:#2a2521;--badge-draft-fg:#a09080;
--s0:#6b6b6b;--s1:#338ced;--s2:#e76624;--s3:#00a888;--s4:#d28e05;--s5:#e24d8b;--s6:#0aac23;--s7:#9887ef;--s8:#eb6263;--gen0:#d6dbe4;--gen1:#b89a80;
--pos:#eb6263;--neg:#338ced;--neu:#5c5c5c;
--q0:#0e3d7e;--q1:#1757ac;--q2:#2370cd;--q3:#519ced;--q4:#84b9f3;--q5:#b6d5f8;--q6:#cce3fd;--badge-offer-fg:#34d399;--destructive:#f87171;--qt-strong:#ffffff;--qt-dark:#191919}
*{box-sizing:border-box}
body{margin:0;background:var(--background);color:var(--foreground);font:15px/1.5 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
main{max-width:1760px;margin:0 auto;padding:32px 32px 80px}
main p,.legend,.callout{max-width:1100px}
h1{font-size:28px;margin:0 0 4px;letter-spacing:-.01em}h2{font-size:20px;margin:44px 0 12px}
h3{font-size:16px;margin:22px 0 8px;display:flex;align-items:center;gap:8px}h4{font-size:13px;margin:14px 0 6px;color:var(--muted-foreground);font-weight:600}
a{color:var(--primary);text-decoration:none}a:hover{text-decoration:underline}
code{font:12px ui-monospace,Consolas,monospace;background:var(--secondary);padding:1px 4px;border-radius:4px}
.muted{color:var(--muted-foreground)}.small{font-size:12.5px;margin:4px 0}
nav{display:flex;gap:16px;flex-wrap:wrap;margin:16px 0 8px;font-size:14px}
.panel,.card,.summary{background:var(--card);border-radius:12px;padding:18px 20px}
.panel>h3:first-child{margin-top:0}.panels{display:grid;gap:14px;margin-top:14px}.pair>div{min-width:0}.pair>div>h4:first-child{margin-top:4px}.pair>div+div{margin-top:20px}.panel .callout.star{background:var(--background)}
details.shap{margin:8px 0 0;border:1px solid var(--border);border-radius:10px;padding:0 14px}
details.shap>summary{list-style:none;display:flex;flex-wrap:wrap;align-items:center;gap:6px 18px;color:var(--foreground);padding:10px 0}
details.shap>summary::-webkit-details-marker{display:none}
details.shap>summary::before{content:'▸';color:var(--muted-foreground);transition:transform .15s}
details.shap[open]>summary::before{transform:rotate(90deg)}
details.shap[open]>summary{border-bottom:1px solid var(--border);margin-bottom:8px}
details.shap>summary:hover b{color:var(--primary)}
.pv{display:inline-flex;flex-wrap:wrap;align-items:center;gap:6px}.pv>.muted{font-size:12.5px;margin-right:2px}
.chip{display:inline-flex;align-items:center;font-size:12.5px;white-space:nowrap;margin-right:6px}.chip .swatch{margin-right:5px}
details.shap>:last-child{margin-bottom:14px}
.summary h2{margin-top:0}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:12px;margin:20px 0}
.tile{background:var(--card);border-radius:12px;padding:14px 16px}
.tile .big{font-size:28px;font-weight:650;font-variant-numeric:tabular-nums}.tile .muted{font-size:12.5px}
.table-wrap{overflow-x:auto;background:var(--card);border-radius:12px}
.scroll-top{overflow-x:auto;overflow-y:hidden;margin-bottom:4px}.scroll-top>div{height:1px}
.miss-grids{display:flex;flex-wrap:wrap;gap:16px 24px;align-items:flex-start}.miss-grid{max-width:100%}
.miss-grid h4{margin-top:4px}.miss-grid .table-wrap{width:fit-content;max-width:100%}
.miss{width:auto}.miss th{position:static;vertical-align:bottom;padding:6px}.miss td{padding:4px 6px}table.miss td{vertical-align:middle}.miss .gs{border-left:1px solid var(--border)}
.miss th.vt,.miss td.dot{width:24px;min-width:24px;max-width:24px;padding:5px 0;text-align:center}
.miss th.vt span{display:inline-block;writing-mode:vertical-rl;transform:rotate(180deg);white-space:nowrap;font-weight:500}
.miss td.dot .d,.miss td.dot .na{display:block;margin:0 auto}
.na{display:inline-block;position:relative;width:10px;height:10px;vertical-align:-1px}
.na:before,.na:after{content:"";position:absolute;left:50%;top:50%;width:11px;height:1.5px;border-radius:1px;
background:var(--muted-foreground);opacity:.7;transform:translate(-50%,-50%) rotate(45deg)}.na:after{transform:translate(-50%,-50%) rotate(-45deg)}
.d{display:inline-block;width:10px;height:10px;border-radius:50%;vertical-align:-1px}.d.fp{background:var(--pos)}.d.fn{background:var(--neg)}
.cnt{display:inline-block;width:24px;height:6px;border-radius:3px;background:var(--secondary);margin-right:6px;vertical-align:1px;overflow:hidden}
.cnt i{display:block;height:100%;background:var(--muted-foreground)}
table.metrics{border-collapse:collapse;width:100%;font-size:13px}
.metrics th{position:sticky;top:0;background:var(--card);text-align:left;font-weight:600;color:var(--muted-foreground);
padding:10px 8px;border-bottom:1px solid var(--border);white-space:nowrap;cursor:pointer;user-select:none}
.metrics th:hover{color:var(--foreground)}.metrics th.asc:after{content:" ▲"}.metrics th.desc:after{content:" ▼"}
.metrics th.num{text-align:right}.metrics th.num.asc:after,.metrics th.num.desc:after{content:none}.metrics th.num.asc:before{content:"▲ "}.metrics th.num.desc:before{content:"▼ "}
.metrics td:first-child{white-space:nowrap}
.metrics td{padding:8px 8px;border-bottom:1px solid var(--border);vertical-align:top}
.metrics tr:last-child td{border-bottom:0}.metrics tbody tr:hover{background:var(--secondary)}.miss .col-hl{background:var(--secondary)}
td.num{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}
td.best{font-weight:700}td.best:before{content:"● ";color:var(--badge-offer-fg);font-size:9px;vertical-align:2px}
.warn{color:var(--badge-pending-fg);cursor:help}.pos-text{color:var(--badge-offer-fg)}.neg-text{color:var(--destructive)}
.swatch{display:inline-block;width:10px;height:10px;border-radius:3px;background:var(--c,var(--s0));margin-right:6px;vertical-align:0}
.swatch.big{width:14px;height:14px;margin:0}.swatch.pos{background:var(--pos)}.swatch.neg{background:var(--neg)}.swatch.neu{background:var(--neu)}
.legend{display:flex;flex-wrap:wrap;gap:6px 18px;font-size:13px;margin:8px 0;align-items:center}
.legend span{display:inline-flex;align-items:center;gap:4px}.legend svg{overflow:visible}
.charts{display:grid;gap:14px 28px;align-items:start}.charts>div{min-width:0}.charts.perf{grid-template-columns:repeat(auto-fill,minmax(min(600px,100%),1fr))}.charts.rocs{grid-template-columns:repeat(auto-fill,minmax(min(330px,100%),1fr))}
.charts.probs{grid-template-columns:repeat(auto-fill,minmax(min(560px,100%),1fr))}
.thr{stroke:var(--foreground);stroke-width:1.2;stroke-dasharray:3 3;opacity:.7}
.band{fill:var(--secondary);opacity:.55}.gbar{fill:var(--c)}.ghead{fill:var(--foreground);font-size:12px;font-weight:600}
.rowline{stroke:var(--border);stroke-width:1;opacity:.6}
[data-ts]:not(.on) .cal,[data-ts].on .raw{display:none}
.ts-switch{display:inline-flex;align-items:center;gap:5px;margin-left:8px;padding:1px 8px 1px 6px;font:inherit;font-size:11px;line-height:16px;color:var(--muted-foreground);background:none;border:1px solid var(--border);border-radius:999px;cursor:pointer;vertical-align:middle;white-space:nowrap}
.ts-switch:before{content:"";width:7px;height:7px;border-radius:50%;border:1.5px solid currentColor}
.ts-switch[aria-pressed="true"]{color:var(--foreground);background:var(--secondary)}.ts-switch[aria-pressed="true"]:before{background:currentColor}
.ts-row{display:flex;flex-wrap:wrap;align-items:center;gap:6px 14px}.ts-item{display:inline-flex;align-items:center;gap:4px}.ts-item .ts-switch{margin-left:4px}
.ts-mark{fill:var(--muted-foreground);font-weight:400}
.pdot{fill-opacity:.4;stroke:none}.pdot:hover{fill-opacity:1}.pdot.pos{fill:var(--pos)}.pdot.neg{fill:var(--neg)}

.charts .legend{font-size:12px}
svg.chart{max-width:100%;height:auto;overflow:visible;font-size:12px}
.grid{stroke:var(--border);stroke-width:1}.chance{stroke:var(--muted-foreground);stroke-width:1;stroke-dasharray:4 4}
.tick{fill:var(--muted-foreground);font-size:11px}.axis-title{fill:var(--muted-foreground);font-size:12px}
.row-label,.col-label{fill:var(--foreground);font-size:12px}.value{fill:var(--muted-foreground);font-size:11px;font-variant-numeric:tabular-nums}
.range{stroke:var(--c);stroke-width:2;opacity:.55}
.fold{fill:var(--c);fill-opacity:.35;stroke:var(--c);stroke-width:1}
.cvmean{fill:var(--card);stroke:var(--c);stroke-width:2.5}
.test{fill:var(--c);stroke:var(--card);stroke-width:2}
.gen{fill:none;stroke:var(--c);stroke-width:2.5;stroke-linecap:round}path.gen{stroke:var(--muted-foreground);opacity:.7}path.gen.g0{stroke:var(--gen0)}path.gen.g1{stroke:var(--gen1)}.gen-swatch.g0{background:var(--gen0)}.gen-swatch.g1{background:var(--gen1)}
.roc{fill:none;stroke:var(--c);stroke-width:2;stroke-linejoin:round;stroke-linecap:round}
.roc-key{stroke:var(--muted-foreground);stroke-width:2;stroke-linecap:round}
.hit{fill:none;stroke:transparent;stroke-width:12}
.hl-panel.focus .series:not(.on) .roc{stroke:var(--neu);opacity:.45}.series.on .roc{stroke-width:3}
.series.off{display:none}
.lg-item{font:inherit;color:inherit;background:none;border:0;padding:2px 4px;margin:0 -4px;border-radius:6px;cursor:pointer;text-align:left}
.lg-item:hover,.lg-item.on{background:var(--secondary)}.lg-item[aria-pressed="false"]{opacity:.45;text-decoration:line-through}
.lg-item:focus-visible{outline:2px solid var(--primary);outline-offset:2px}
.bar.pos{fill:var(--pos)}.bar.neg{fill:var(--neg)}.bar.neu{fill:var(--neu)}.bar.neu-strong{fill:var(--q2)}
.track{fill:var(--secondary)}.sep{stroke:var(--border)}.strong{font-weight:600}.callout.star b{font-weight:650}
.sk-link{fill-opacity:.38}.sk-link:hover{fill-opacity:.75}.sk-link.pos,.sk-node.pos{fill:var(--pos)}.sk-link.neg,.sk-node.neg{fill:var(--neg)}.sk-link.neu,.sk-node.neu{fill:var(--neu)}
.sankey{overflow-x:auto;background:var(--card);border:1px solid var(--border);border-radius:10px;padding:10px}.sankey svg{min-width:900px;width:100%;max-width:1500px;height:auto;display:block}
.sk-node{stroke:var(--card);stroke-width:1}.sk-label{fill:var(--foreground);font-size:11px;paint-order:stroke;stroke:var(--card);stroke-width:3px;stroke-linejoin:round;pointer-events:none}
.cell.empty{fill:var(--secondary)}
.cell.q0{fill:var(--q0)}.cell.q1{fill:var(--q1)}.cell.q2{fill:var(--q2)}.cell.q3{fill:var(--q3)}.cell.q4{fill:var(--q4)}.cell.q5{fill:var(--q5)}.cell.q6{fill:var(--q6)}
.cell-text{font-size:11px;pointer-events:none;font-variant-numeric:tabular-nums;fill:var(--qt-dark)}
.cell-text.q0,.cell-text.q1,.cell-text.q2{fill:var(--qt-strong)}
.cell-text.plain{fill:var(--foreground)}.cell-outline{fill:transparent;stroke-width:2}.cell-outline.none{stroke:var(--border)}.cell-outline.q0{stroke:var(--q0)}.cell-outline.q1{stroke:var(--q1)}.cell-outline.q2{stroke:var(--q2)}.cell-outline.q3{stroke:var(--q3)}.cell-outline.q4{stroke:var(--q4)}.cell-outline.q5{stroke:var(--q5)}.cell-outline.q6{stroke:var(--q6)}
[data-tip]{cursor:default}
.grid2{display:grid;grid-template-columns:repeat(auto-fill,minmax(min(520px,100%),1fr));gap:8px 28px;align-items:start}
.cards{display:grid;gap:14px;align-items:start;grid-template-columns:repeat(auto-fill,minmax(min(620px,100%),1fr))}.card.wide,.card:has(details.shap[open]){grid-column:1/-1}
.card header{display:flex;align-items:center;gap:10px;margin-bottom:8px}.card h3{margin:0}
.card dl{display:grid;grid-template-columns:90px 1fr;gap:3px 12px;margin:0;font-size:13.5px}
.card dt{color:var(--muted-foreground)}.card dd{margin:0}
.cts{display:flex;flex-wrap:wrap;gap:12px;margin-top:12px}.cts.balanced>.ct{flex:0 1 calc((100% - (var(--cols) - 1) * 12px) / var(--cols))}
.ct .kicker{display:block;margin-top:8px;font-size:11px;font-weight:600;text-transform:uppercase;letter-spacing:.05em;color:var(--muted-foreground)}
.ct>h4:first-child{margin-top:8px}.ct .kicker+h4{margin-top:2px}
.ct{background:var(--background);border-radius:10px;padding:4px 14px 10px;flex:1 1 320px;max-width:440px;min-width:0;overflow-wrap:anywhere}
.label{font-size:11px;font-weight:600;letter-spacing:.05em;color:var(--muted-foreground)}
.badge{font-size:11px;font-weight:600;text-transform:uppercase;letter-spacing:.05em;padding:2px 9px;border-radius:100px;background:var(--badge-draft-bg);color:var(--badge-draft-fg)}
.badge.failed{background:var(--badge-rejected-bg);color:var(--badge-rejected-fg)}
.badge.unfinished{background:var(--badge-pending-bg);color:var(--badge-pending-fg)}
table.cm{border-collapse:collapse;font-size:12px;margin:6px 0}
.cm th{font-weight:500;color:var(--muted-foreground);padding:3px 8px;text-align:left;white-space:nowrap}
.kv{display:grid;grid-template-columns:max-content 1fr;gap:2px 10px;margin:8px 0;font-size:12.5px}.kv.pairs{grid-template-columns:repeat(4,max-content);column-gap:8px}.kv.pairs dd{padding-right:14px}.kv dt{color:var(--muted-foreground)}.kv dd.wide{grid-column:span 3}.kv dd{margin:0;font-variant-numeric:tabular-nums;white-space:nowrap}
.ct{container-type:inline-size}@container (max-width:400px){.kv.pairs{grid-template-columns:max-content 1fr}.kv.pairs dd{padding-right:0}.kv dd.wide{grid-column:auto}}
.kv-title{margin:10px 0 -2px;font-size:11px;font-weight:600;letter-spacing:.05em;text-transform:uppercase;color:var(--muted-foreground)}
.file{font-size:11.5px;margin:8px 0 0;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.cm tr:first-child th+th{text-align:center;width:84px;max-width:84px;padding:3px 2px;overflow:hidden;text-overflow:ellipsis}
.cm td{text-align:center;padding:4px 6px;width:84px;min-width:84px;max-width:84px;height:46px;box-sizing:border-box;border:1px solid var(--border);font-variant-numeric:tabular-nums}
.cm td{background:color-mix(in srgb,var(--cm-tone,var(--q2)) var(--a),#ffffff);color:#191919}
.cm.g0{--cm-tone:var(--gen0)}.cm.g1{--cm-tone:var(--gen1)}
.card h4.sub{margin:18px 0 8px}
.cm td b{display:block;font-weight:600;font-size:13px}.cm td span{display:block;font-size:11px;opacity:.8}
.callout{background:var(--card);border:1px dashed var(--border);border-radius:10px;padding:12px 16px;color:var(--muted-foreground)}
.callout.star{border:none;color:var(--foreground);margin:8px 0}
details{margin-top:10px}summary{cursor:pointer;color:var(--primary);font-size:13.5px}
.figs{display:flex;flex-wrap:wrap;gap:12px;margin-top:8px}
figure{margin:0;max-width:480px}figure img{max-width:100%;border-radius:8px;border:1px solid var(--border);background:#fff}
figcaption{font-size:11px;color:var(--muted-foreground)}
#tip{position:fixed;pointer-events:none;background:var(--foreground);color:var(--card);font-size:12.5px;padding:6px 9px;
border-radius:6px;max-width:min(420px,calc(100vw - 16px));overflow-wrap:anywhere;opacity:0;transition:opacity .08s;z-index:9}
.theme{position:fixed;top:12px;right:14px;background:var(--card);color:var(--foreground);border:1px solid var(--border);
border-radius:99px;padding:4px 12px;font-size:12.5px;cursor:pointer}
footer{margin-top:56px;font-size:12px;color:var(--muted-foreground)}
@media print{.theme,#tip,nav{display:none}body{background:#fff}details{display:block}details>*{display:block}
.card,.panel,section{break-inside:avoid}}
"""

JS = """
document.addEventListener('click',e=>{const b=e.target.closest('[data-ts-btn]');if(!b)return;e.stopPropagation();
const k=CSS.escape(b.dataset.tsBtn),on=b.getAttribute('aria-pressed')!=='true';
document.querySelectorAll('[data-ts-btn="'+k+'"]').forEach(x=>x.setAttribute('aria-pressed',on));
document.querySelectorAll('[data-ts="'+k+'"]').forEach(x=>x.classList.toggle('on',on))});
// wide tables: a second horizontal scroll bar above them, kept in step with the table's own
document.querySelectorAll('.top-scroll').forEach(w=>{const bar=document.createElement('div');
bar.className='scroll-top';const inner=document.createElement('div');bar.appendChild(inner);
w.parentNode.insertBefore(bar,w);const fit=()=>{inner.style.width=w.scrollWidth+'px';
bar.style.display=w.scrollWidth>w.clientWidth?'':'none'};fit();addEventListener('resize',fit);
const sync=(a,b)=>()=>{if(b.scrollLeft!==a.scrollLeft)b.scrollLeft=a.scrollLeft};
bar.addEventListener('scroll',sync(bar,w));w.addEventListener('scroll',sync(w,bar))});
// misclassified grids: highlight the hovered model's column, as rows are on hover
document.addEventListener('mouseover',e=>{const c=e.target.closest('.miss [data-col]');
const t=c&&c.closest('table');document.querySelectorAll('.miss .col-hl').forEach(x=>{
if(!t||x.closest('table')!==t||x.dataset.col!==c.dataset.col)x.classList.remove('col-hl')});
if(c)t.querySelectorAll(`[data-col="${c.dataset.col}"]`).forEach(x=>x.classList.add('col-hl'))});
// cell type boxes: as many per row as fit, spread so every row holds the same number where possible
const balance=box=>{const n=box.children.length,w=box.clientWidth;if(!n||!w)return;
const fit=Math.max(1,Math.floor((w+12)/(320+12))),rows=Math.ceil(n/fit),cols=Math.ceil(n/rows);
box.style.setProperty('--cols',cols);box.classList.add('balanced')};
const ro=new ResizeObserver(es=>es.forEach(e=>balance(e.target)));
document.querySelectorAll('.cts').forEach(b=>{balance(b);ro.observe(b)});
const tip=document.getElementById('tip');
document.addEventListener('mouseover',e=>{const t=e.target.closest('[data-tip]');if(!t){tip.style.opacity=0;return}
tip.textContent=t.dataset.tip;tip.style.opacity=1});
document.addEventListener('mousemove',e=>{const r=tip.getBoundingClientRect();
let x=e.clientX+14,y=e.clientY+14;if(x+r.width>innerWidth-8)x=e.clientX-r.width-14;if(y+r.height>innerHeight-8)y=e.clientY-r.height-14;
tip.style.left=Math.max(8,x)+'px';tip.style.top=Math.max(8,y)+'px'});
document.querySelectorAll('table.sortable').forEach(tb=>{tb.querySelectorAll('th').forEach((th,i)=>{th.addEventListener('click',()=>{
const body=tb.tBodies[0];const rows=[...body.rows];const val=r=>{const c=r.cells[i];const v=c.dataset.sort??c.textContent.trim();
const n=parseFloat(v);return isNaN(n)?v:n};
// first click: numbers high to low, text A to Z; later clicks flip the order
const numeric=rows.some(r=>typeof val(r)==='number');
const asc=th.classList.contains('asc')?false:th.classList.contains('desc')?true:!numeric;
tb.querySelectorAll('th').forEach(h=>h.classList.remove('asc','desc'));th.classList.add(asc?'asc':'desc');rows.sort((a,b)=>{const x=val(a),y=val(b);if(x==='–')return 1;if(y==='–')return -1;
return (x>y?1:x<y?-1:0)*(asc?1:-1)});rows.forEach(r=>body.appendChild(r))})})});
const openHash=()=>{const t=location.hash&&document.getElementById(decodeURIComponent(location.hash.slice(1)));
if(t){t.querySelectorAll('details').forEach(d=>d.open=true);t.scrollIntoView()}};
addEventListener('hashchange',openHash);openHash();
// ROC: hover a line or legend item to bring it forward and grey the rest; click an item to hide it
document.querySelectorAll('.hl-panel').forEach(panel=>{let cur=null;
const focus=key=>{if(key===cur)return;cur=key;panel.classList.toggle('focus',!!key);
panel.querySelectorAll('[data-key]').forEach(el=>{const on=!!key&&el.dataset.key===key;el.classList.toggle('on',on);
if(on&&el.tagName==='g')el.parentNode.appendChild(el)})};
const keyOf=t=>{const el=t.closest&&t.closest('[data-key]');
return el&&!el.classList.contains('off')&&el.getAttribute('aria-pressed')!=='false'?el.dataset.key:null};
panel.addEventListener('mouseover',e=>focus(keyOf(e.target)));panel.addEventListener('mouseleave',()=>focus(null));
panel.addEventListener('focusin',e=>focus(keyOf(e.target)));panel.addEventListener('focusout',()=>focus(null));
panel.querySelectorAll('.lg-item').forEach(b=>b.addEventListener('click',()=>{const shown=b.getAttribute('aria-pressed')!=='true';
b.setAttribute('aria-pressed',shown);panel.querySelectorAll('.series[data-key="'+b.dataset.key+'"]').forEach(g=>g.classList.toggle('off',!shown));
cur=undefined;focus(shown?b.dataset.key:null)}))});
const btn=document.querySelector('.theme');btn.addEventListener('click',()=>{const d=document.documentElement;
const dark=d.dataset.theme?d.dataset.theme==='dark':matchMedia('(prefers-color-scheme: dark)').matches;d.dataset.theme=dark?'light':'dark'});
"""


def render(project: Project, entries: list[Entry], *, title: str, summary: Path | None,
           pos: str, neg: str, figures: bool) -> str:
    trainings: list[Training] = []
    for e in entries:
        if e.training not in trainings:
            trainings.append(e.training)
    users = {re.sub(r"^\d{6}_\d{6}_", "", t.training_id).split("_")[0] for t in trainings}
    names = {t.training_id: training_name(t, len(users) > 1) for t in trainings}
    # two trainings with the same name: add the id so they can be told apart
    for tid, n in list(names.items()):
        if list(names.values()).count(n) > 1:
            names[tid] = f"{n} [{tid[7:13]}]"
    cell_types = list(dict.fromkeys(e.cell_type for e in entries))
    # compare like with like: all results for one cell type next to each other
    entries = sorted(entries, key=lambda e: cell_types.index(e.cell_type))
    gen_datasets = sorted({g.cohort for e in entries for g in e.gens})
    pnames = pathway_names(project)

    perf = []
    for ct in cell_types:
        es = [e for e in entries if e.cell_type == ct]
        perf.append(f'<div class="panel"><h3>{esc(ct)}</h3>{score_chart(es, names, gen_datasets)}</div>')
    rocs = []
    for ct in cell_types:
        es = [e for e in entries if e.cell_type == ct
              and ("roc" in e.test or any("roc" in g.metrics for g in e.gens))]
        if es:
            rocs.append(f'<div class="panel hl-panel"><h3>{esc(ct)}</h3>'
                        f'{roc_chart(es, names, ct, gen_datasets)}'
                        f'{series_legend(es, names, lambda e: "test AUC " + fmt(e.test["roc_auc"]) if "roc_auc" in e.test else "", True)}</div>')

    cards = "".join(training_card(t, [e for e in entries if e.training is t], names[t.training_id],
                                  pos, neg, figures, pnames, gen_datasets) for t in trainings)
    now = provenance.now()
    git = (provenance.context().get("git") or {})
    sections = [("summary", "Takeaways"), ("metrics", "Metrics"), ("performance", "CV vs test"),
                ("roc", "ROC curves"), ("generalization", "Generalisation"), ("misclassified", "Misclassified"),
                ("trainings", "Trainings"),
                ("shap", "SHAP agreement")]
    nav = "".join(f'<a href="#{k}">{v}</a>' for k, v in sections if k != "summary" or summary)
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{esc(title)}</title><style>{CSS}</style></head><body>
<button class="theme" type="button">◐ theme</button><div id="tip" role="tooltip"></div>
<main>
<h1>{esc(title)}</h1>
<div class="muted">Dataset <b>{esc(project.dataset)}</b> · {len(trainings)} trainings ·
generated {esc(now.strftime('%Y-%m-%d %H:%M'))} · code {esc((git.get('commit') or '')[:8] or 'unknown')}
{esc(' + uncommitted changes' if git.get('dirty') else '')} · class 1 = {esc(pos)}, class 0 = {esc(neg)}</div>
<nav>{nav}</nav>
{stat_tiles(entries, names)}
<div id="summary">{summary_html(summary)}</div>

<h2 id="metrics">Metrics</h2>
<p class="muted">Held-out test metrics are computed from each training's predictions file (threshold 0.5 where
one is needed). <br> ● marks the best value per cell type. Click a column to sort; hover a header for its meaning.</p>
{metrics_table(entries, names, gen_datasets)}

<h2 id="performance">Cross-validation vs held-out test</h2>
<p class="muted">A wide spread between folds, or a test score far from the CV mean, means the estimate is
unstable: with few subjects one or two patients move the AUC a lot.</p>
{score_legend(gen_datasets)}{series_legend(entries, names)}
<div class="charts perf">{''.join(perf)}</div>

<h2 id="roc">ROC curves</h2>
<p class="muted">Solid: the held-out test set. Dashed and dotted: the external cohorts (the latest
evaluation of each). Hover a curve for its AUC; the legend under a chart highlights or hides a training.</p>
{roc_legend(gen_datasets)}
<div class="charts rocs">{''.join(rocs) or '<p class="callout">No predictions files found.</p>'}</div>

<h2 id="generalization">Generalisation to other cohorts</h2>
{generalization_section(entries, names, pos, neg)}

<h2 id="misclassified">Misclassified subjects</h2>
{misclassified_section(entries, names, pos, neg)}

<h2 id="trainings">Trainings</h2>
<div class="cards">{cards}</div>

<h2 id="shap">SHAP: what the models agree on</h2>
{shap_section(entries, names, pnames, pos, neg)}
<footer>Made with <code>python -m bbtx.report</code> from the run records under
<code>datasets/{esc(project.dataset)}/runs</code>. Every number comes from the training.json / evaluation.json
records and the saved predictions and SHAP files.</footer>
</main><script>{JS}</script></body></html>"""


# =========================================================================== CLI

def select_trainings(project: Project, ids: list[str], run_id: str | None,
                     latest: int | None, finished_only: bool) -> list[Training]:
    if ids:
        return [project.find_training(None, tid, finished_only=False) for tid in ids]
    pool = project.find_run(run_id=run_id).trainings() if run_id else project.trainings()
    pool = [t for t in pool if t.results_by() and (t.finished or not finished_only)]
    return pool[-latest:] if latest else pool


def main(argv: list[str] | None = None) -> Path:
    parser = argparse.ArgumentParser(prog="python -m bbtx.report", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("trainings", nargs="*", metavar="TRAINING_ID",
                        help="trainings to compare, in this order (default: all with results)")
    parser.add_argument("--run", metavar="RUN_ID", help="every training on this run")
    parser.add_argument("--latest", type=int, metavar="N", help="only the N newest trainings")
    parser.add_argument("--finished-only", action="store_true",
                        help="leave out trainings that were never finished")
    parser.add_argument("--cell-types", nargs="+", metavar="CELL_TYPE")
    parser.add_argument("--title", default=None)
    parser.add_argument("--summary", type=Path, metavar="FILE",
                        help="text file with your takeaways, shown at the top")
    parser.add_argument("--positive", default="AD", help="name of class 1 (default: AD)")
    parser.add_argument("--negative", default="control", help="name of class 0 (default: control)")
    parser.add_argument("--no-figures", action="store_true",
                        help="do not embed the training-curve PNGs (smaller file)")
    parser.add_argument("--out", type=Path, help="output .html (default: "
                                                 "<dataset>/figures/reports/<time>_report.html)")
    parser.add_argument("--location", help="name from bbtx/locations.py or a path")
    parser.add_argument("--dataset", default=DEFAULT_DATASET)
    args = parser.parse_args(argv)

    project = Project.at(args.location, args.dataset)
    try:
        trainings = select_trainings(project, args.trainings, args.run, args.latest,
                                     args.finished_only)
    except (FileNotFoundError, ValueError) as e:
        sys.exit(str(e))
    entries = collect(trainings, args.cell_types)
    if not entries:
        sys.exit("No logged results found for these trainings"
                 + (f" and cell types {args.cell_types}" if args.cell_types else "") + ".")

    title = args.title or f"Training comparison · {project.dataset}"
    page = render(project, entries, title=title, summary=args.summary,
                  pos=args.positive, neg=args.negative, figures=not args.no_figures)
    out = args.out or project.figures / "reports" / f"{provenance.now():%y%m%d_%H%M%S}_report.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page, encoding="utf-8")
    n = len({e.training.training_id for e in entries})
    print(f"Report with {n} trainings, {len(entries)} training x cell type results: {out}")
    return out


if __name__ == "__main__":
    main()
