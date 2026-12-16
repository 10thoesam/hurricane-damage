"""Score every saved model and explain why scores fall on the imbalanced test set.

Run:  .venv/bin/python src/evaluate.py
Reads results/preds/*.npz (see data.save_predictions). Missing models are skipped.
Writes results/metrics.csv, metrics_decomposition.csv, metrics_seeds.csv,
threshold.csv and figures/confusion.png, roc.png, shift.png, threshold.png.

Conventions
  * score = P(damage); predict damage when score >= threshold (0.5 unless stated).
  * Thresholds are chosen on validation data only, never on a test set.
  * ASSUMPTION: 8 damaged per 1 undamaged building at deployment (the published
    make-up of the imbalanced test set). Both mitigations rely on it.
  * 95% intervals: bootstrap that resamples buildings, not images, because two
    images of one building are not independent. They cover test-set sampling
    only, not the randomness of training.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from sklearn.neighbors import NearestNeighbors

import data
from audit_data import lonlat, to_metres

N_BOOT = 2000
DAMAGE_RATIO = 8.0  # assumed damage : no_damage ratio at deployment
TILE_M = 59.0       # width of a tile on the ground, measured in results/audit.json

MODELS = ["logreg", "svm", "rf", "cnn", "resnet18"]
NAMES = {"logreg": "Logistic regression", "svm": "SVM", "rf": "Random forest", "cnn": "CNN", "resnet18": "ResNet-18"}
# Okabe-Ito colours; markers repeat the identity for colour-blind or grey-scale readers.
COLORS = {"logreg": "#0072b2", "svm": "#e69f00", "rf": "#009e73", "cnn": "#cc79a7", "resnet18": "#d55e00"}
MARKERS = {"logreg": "o", "svm": "s", "rf": "^", "cnn": "D", "resnet18": "v"}
DASHES = {"logreg": "-", "svm": "--", "rf": "-.", "cnn": ":", "resnet18": (0, (5, 1, 1, 1, 1, 1))}


def set_style():
    plt.rcParams.update({"font.size": 8.5, "axes.titlesize": 9, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e6e6",
                         "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False,
                         "savefig.dpi": 200})


# ---------------------------------------------------------------- input / output
def parse_dirs(description):
    """Shared command line. Test predictions may never write into the project."""
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("--preds-dir", type=Path, default=data.PREDS_DIR)
    ap.add_argument("--out-dir", type=Path, default=data.ROOT, help="results/ and figures/ are created inside it")
    a = ap.parse_args()
    if a.preds_dir.resolve() != data.PREDS_DIR.resolve() and a.out_dir.resolve().is_relative_to(data.ROOT):
        ap.error("with a custom --preds-dir, --out-dir must be outside the project folder")
    for sub in ("results", "figures"):
        (a.out_dir / sub).mkdir(parents=True, exist_ok=True)
    return a.preds_dir, a.out_dir / "results", a.out_dir / "figures"


def load_preds(preds_dir):
    """Return {model: {split: scores}} after checking labels against the dataset."""
    preds = {}
    for f in sorted(Path(preds_dir).glob("*.npz")):
        z = np.load(f)
        preds[f.stem] = {}
        for s in ("val", "test_bal", "test_imb"):
            assert np.array_equal(z[f"{s}_y"], data.list_split(s)[1]), f"{f.name}: labels of {s} do not match"
            score = z[f"{s}_score"]
            assert np.all((score >= 0) & (score <= 1)), f"{f.name}: {s} scores are not probabilities"
            preds[f.stem][s] = score
    missing = [m for m in MODELS if m not in preds]
    if missing:
        print("WARNING: no predictions yet for", missing)
    return preds


# ----------------------------------------------------------------------- metrics
def rates_to_metrics(sens, spec, ratio):
    """All threshold metrics from per-class recall and the damage : no_damage ratio.

    sens = recall on damage, spec = recall on no_damage. Writing the confusion
    matrix as shares makes the class ratio an explicit input, so the same model
    can be scored at 50:50 (ratio 1) or 8:1 without touching its predictions.
    Works on numbers and on arrays (one entry per bootstrap sample).
    """
    tp, fn = sens * ratio, (1 - sens) * ratio
    tn, fp = spec, 1 - spec
    with np.errstate(divide="ignore", invalid="ignore"):
        f1_dam = np.nan_to_num(2 * tp / (2 * tp + fp + fn))
        f1_nod = np.nan_to_num(2 * tn / (2 * tn + fp + fn))
        prec_dam = np.nan_to_num(tp / (tp + fp))
        prec_nod = np.nan_to_num(tn / (tn + fn))
    return {"accuracy": (tp + tn) / (ratio + 1), "balanced_accuracy": (sens + spec) / 2,
            "macro_f1": (f1_dam + f1_nod) / 2,
            "precision_damage": prec_dam, "recall_damage": sens, "f1_damage": f1_dam,
            "precision_no_damage": prec_nod, "recall_no_damage": spec, "f1_no_damage": f1_nod}


class TestData:
    """Labels, the subsets we report on, and shared bootstrap weights.

    Images of both test sets are stacked into one array of 11,000. A bootstrap
    sample draws buildings from the pooled list, so a building (or identical
    image) that is in both test sets is always drawn in both. Differences
    between conditions and between models are therefore paired.
    """

    def __init__(self):
        y_bal, y_imb = data.list_split("test_bal")[1], data.list_split("test_imb")[1]
        n_bal, n_imb = len(y_bal), len(y_imb)
        self.y = np.concatenate([y_bal, y_imb])
        bal = np.arange(n_bal + n_imb) < n_bal
        imb = ~bal

        def in_bal(mask):
            return np.concatenate([mask, np.zeros(n_imb, bool)])

        def in_imb(mask):
            return np.concatenate([np.zeros(n_bal, bool), mask])

        unseen = data.unseen_image_mask("test_bal")
        reference = to_metres(np.vstack([lonlat("train"), lonlat("val")]))
        dist = NearestNeighbors(n_neighbors=1).fit(reference).kneighbors(to_metres(lonlat("test_imb")))[0][:, 0]
        self.masks = {
            "test_bal_published": bal,
            "test_bal_seen_images": in_bal(~unseen),
            "test_bal_unseen_images": in_bal(unseen),
            "test_imb_published": imb,
            "test_imb_unseen_buildings": in_imb(data.unseen_building_mask("test_imb")),
            "test_imb_no_tile_overlap": in_imb(dist > TILE_M * np.sqrt(2)),  # tiles cannot overlap beyond the diagonal
        }
        ids = np.concatenate([data.building_ids("test_bal"), data.building_ids("test_imb")])
        _, building = np.unique(ids, return_inverse=True)
        k = building.max() + 1
        rng = np.random.default_rng(data.SEED)
        draws = rng.multinomial(k, np.full(k, 1 / k), size=N_BOOT)
        self.weights = draws[:, building].astype(np.float32)  # [N_BOOT, 11000]

    def scores(self, pred):
        return np.concatenate([pred["test_bal"], pred["test_imb"]])

    def rates(self, correct, name):
        """(sens, spec, natural ratio) for a subset: point values and bootstrap arrays."""
        m = self.masks[name]
        dam, nod = m & (self.y == 1), m & (self.y == 0)
        point = correct[dam].mean(), correct[nod].mean(), dam.sum() / nod.sum()
        w, c = self.weights, correct.astype(np.float32)
        n_dam, n_nod = w[:, dam].sum(1), w[:, nod].sum(1)
        boot = (w[:, dam] @ c[dam]) / n_dam, (w[:, nod] @ c[nod]) / n_nod, n_dam / n_nod
        return point, boot


def ci(samples):
    lo, hi = np.percentile(samples, [2.5, 97.5])
    return float(lo), float(hi)


def evaluate_at(td, scores, threshold, name, ratio=None):
    """Metrics on one subset. ratio=None keeps the subset's own class ratio."""
    correct = (scores >= threshold) == (td.y == 1)
    (s, p, r), (bs, bp, br) = td.rates(correct, name)
    return rates_to_metrics(s, p, ratio or r), rates_to_metrics(bs, bp, ratio or br)


# ------------------------------------------------------------------------ tables
REPORTED = ["test_bal_published", "test_bal_unseen_images", "test_imb_published",
            "test_imb_unseen_buildings", "test_imb_no_tile_overlap"]


def metrics_table(td, preds):
    """results/metrics.csv: one row per model and subset at threshold 0.5."""
    rows = []
    for model, pred in preds.items():
        s = td.scores(pred)
        for name in REPORTED:
            m = td.masks[name]
            y, sm = td.y[m], s[m]
            yhat = sm >= 0.5
            point, boot = evaluate_at(td, s, 0.5, name)
            row = {"model": model, "subset": name, "n_damage": int((y == 1).sum()), "n_no_damage": int((y == 0).sum()),
                   "threshold": 0.5, **point,
                   "roc_auc": roc_auc_score(y, sm),
                   "pr_auc_no_damage": average_precision_score(y == 0, 1 - sm),
                   "tp": int((yhat & (y == 1)).sum()), "fn": int((~yhat & (y == 1)).sum()),
                   "fp": int((yhat & (y == 0)).sum()), "tn": int((~yhat & (y == 0)).sum())}
            for k in ("accuracy", "macro_f1"):
                row[f"{k}_lo"], row[f"{k}_hi"] = ci(boot[k])
            rows.append(row)
    return pd.DataFrame(rows)


# name -> (subset, damage : no_damage ratio it is reweighted to)
LEVELS = {
    "A_bal_published_50_50": ("test_bal_published", 1.0),
    "A_seen_bal_seen_images_50_50": ("test_bal_seen_images", 1.0),
    "B_bal_unseen_images_50_50": ("test_bal_unseen_images", 1.0),
    "C_imb_reweighted_50_50": ("test_imb_published", 1.0),
    "D_imb_published_8_1": ("test_imb_published", 8.0),
    "E_imb_unseen_buildings_8_1": ("test_imb_unseen_buildings", 8.0),
}
# A - D = (A - B) + (B - C) + (C - D), exactly. Positive = performance lost.
EFFECTS = {
    "total_drop_A_minus_D": ("A_bal_published_50_50", "D_imb_published_8_1"),
    "leakage_A_minus_B": ("A_bal_published_50_50", "B_bal_unseen_images_50_50"),
    "different_images_B_minus_C": ("B_bal_unseen_images_50_50", "C_imb_reweighted_50_50"),
    "class_ratio_C_minus_D": ("C_imb_reweighted_50_50", "D_imb_published_8_1"),
    "seen_minus_unseen_images": ("A_seen_bal_seen_images_50_50", "B_bal_unseen_images_50_50"),
    "shared_buildings_D_minus_E": ("D_imb_published_8_1", "E_imb_unseen_buildings_8_1"),
}


def decomposition_table(td, preds):
    """results/metrics_decomposition.csv: tidy levels and the steps between them."""
    rows = []
    for model, pred in preds.items():
        s = td.scores(pred)
        lev = {k: evaluate_at(td, s, 0.5, subset, ratio) for k, (subset, ratio) in LEVELS.items()}
        for metric in ("macro_f1", "accuracy", "f1_damage", "f1_no_damage", "precision_no_damage"):
            for k, (point, boot) in lev.items():
                rows.append((model, metric, "level", k, float(point[metric]), *ci(boot[metric])))
            for k, (a, b) in EFFECTS.items():
                rows.append((model, metric, "effect", k, float(lev[a][0][metric] - lev[b][0][metric]),
                             *ci(lev[a][1][metric] - lev[b][1][metric])))
    return pd.DataFrame(rows, columns=["model", "metric", "kind", "name", "value", "lo", "hi"])


def seeds_table(metrics):
    """Mean and sd over the CNN trained with different seeds (training randomness)."""
    d = metrics[metrics.model.str.match(r"cnn_seed\d+$")]
    if d.model.nunique() < 2:
        return None
    cols = ["accuracy", "balanced_accuracy", "macro_f1", "f1_damage", "f1_no_damage", "roc_auc", "pr_auc_no_damage"]
    out = d.groupby("subset", sort=False)[cols].agg(["mean", "std"])
    out.columns = [f"{a}_{b}" for a, b in out.columns]
    out.insert(0, "n_seeds", d.groupby("subset").size())
    return out.reset_index()


def tune_threshold(y, scores, ratio=DAMAGE_RATIO):
    """Validation threshold that maximises macro-F1 after reweighting to `ratio`.

    Candidates are midpoints between neighbouring distinct scores. If several
    tie, the one in the middle of the tied list is used.
    """
    u = np.unique(scores)
    cand = np.concatenate([(u[:-1] + u[1:]) / 2, [0.5]])
    cand.sort()
    dam, nod = np.sort(scores[y == 1]), np.sort(scores[y == 0])
    sens = 1 - np.searchsorted(dam, cand, side="left") / len(dam)
    spec = np.searchsorted(nod, cand, side="left") / len(nod)
    f1 = rates_to_metrics(sens, spec, ratio)["macro_f1"]
    best = np.flatnonzero(f1 >= f1.max() - 1e-12)
    i = best[len(best) // 2]
    return float(cand[i]), float(f1[i])


def prior_shift(scores, ratio=DAMAGE_RATIO):
    """Bayes correction of P(damage) from 50:50 training data to the new ratio."""
    return scores * ratio / (scores * ratio + (1 - scores))


def threshold_table(td, preds):
    """results/threshold.csv: mitigations compared with the same model at 0.5."""
    y_val = data.list_split("val")[1]
    rows = []
    for model in MODELS:
        if model not in preds:
            continue
        tuned, _ = tune_threshold(y_val, preds[model]["val"])
        plans = [("default_0.5", model, 0.5), ("tuned_on_val_8to1", model, tuned),
                 # corrected score >= 0.5 is the same rule as raw score >= 1 / (1 + 8)
                 ("prior_shift_8to1", model, 1 / (1 + DAMAGE_RATIO))]
        w = f"{model}_weighted"
        if w in preds:
            plans += [("class_weighted_0.5", w, 0.5),
                      ("class_weighted_tuned_on_val_8to1", w, tune_threshold(y_val, preds[w]["val"])[0])]
        for subset in ("test_imb_published", "test_imb_unseen_buildings"):
            base = evaluate_at(td, td.scores(preds[model]), 0.5, subset)
            for strategy, source, t in plans:
                s_val = preds[source]["val"]
                val = rates_to_metrics((s_val[y_val == 1] >= t).mean(), (s_val[y_val == 0] < t).mean(), DAMAGE_RATIO)
                point, boot = evaluate_at(td, td.scores(preds[source]), t, subset)
                row = {"model": model, "strategy": strategy, "predictions_from": source, "subset": subset,
                       "assumed_damage_ratio": np.nan if strategy.endswith("0.5") else DAMAGE_RATIO,
                       "threshold": t, "val_macro_f1_at_8to1": float(val["macro_f1"]), **point}
                for k in ("macro_f1", "accuracy"):
                    row[f"{k}_lo"], row[f"{k}_hi"] = ci(boot[k])
                    row[f"{k}_gain"] = point[k] - base[0][k]
                    row[f"{k}_gain_lo"], row[f"{k}_gain_hi"] = ci(boot[k] - base[1][k])
                rows.append(row)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------- figures
def fig_confusion(metrics, out):
    models = [m for m in MODELS if m in set(metrics.model)]
    subsets = [("test_bal_published", "Balanced test\n(as published)"),
               ("test_imb_published", "Imbalanced test\n(as published)")]
    fig, axes = plt.subplots(2, len(models), figsize=(6.5, 3.2), squeeze=False)
    for r, (subset, label) in enumerate(subsets):
        for c, m in enumerate(models):
            row = metrics[(metrics.model == m) & (metrics.subset == subset)].iloc[0]
            cm = np.array([[row.tn, row.fp], [row.fn, row.tp]], float)
            share = cm / cm.sum(1, keepdims=True)
            ax = axes[r, c]
            ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
            ax.grid(False)
            for i in range(2):
                for j in range(2):
                    ax.text(j, i, f"{share[i, j]:.1%}\n{cm[i, j]:,.0f}", ha="center", va="center", fontsize=7,
                            color="white" if share[i, j] > 0.55 else "black")
            ax.set_xticks([0, 1], ["no dam.", "damage"] if r else [])
            ax.set_yticks([0, 1], ["no dam.", "damage"] if c == 0 else [], rotation=90, va="center")
            ax.tick_params(length=0, labelsize=7.5)
            if r == 0:
                ax.set_title(NAMES[m].replace("Logistic regression", "Logistic regr."), fontsize=8.5)
        axes[r, 0].set_ylabel(f"{label}\n\nTrue class", fontsize=8)
    fig.supxlabel("Predicted class (cells: share of the true class, image count)", fontsize=8)
    fig.tight_layout(pad=0.4)
    fig.savefig(out / "confusion.png")
    plt.close(fig)


def fig_roc(td, preds, metrics, out):
    models = [m for m in MODELS if m in preds]
    panels = [("test_bal_published", "Balanced test, as published"),
              ("test_imb_unseen_buildings", "Imbalanced test, unseen buildings")]
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 3.2), sharey=True)
    for ax, (subset, title) in zip(axes, panels):
        mask = td.masks[subset]
        for m in models:
            s = td.scores(preds[m])
            fpr, tpr, _ = roc_curve(td.y[mask], s[mask])
            auc = metrics[(metrics.model == m) & (metrics.subset == subset)].roc_auc.iloc[0]
            ax.plot(fpr, tpr, color=COLORS[m], ls=DASHES[m], lw=1.6, label=f"{NAMES[m]} ({auc:.3f})")
        ax.plot([0, 1], [0, 1], color="#999999", lw=0.8)
        ax.set(xlim=(-0.01, 1), ylim=(0, 1.01), xlabel="False positive rate")
        ax.set_title(title, loc="left")
        ax.legend(loc="lower right", fontsize=7.5, title="Model (AUC)", title_fontsize=7.5, handlelength=2.6)
    axes[0].set_ylabel("True positive rate (damage recall)")
    fig.tight_layout(pad=0.5)
    fig.savefig(out / "roc.png")
    plt.close(fig)


def fig_shift(decomp, out):
    """Main figure: macro-F1 as leakage, then the class ratio, change."""
    d = decomp[(decomp.metric == "macro_f1") & (decomp.kind == "level")]
    models = [m for m in MODELS if m in set(d.model)]
    steps = [("A_bal_published_50_50", "Balanced test\nas published\n50:50"),
             ("B_bal_unseen_images_50_50", "Balanced test\nunseen images\n50:50*"),
             ("C_imb_reweighted_50_50", "Imbalanced test\nreweighted\n50:50*"),
             ("D_imb_published_8_1", "Imbalanced test\nas published\n8:1"),
             ("E_imb_unseen_buildings_8_1", "Imbalanced test\nunseen buildings\n8:1*")]
    fig, ax = plt.subplots(figsize=(6.5, 3.7))
    for i, m in enumerate(models):
        v = d[d.model == m].set_index("name").loc[[s for s, _ in steps]]
        x = np.arange(len(steps)) + (i - (len(models) - 1) / 2) * 0.1
        ax.plot(x, v.value, color=COLORS[m], lw=1, alpha=0.45)
        ax.errorbar(x, v.value, yerr=[v.value - v.lo, v.hi - v.value], fmt=MARKERS[m], ms=5.5, lw=1.4,
                    color=COLORS[m], markeredgecolor="white", markeredgewidth=0.6, label=NAMES[m])
    for x, text in ((0.5, "leakage\nremoved"), (1.5, "different\nimages"), (2.5, "class ratio\nchanged"), (3.5, "shared buildings\nremoved")):
        ax.text(x, 1.01, text, transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=7.5, color="#555555")
    ax.set_xticks(range(len(steps)), [t for _, t in steps])
    ax.tick_params(axis="x", length=0, labelsize=7.8)
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("Macro-F1 (95% CI)")
    fig.legend(*ax.get_legend_handles_labels(), loc="upper center", ncol=5, fontsize=7.8, columnspacing=1.2, handletextpad=0.3)
    fig.tight_layout(pad=0.5, rect=(0, 0, 1, 0.94))
    fig.savefig(out / "shift.png")
    plt.close(fig)


def fig_threshold(td, preds, table, out):
    """Left: macro-F1 at each threshold. Right: macro-F1 per mitigation."""
    d = table[table.subset == "test_imb_published"]
    models = [m for m in MODELS if m in preds]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(6.5, 3.5), width_ratios=[1, 1.05])
    mask = td.masks["test_imb_published"]
    y = td.y[mask]
    grid = 1 / (1 + np.exp(-np.linspace(np.log(1e-4), -np.log(1e-2), 300)))  # evenly spaced on the logit axis
    for m in models:
        s = td.scores(preds[m])[mask]
        sens = np.array([(s[y == 1] >= t).mean() for t in grid])
        spec = np.array([(s[y == 0] < t).mean() for t in grid])
        ax.plot(grid, rates_to_metrics(sens, spec, (y == 1).sum() / (y == 0).sum())["macro_f1"],
                color=COLORS[m], ls=DASHES[m], lw=1.5, label=NAMES[m])
        r = d[(d.model == m) & (d.strategy == "tuned_on_val_8to1")].iloc[0]
        ax.plot(np.clip(r.threshold, grid[0], grid[-1]), r.macro_f1, MARKERS[m], ms=6.5, color=COLORS[m],
                markeredgecolor="black", markeredgewidth=0.7)
    ax.axvline(0.5, color="#777777", lw=0.9)
    ax.text(0.53, 0.02, "0.5", transform=ax.get_xaxis_transform(), color="#555555", fontsize=7.5)
    ax.set_xscale("logit")
    ax.set_xticks([1e-4, 1e-3, 1e-2, 0.1, 0.5, 0.9, 0.99], ["1e-4", ".001", ".01", ".1", "", ".9", ".99"])
    ax.minorticks_off()
    ax.set(xlabel="Threshold on P(damage), logit scale", ylabel="Macro-F1, imbalanced test")
    ax.set_title("Outlined marker: threshold\nchosen on validation", loc="left")
    ax.legend(fontsize=7, loc="lower left", handlelength=2.4)

    # Strategy is shown by marker shape and grey level, so it cannot be confused with model colour.
    strategies = [("default_0.5", "Threshold 0.5", "o", "white"), ("tuned_on_val_8to1", "Tuned on validation", "D", "black"),
                  ("prior_shift_8to1", "Prior-shift formula", "^", "#888888"), ("class_weighted_0.5", "Class weights", "s", "#cccccc")]
    for k, m in enumerate(models):
        for j, (name, label, marker, face) in enumerate(strategies):
            r = d[(d.model == m) & (d.strategy == name)]
            if r.empty:
                continue
            r, yy = r.iloc[0], k + (j - 1.5) * 0.19
            bx.plot([r.macro_f1_lo, r.macro_f1_hi], [yy, yy], color="#666666", lw=1.1, zorder=2)
            bx.plot(r.macro_f1, yy, marker, ms=5.5, color=face, markeredgecolor="black", markeredgewidth=0.8, zorder=3)
    bx.set_yticks(range(len(models)), [NAMES[m].replace(" ", "\n").replace("-18", "-18") for m in models])
    bx.invert_yaxis()
    bx.grid(axis="y", visible=False)
    bx.tick_params(axis="y", length=0)
    bx.set_xlabel("Macro-F1, imbalanced test (95% CI)")
    handles = [plt.Line2D([], [], marker=mk, color=f, markeredgecolor="black", markeredgewidth=0.8, ls="", ms=5.5, label=l)
               for _, l, mk, f in strategies]
    bx.legend(handles=handles, fontsize=7, ncol=2, loc="lower center", bbox_to_anchor=(0.4, 1.0), handletextpad=0.2, columnspacing=0.8)
    fig.tight_layout(pad=0.5)
    fig.savefig(out / "threshold.png")
    plt.close(fig)


def main():
    preds_dir, results, figures = parse_dirs(__doc__.splitlines()[0])
    preds = load_preds(preds_dir)
    if not preds:
        raise SystemExit(f"No prediction files in {preds_dir}")
    set_style()
    td = TestData()
    metrics = metrics_table(td, preds)
    decomp = decomposition_table(td, preds)
    metrics.to_csv(results / "metrics.csv", index=False, float_format="%.5f")
    decomp.to_csv(results / "metrics_decomposition.csv", index=False, float_format="%.5f")
    seeds = seeds_table(metrics)
    if seeds is not None:
        seeds.to_csv(results / "metrics_seeds.csv", index=False, float_format="%.5f")
    if any(m in preds for m in MODELS):
        table = threshold_table(td, preds)
        table.to_csv(results / "threshold.csv", index=False, float_format="%.6g")
        fig_confusion(metrics, figures)
        fig_roc(td, preds, metrics, figures)
        fig_shift(decomp, figures)
        fig_threshold(td, preds, table, figures)
    print(metrics.pivot(index="model", columns="subset", values="macro_f1")[REPORTED].round(3).to_string())
    print(decomp[(decomp.metric == "macro_f1") & (decomp.kind == "effect")]
          .pivot(index="model", columns="name", values="value").round(3).to_string())


if __name__ == "__main__":
    main()
