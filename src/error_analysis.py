"""look at what the models get wrong on the imbalanced test set (threshold 0.5)

run ->  .venv/bin/python src/error_analysis.py
compares the best classical model (highest val macro f1) w/ the cnn and
resnet-18, writes
  results/error_summary.csv     errors by type and how many are confident
  results/error_overlap.csv     how much pairs of models fail on the same images
  results/error_samples.csv     files shown in the two contact sheets
  results/error_correlates.csv  error rate per quartile of some simple image measures
  figures/errors_fp.png, errors_fn.png, errors_correlates.png
"""
from itertools import combinations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.ndimage import sobel
from scipy.stats import binomtest
from sklearn.metrics import f1_score

import data
from evaluate import COLORS, DASHES, MARKERS, NAMES, load_preds, parse_dirs, set_style

# an error counts as confident if the wrong class got at least this probability
CONFIDENT = 0.9
# images per model in each contact sheet
N_SHOW = 6
FEATURES = {"green_fraction": "Green fraction", "brown_fraction": "Brown fraction",
            "brightness": "Brightness", "edge_density": "Edge density"}


def choose_models(preds):
    """best classical model by val macro f1 (never test), then the deep models"""
    y = data.list_split("val")[1]
    classical = [m for m in ("logreg", "svm", "rf") if m in preds]
    val = {m: f1_score(y, preds[m]["val"] >= 0.5, average="macro") for m in classical}
    print("validation macro-F1:", {m: round(v, 4) for m, v in val.items()})
    best = [max(val, key=val.get)] if val else []
    return best + [m for m in ("cnn", "resnet18") if m in preds]


def image_measures(X):
    """4 simple measures per image / the rules are hand set proxies, not actual land cover labels

    green_fraction -> pixels where green is the strongest channel by 5% or more (trees, grass)
    brown_fraction -> pixels w/ red >= green > blue by 8% or more (soil, muddy water, some roofs)
    brightness     -> mean gray level, 0-1
    edge_density   -> pixels where the sobel gradient of the gray image is over 0.25 (texture, clutter)
    """
    out = {k: np.zeros(len(X)) for k in FEATURES}
    for i, img in enumerate(X):
        rgb = img.astype(np.float32) / 255
        r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
        grey = rgb.mean(axis=2)
        out["green_fraction"][i] = (g > 1.05 * np.maximum(r, b)).mean()
        out["brown_fraction"][i] = ((r >= g) & (g > 1.08 * b)).mean()
        out["brightness"][i] = grey.mean()
        out["edge_density"][i] = (np.hypot(sobel(grey, 0), sobel(grey, 1)) > 0.25).mean()
    return pd.DataFrame(out)


def summary_table(y, scores):
    rows = []
    for m, s in scores.items():
        for kind, c in (("false_positive", 0), ("false_negative", 1)):
            # probability given to the wrong class
            wrong_class_prob = s if c == 0 else 1 - s
            err = (y == c) & ((s >= 0.5) == (c == 0))
            conf = err & (wrong_class_prob >= CONFIDENT)
            rows.append({"model": m, "error_type": kind, "class_size": int((y == c).sum()), "errors": int(err.sum()),
                         "error_rate": err.sum() / (y == c).sum(), "confident_errors": int(conf.sum()),
                         "confident_share_of_errors": conf.sum() / max(err.sum(), 1)})
    return pd.DataFrame(rows)


def overlap_table(y, errors):
    """shared errors per pair (and all models together), next to the count we'd
    expect if the models failed independantly of each other within the class"""
    rows = []
    groups = list(combinations(errors, 2)) + ([tuple(errors)] if len(errors) > 2 else [])
    for group in groups:
        for kind, c in (("false_positive", 0), ("false_negative", 1)):
            e = np.array([errors[m][y == c] for m in group])
            both, any_ = int(e.all(0).sum()), int(e.any(0).sum())
            rows.append({"models": "+".join(group), "error_type": kind,
                         "errors_each": "/".join(str(v) for v in e.sum(1)), "shared_errors": both,
                         "errors_by_any": any_, "jaccard": both / any_ if any_ else np.nan,
                         "expected_shared_if_independent": float(e.mean(1).prod() * e.shape[1])})
    return pd.DataFrame(rows)


def contact_sheet(X, y, scores, kind, paths, out):
    """each row -> the mistakes one model was most sure about / returns the files shown"""
    c = 0 if kind == "fp" else 1
    rows = []
    fig, axes = plt.subplots(len(scores), N_SHOW, figsize=(6.5, 1.28 * len(scores) + 0.05), squeeze=False)
    for r, (m, s) in enumerate(scores.items()):
        err = np.flatnonzero((y == c) & ((s >= 0.5) == (c == 0)))
        order = err[np.argsort(-s[err] if c == 0 else s[err], kind="stable")][:N_SHOW]
        for k, ax in enumerate(axes[r]):
            ax.set(xticks=[], yticks=[])
            ax.grid(False)
            # less errors than panels
            if k >= len(order):
                ax.axis("off")
                continue
            i = order[k]
            ax.imshow(X[i])
            ax.set_title(f"P(damage) {s[i]:.3f}", fontsize=7, pad=2)
            rows.append({"figure": f"errors_{kind}.png", "model": m, "row": r + 1, "column": k + 1,
                         "file": str(paths[i].relative_to(data.ROOT)), "true_class": data.CLASSES[c],
                         "p_damage": s[i],
                         **{f"p_damage_{o}": scores[o][i] for o in scores}})
        axes[r, 0].axis("on")
        axes[r, 0].set_ylabel(NAMES[m].replace("Logistic regression", "Logistic regr."), fontsize=8)
    fig.tight_layout(pad=0.3)
    fig.savefig(out / f"errors_{kind}.png")
    plt.close(fig)
    return rows


def correlates_table(y, errors, measures):
    """error rate per quartile / quartiles are cut inside each class so every
    bin holds a quarter of that class, cut points are in the table"""
    rows = []
    for c in (1, 0):
        for f in FEATURES:
            v = measures[f].to_numpy()[y == c]
            edges = np.quantile(v, [0, 0.25, 0.5, 0.75, 1])
            # 0..3
            q = np.searchsorted(edges[1:4], v, side="left")
            for m, e in errors.items():
                for k in range(4):
                    ek = e[y == c][q == k]
                    if len(ek) == 0:
                        continue
                    lo, hi = binomtest(int(ek.sum()), len(ek)).proportion_ci(method="wilson")
                    rows.append({"model": m, "true_class": data.CLASSES[c], "measure": f, "quartile": k + 1,
                                 "measure_min": edges[k], "measure_max": edges[k + 1], "n": len(ek),
                                 "errors": int(ek.sum()), "error_rate": ek.mean(), "lo": lo, "hi": hi})
    return pd.DataFrame(rows)


def fig_correlates(t, out):
    fig, axes = plt.subplots(2, 4, figsize=(6.5, 3.5), sharex=True, sharey="row")
    models = list(t.model.unique())
    for r, (cls, label) in enumerate((("damage", "Damage missed (%)"), ("no_damage", "False alarms (%)"))):
        for ax, (f, title) in zip(axes[r], FEATURES.items()):
            for i, m in enumerate(models):
                d = t[(t.model == m) & (t.true_class == cls) & (t.measure == f)]
                x = d.quartile + (i - (len(models) - 1) / 2) * 0.12
                ax.errorbar(x, 100 * d.error_rate, yerr=[100 * (d.error_rate - d.lo), 100 * (d.hi - d.error_rate)],
                            color=COLORS[m], marker=MARKERS[m], ls=DASHES[m], ms=4, lw=1.2, label=NAMES[m])
            if r == 0:
                ax.set_title(title)
            ax.set_xticks([1, 2, 3, 4], ["Q1", "Q2", "Q3", "Q4"])
            ax.grid(axis="x", visible=False)
            ax.set_ylim(bottom=0)
        axes[r, 0].set_ylabel(label)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=3, fontsize=8)
    fig.supxlabel("Quartile of the measure within the true class (Q1 = lowest)", fontsize=8.5)
    fig.tight_layout(pad=0.4, rect=(0, 0, 1, 0.93))
    fig.savefig(out / "errors_correlates.png")
    plt.close(fig)


def main():
    preds_dir, results, figures = parse_dirs(__doc__.splitlines()[0])
    preds = load_preds(preds_dir)
    models = choose_models(preds)
    if not models:
        raise SystemExit(f"No usable prediction files in {preds_dir}")
    set_style()
    X, y = data.load_images("test_imb")
    paths, _ = data.list_split("test_imb")
    scores = {m: preds[m]["test_imb"] for m in models}
    errors = {m: (s >= 0.5) != (y == 1) for m, s in scores.items()}

    summary, overlap = summary_table(y, scores), overlap_table(y, errors)
    summary.to_csv(results / "error_summary.csv", index=False, float_format="%.5f")
    if len(models) > 1:
        overlap.to_csv(results / "error_overlap.csv", index=False, float_format="%.5f")
    samples = contact_sheet(X, y, scores, "fp", paths, figures) + contact_sheet(X, y, scores, "fn", paths, figures)
    pd.DataFrame(samples).to_csv(results / "error_samples.csv", index=False, float_format="%.6f")
    corr = correlates_table(y, errors, image_measures(X))
    corr.to_csv(results / "error_correlates.csv", index=False, float_format="%.5f")
    fig_correlates(corr, figures)
    print(summary.round(3).to_string(index=False))
    print(overlap.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
