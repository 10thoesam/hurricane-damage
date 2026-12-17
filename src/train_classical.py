"""Logistic regression, RBF SVM and random forest on HOG + colour histograms.

Run:  python src/train_classical.py

Steps
 1. Grid search with 5-fold CV on the training set, grouped by building
    -> results/classical_cv.csv, figures/cv_classical.png
 2. Feature ablation (HOG / colour / both) at the best settings, CV only
    -> results/classical_ablation.csv
 3. Refit the best settings on the whole training set and save P(damage)
    for val, test_bal, test_imb -> results/preds/{logreg,svm,rf}.npz
 4. Same again with class weights for a deployment prior of 8:1 damage to
    no-damage -> results/preds/{logreg,svm,rf}_weighted.npz
    Summary of 1, 3 and 4 -> results/classical_best.json

Model selection uses training folds only. Val and test images are only scored.
"""
import json
import time
from itertools import product

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from matplotlib.colors import LinearSegmentedColormap
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

import data
from features import FEATURE_SETS, load_features

N_JOBS = 9
CHECKPOINT_DIR = data.ROOT / "checkpoints"
EVAL_SPLITS = ("val", "test_bal", "test_imb")

# "pca" is the number of principal components kept (None = no PCA).
GRIDS = {
    "logreg": {"pca": [None, 400],
               "C": [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 1.0]},
    "svm": {"pca": [200, 400, 800, None],
            "C": [0.1, 1.0, 10.0, 100.0, 1000.0],
            "gamma": [1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3]},
    "rf": {"max_depth": [5, 10, 15, 20, 30, None],
           "n_estimators": [100, 300, 600, 1000, 1500]},
}

# Deployment prior damage:no_damage = 8:1. The training set is 1:1, so the
# weight of a class is (deployment share) / (training share): 16/9 and 2/9.
# The average weight is 1, so C keeps the meaning it had during tuning.
DEPLOY_WEIGHT = {0: 2 / 9, 1: 16 / 9}


# ---------------------------------------------------------------- models

def make_preprocessor(pca):
    """Standardise, then optionally PCA. Always fitted on training folds only."""
    steps = [("scale", StandardScaler())]
    if pca is not None:
        steps.append(("pca", PCA(n_components=pca, random_state=data.SEED)))
    return Pipeline(steps)


def make_classifier(model, params, class_weight=None, n_jobs=1):
    if model == "logreg":
        # scikit-learn 1.10 renamed the penalty: alpha = 1/C is the same model.
        return LogisticRegression(alpha=1 / params["C"], max_iter=5000, class_weight=class_weight)
    if model == "svm":
        return SVC(C=params["C"], gamma=params["gamma"], class_weight=class_weight, cache_size=500)
    return RandomForestClassifier(n_estimators=params["n_estimators"], max_depth=params["max_depth"],
                                  class_weight=class_weight, random_state=data.SEED, n_jobs=n_jobs)


def make_pipeline(model, params, class_weight=None, n_jobs=1):
    """Preprocessing + classifier. Trees do not need scaling or PCA, so RF has neither."""
    classifier = make_classifier(model, params, class_weight, n_jobs)
    if model == "rf":
        return classifier
    return Pipeline([("prep", make_preprocessor(params["pca"])), ("clf", classifier)])


# ---------------------------------------------------------------- grid search

def score(y_true, y_pred):
    return f1_score(y_true, y_pred, average="macro"), accuracy_score(y_true, y_pred)


def fit_and_score(model, params, A, y_a, B, y_b):
    """One grid point on one fold. Returns a list with one result row."""
    start = time.time()
    clf = make_classifier(model, params).fit(A, y_a)
    seconds = time.time() - start
    return [(params, *score(y_b, clf.predict(B)), seconds)]


def fit_and_score_forest(depth, sizes, A, y_a, B, y_b):
    """One depth on one fold, for all forest sizes.

    warm_start adds trees to the existing forest, so the 300-tree forest is the
    100-tree forest plus 200 more. Same result as separate fits, less work.
    """
    forest = RandomForestClassifier(max_depth=depth, warm_start=True, random_state=data.SEED, n_jobs=1)
    rows, seconds = [], 0.0
    for n in sorted(sizes):
        start = time.time()
        forest.set_params(n_estimators=n).fit(A, y_a)
        seconds += time.time() - start
        rows.append(({"max_depth": depth, "n_estimators": n}, *score(y_b, forest.predict(B)), seconds))
    return rows


def grid_search(model, X, y, folds):
    """Cross-validate the whole grid. Returns one row per configuration.

    For LR and SVM the scaler and PCA are fitted once per training fold and
    shared by all (C, gamma) values: same result as refitting them each time.
    fit_seconds is the mean classifier fit time per fold, on one core.
    """
    grid, results = GRIDS[model], []
    for train, valid in folds:
        y_a, y_b = y[train], y[valid]
        if model == "rf":
            results += Parallel(n_jobs=N_JOBS)(
                delayed(fit_and_score_forest)(d, grid["n_estimators"], X[train], y_a, X[valid], y_b)
                for d in grid["max_depth"])
            continue
        names = [k for k in grid if k != "pca"]
        for pca in grid["pca"]:
            prep = make_preprocessor(pca).fit(X[train])
            A, B = prep.transform(X[train]), prep.transform(X[valid])
            configs = [{"pca": pca, **dict(zip(names, v))} for v in product(*(grid[k] for k in names))]
            results += Parallel(n_jobs=N_JOBS)(
                delayed(fit_and_score)(model, p, A, y_a, B, y_b) for p in configs)

    rows = pd.DataFrame([(json.dumps(p), *rest) for group in results for p, *rest in group],
                        columns=["params", "f1", "acc", "seconds"])
    assert (rows.groupby("params").size() == len(folds)).all()
    table = rows.groupby("params", sort=False).agg(
        mean_f1=("f1", "mean"), std_f1=("f1", "std"), mean_acc=("acc", "mean"),
        std_acc=("acc", "std"), fit_seconds=("seconds", "mean")).reset_index()
    table.insert(0, "model", model)
    return table


def best_params(table, model):
    """Highest mean macro-F1; on a tie the first (smaller) setting in the grid."""
    rows = table[table["model"] == model]
    row = rows.loc[rows["mean_f1"].idxmax()]
    return json.loads(row["params"]), row


def edges_hit(model, params):
    """Hyperparameters whose best value is the smallest or largest one tried.

    None (no depth limit / no PCA) is the natural end of its range, not an edge.
    """
    return [k for k, v in params.items()
            if v is not None and (v == GRIDS[model][k][0] or v == GRIDS[model][k][-1])]


# ---------------------------------------------------------------- ablation

def ablate_fold(model, params, X, y, train, valid):
    pipe = make_pipeline(model, params).fit(X[train], y[train])
    return score(y[valid], pipe.predict(X[valid]))


def ablation(X, y, folds, best):
    """CV scores of the best settings with HOG only, colour only, and both."""
    n_all = X.shape[1]
    jobs = []
    for model, params in best.items():
        for name, columns in FEATURE_SETS.items():
            X_set = X[:, columns]
            p = dict(params)
            if p.get("pca") is not None and p["pca"] >= X_set.shape[1]:
                p["pca"] = None  # fewer features than components: PCA is pointless
            variants = [(p, "")]
            if model == "svm" and name != "both":
                # Squared distances grow with the number of features, so the same gamma
                # means a wider kernel on fewer features. Also try gamma rescaled for that.
                variants = [(p, "same gamma"),
                            ({**p, "gamma": p["gamma"] * n_all / X_set.shape[1]}, "gamma rescaled by dimension")]
            jobs += [(model, name, X_set, q, note) for q, note in variants]
    scores = Parallel(n_jobs=N_JOBS)(
        delayed(ablate_fold)(m, p, X_set, y, tr, va) for m, _, X_set, p, _ in jobs for tr, va in folds)
    rows = []
    for i, (model, name, X_set, p, note) in enumerate(jobs):
        f1, acc = np.array(scores[i * len(folds):(i + 1) * len(folds)]).T
        rows.append(dict(model=model, features=name, n_features=X_set.shape[1], params=json.dumps(p), note=note,
                         mean_f1=f1.mean(), std_f1=f1.std(ddof=1), mean_acc=acc.mean(), std_acc=acc.std(ddof=1)))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- final models

def svm_decision_fold(params, class_weight, X, y, train, valid):
    return make_pipeline("svm", params, class_weight).fit(X[train], y[train]).decision_function(X[valid])


def svm_sigmoid_slope(params, class_weight, X, y, folds):
    """Slope a of P(damage) = 1 / (1 + exp(-a * f)), where f is the SVM decision value.

    f comes from the same building-grouped folds (each image scored by an SVM
    that never saw its building), so no val or test data is used.

    Ordinary Platt scaling also fits an intercept. On the balanced training
    folds that would move the 0.5 point and cancel the class weights of the
    weighted SVM. Here the intercept is fixed at 0, so P >= 0.5 exactly when
    f >= 0: thresholding at 0.5 always gives the SVM's own decision.
    """
    values = Parallel(n_jobs=N_JOBS)(
        delayed(svm_decision_fold)(params, class_weight, X, y, tr, va) for tr, va in folds)
    f = np.empty(len(y))
    for (_, valid), v in zip(folds, values):
        f[valid] = v
    # Nearly unregularised logistic regression on the single feature f.
    sigmoid = LogisticRegression(alpha=1e-6, fit_intercept=False, class_weight=class_weight)
    return float(sigmoid.fit(f.reshape(-1, 1), y).coef_[0, 0])


def refit_and_save(name, model, params, class_weight, X, y, folds, evaluation):
    """Train on the full training set, save P(damage) for each evaluation split."""
    start = time.time()
    pipe = make_pipeline(model, params, class_weight, n_jobs=N_JOBS).fit(X, y)
    info = {"train_seconds": round(time.time() - start, 2)}
    if model == "svm":
        start = time.time()
        slope = svm_sigmoid_slope(params, class_weight, X, y, folds)
        info.update(sigmoid_slope=slope, sigmoid_intercept=0.0,
                    calibration_seconds=round(time.time() - start, 2),
                    n_support_vectors=int(pipe["clf"].n_support_.sum()))
    scores = {}
    for split, X_eval in evaluation.items():
        if model == "svm":
            scores[split] = 1 / (1 + np.exp(-slope * pipe.decision_function(X_eval)))
        else:
            scores[split] = pipe.predict_proba(X_eval)[:, 1]
        # Saved scores cut at 0.5 must reproduce the model's own predictions
        # (exact 0.5 ties, possible for a forest, are the only exception).
        differs = (scores[split] >= 0.5) != pipe.predict(X_eval)
        assert not np.any(differs & (scores[split] != 0.5)), (name, split)
    data.save_predictions(name, scores)
    joblib.dump({"pipeline": pipe, "info": info}, CHECKPOINT_DIR / f"classical_{name}.joblib", compress=3)
    return info


# ---------------------------------------------------------------- figure

def plot_cv(table, best):
    """Three panels: LR vs C, SVM over C x gamma, RF vs depth."""
    ink, muted, grid_gray = "#191919", "#666666", "#e4e4e4"
    plt.rcParams.update({"font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5, "xtick.labelsize": 7,
                         "ytick.labelsize": 7, "legend.fontsize": 6.5, "axes.edgecolor": muted,
                         "axes.linewidth": 0.6, "text.color": ink, "axes.labelcolor": ink,
                         "xtick.color": muted, "ytick.color": muted})
    table = table.join(pd.DataFrame([json.loads(p) for p in table["params"]], index=table.index).astype(object))
    fig, (ax_lr, ax_svm, ax_rf) = plt.subplots(1, 3, figsize=(6.5, 2.7), layout="constrained",
                                               width_ratios=[1, 1.25, 1])

    # Logistic regression: mean +/- 1 standard deviation over folds.
    lr = table[table["model"] == "logreg"]
    for pca, color, marker in ((None, "#257de0", "o"), (400, "#f47230", "s")):
        rows = lr[lr["pca"].isna()] if pca is None else lr[lr["pca"] == pca]
        ax_lr.errorbar(rows["C"].astype(float), rows["mean_f1"], yerr=rows["std_f1"], color=color, marker=marker,
                       ms=3.5, lw=1.3, elinewidth=0.7, capsize=1.5,
                       label="no PCA" if pca is None else f"PCA, {pca} comp.")
    ax_lr.set(xscale="log", xlabel="C", ylabel="CV macro-F1", title="Logistic regression")
    ax_lr.legend(frameon=False, loc="lower right")

    # SVM: heatmap at the best PCA setting.
    svm, pca = table[table["model"] == "svm"], best["svm"]["pca"]
    svm = svm[svm["pca"].isna()] if pca is None else svm[svm["pca"] == pca]
    Cs, gammas = GRIDS["svm"]["C"], GRIDS["svm"]["gamma"]
    Z = np.array([[svm[(svm["C"] == c) & (svm["gamma"] == g)]["mean_f1"].item() for g in gammas] for c in Cs])
    blues = LinearSegmentedColormap.from_list("blues", ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
    # Colours start at 0.85 (lower cells share the lightest one); otherwise the few
    # very poor settings would make all the good ones look the same.
    low = max(Z.min(), 0.85)
    ax_svm.pcolormesh(Z, cmap=blues, vmin=low, vmax=Z.max(), edgecolors="white", linewidth=1)
    middle = (low + Z.max()) / 2
    for i, j in np.ndindex(Z.shape):
        is_best = Cs[i] == best["svm"]["C"] and gammas[j] == best["svm"]["gamma"]
        ax_svm.text(j + 0.5, i + 0.5, f"{Z[i, j]:.3f}"[1:], ha="center", va="center", fontsize=6.5,
                    color="white" if Z[i, j] > middle else ink, weight="bold" if is_best else "normal")
        if is_best:
            ax_svm.add_patch(plt.Rectangle((j, i), 1, 1, fill=False, ec=ink, lw=1.3, zorder=3))
    ax_svm.set_xticks(np.arange(len(gammas)) + 0.5, [f"{g:.0e}".replace("e-0", "e-") for g in gammas])
    ax_svm.set_yticks(np.arange(len(Cs)) + 0.5, [f"{c:g}" for c in Cs])
    ax_svm.tick_params(length=0)
    ax_svm.set(xlabel="gamma", ylabel="C", title="RBF SVM, " + ("no PCA" if pca is None else f"PCA to {pca}"))

    # Random forest: one line per forest size (darker = more trees).
    rf, depths = table[table["model"] == "rf"], GRIDS["rf"]["max_depth"]
    shades = ["#84b9f3", "#519ced", "#257de0", "#1757ac", "#0e3d7e"]
    for n, color, marker in zip(GRIDS["rf"]["n_estimators"], shades, "osD^v"):
        rows = rf[rf["n_estimators"] == n]
        means = [(rows[rows["max_depth"].isna()] if d is None else rows[rows["max_depth"] == d])["mean_f1"].item()
                 for d in depths]
        ax_rf.plot(range(len(depths)), means, color=color, marker=marker, ms=3, lw=1.2, label=str(n))
    ax_rf.set_xticks(range(len(depths)), ["none" if d is None else str(d) for d in depths])
    ax_rf.set(xlabel="max depth (none = unlimited)", ylabel="CV macro-F1", title="Random forest")
    ax_rf.legend(frameon=False, title="trees", title_fontsize=6.5, loc="lower right", labelspacing=0.25)

    for ax in (ax_lr, ax_rf):
        ax.grid(axis="y", color=grid_gray, lw=0.5)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    ax_svm.spines[:].set_visible(False)
    fig.savefig(data.FIGURES_DIR / "cv_classical.png", dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------- main

def main():
    start = time.time()

    def log(message):
        print(f"[{time.time() - start:6.0f}s] {message}", flush=True)

    CHECKPOINT_DIR.mkdir(exist_ok=True)
    X, y = load_features("train")
    folds = data.cv_splits()
    log(f"train features {X.shape}")

    tables = []
    for model in GRIDS:
        tables.append(grid_search(model, X, y, folds))
        params, row = best_params(tables[-1], model)
        log(f"{model}: {len(tables[-1])} configs, best {params} F1 {row['mean_f1']:.4f} +/- {row['std_f1']:.4f}"
            f", at grid edge: {edges_hit(model, params) or 'no'}")
    table = pd.concat(tables, ignore_index=True)
    table.to_csv(data.RESULTS_DIR / "classical_cv.csv", index=False)
    best = {model: best_params(table, model)[0] for model in GRIDS}
    plot_cv(table, best)

    ablation_table = ablation(X, y, folds, best)
    ablation_table.to_csv(data.RESULTS_DIR / "classical_ablation.csv", index=False)
    log("ablation\n" + ablation_table.drop(columns="params").round(4).to_string(index=False))

    evaluation = {split: load_features(split)[0] for split in EVAL_SPLITS}
    summary = {"feature_dims": {name: X[:, cols].shape[1] for name, cols in FEATURE_SETS.items()}, "models": {}}
    for model, params in best.items():
        _, row = best_params(table, model)
        entry = {"params": params, "at_grid_edge": edges_hit(model, params),
                 "cv_mean_f1": row["mean_f1"], "cv_std_f1": row["std_f1"],
                 "cv_mean_acc": row["mean_acc"], "cv_std_acc": row["std_acc"],
                 "input_dims": X.shape[1], "pca_dims": params.get("pca")}
        entry.update(refit_and_save(model, model, params, None, X, y, folds, evaluation))
        entry["weighted"] = {"class_weight": DEPLOY_WEIGHT, **refit_and_save(
            f"{model}_weighted", model, params, DEPLOY_WEIGHT, X, y, folds, evaluation)}
        summary["models"][model] = entry
        log(f"{model}: refitted on full train, predictions saved")
    summary["total_seconds"] = round(time.time() - start, 1)
    (data.RESULTS_DIR / "classical_best.json").write_text(json.dumps(summary, indent=2))
    log("done")


if __name__ == "__main__":
    main()
