"""writes the report's latex tables straight from the csvs in results/

run after evaluate.py ->  python src/make_tables.py
"""
import json

import pandas as pd

from data import RESULTS_DIR, ROOT

OUT = ROOT / "report" / "tables"
OUT.mkdir(parents=True, exist_ok=True)
NAMES = {"logreg": "Logistic regression", "svm": "SVM (RBF)", "rf": "Random forest",
         "cnn": "CNN (from scratch)", "resnet18": "ResNet18 (fine-tuned)"}


def write(name, columns, header, rows):
    body = "\n".join(" & ".join(r) + r" \\" for r in rows)
    (OUT / f"{name}.tex").write_text(
        f"\\begin{{tabular}}{{{columns}}}\n\\toprule\n{header} \\\\\n\\midrule\n{body}\n\\bottomrule\n\\end{{tabular}}\n")


def f3(x):
    # never round up to a perfect score
    return "$>$0.999" if 0.9995 <= x < 1 else f"{x:.3f}"


# 1. test performance at threshold 0.5
metrics = pd.read_csv(RESULTS_DIR / "metrics.csv").set_index(["model", "subset"])
rows = []
for m, label in NAMES.items():
    for subset, short in (("test_bal_published", "Balanced"), ("test_imb_published", "Imbalanced")):
        r = metrics.loc[(m, subset)]
        rows.append([label if short == "Balanced" else "", short, f3(r.accuracy),
                     f"{r.macro_f1:.3f} [{r.macro_f1_lo:.3f}, {r.macro_f1_hi:.3f}]",
                     f3(r.precision_damage), f3(r.recall_damage),
                     f3(r.precision_no_damage), f3(r.recall_no_damage), f3(r.roc_auc)])
write("main", "llccccccc",
      "& & & & \\multicolumn{2}{c}{Damage} & \\multicolumn{2}{c}{No damage} & \\\\\n"
      "Model & Test set & Acc. & Macro-F1 [95\\% CI] & Prec. & Rec. & Prec. & Rec. & AUC", rows)

# 2. how the macro f1 drop breaks down
d = pd.read_csv(RESULTS_DIR / "metrics_decomposition.csv")
d = d[d.metric.str.contains("macro")].set_index(["model", "name"])
rows = []
for m, label in NAMES.items():
    cells = [label]
    for e in ("total_drop_A_minus_D", "leakage_A_minus_B", "different_images_B_minus_C", "class_ratio_C_minus_D"):
        r = d.loc[(m, e)]
        cells.append(f"${r.value:.3f}$ [${r.lo:.3f}$, ${r.hi:.3f}$]" if e != "total_drop_A_minus_D" else f"{r.value:.3f}")
    rows.append(cells)
write("decomposition", "lcccc", "Model & Total drop & Duplicated images & Different images & Class ratio", rows)

# 3. mitigations on the imbalanced test set
t = pd.read_csv(RESULTS_DIR / "threshold.csv")
t = t[t.subset == "test_imb_published"].set_index(["model", "strategy"])
rows = []
for m, label in NAMES.items():
    tuned = t.loc[(m, "tuned_on_val_8to1")]
    weighted = f3(t.loc[(m, "class_weighted_0.5")].macro_f1) if (m, "class_weighted_0.5") in t.index else "--"
    rows.append([label, f3(t.loc[(m, "default_0.5")].macro_f1), weighted, f3(tuned.macro_f1),
                 f"{tuned.threshold:.2f}",
                 f"${tuned.macro_f1_gain:+.3f}$ [${tuned.macro_f1_gain_lo:.3f}$, ${tuned.macro_f1_gain_hi:.3f}$]"])
write("mitigation", "lccccc",
      "Model & Threshold 0.5 & Class weights & Tuned & Cutoff & Gain from tuning [95\\% CI]", rows)

# 4. cross validation
best = json.loads((RESULTS_DIR / "classical_best.json").read_text())["models"]
deep = json.loads((RESULTS_DIR / "deep_best.json").read_text())
p, c = {m: best[m]["params"] for m in best}, deep["cnn_config"]


def pca_text(params):
    """what pca setting cv actually picked, used to be hardcoded as no PCA"""
    return "no PCA" if params.get("pca") is None else f"PCA to {params['pca']}"


rows = [
    [NAMES["logreg"], "$C$ ($10^{-4}$ to $1$), PCA", f"$C={p['logreg']['C']}$, {pca_text(p['logreg'])}"],
    [NAMES["svm"], "$C$, $\\gamma$, PCA", f"$C={p['svm']['C']:.0f}$, $\\gamma={p['svm']['gamma']}$, {pca_text(p['svm'])}"],
    [NAMES["rf"], "trees, maximum depth", f"{p['rf']['n_estimators']} trees, depth {p['rf']['max_depth']}"],
    [NAMES["cnn"], "learning rate, filters, dropout", f"lr {c['lr']}, {c['filters']} filters, dropout {c['dropout']}"],
]
for row, s in zip(rows, [best["logreg"], best["svm"], best["rf"], None]):
    mean, std = (s["cv_mean_f1"], s["cv_std_f1"]) if s else (deep["cnn_cv"]["mean_f1"], deep["cnn_cv"]["std_f1"])
    row.append(f"${mean:.3f} \\pm {std:.3f}$")
write("cv", "lllc", "Model & Tuned & Selected & CV macro-F1", rows)
print("tables written to", OUT)
