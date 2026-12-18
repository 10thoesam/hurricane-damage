"""audit the dataset before we trust any score we get on it

run ->  .venv/bin/python src/audit_data.py
writes results/audit.json, figures/samples.png, figures/data_audit.png and
figures/data_audit_pairs.png

what we check
  1. how many images per split and class, and how many are exact copies
  2. do splits share buildings (same lon_lat in the file name)
  3. do test tiles overlap training tiles (near duplicates)
  4. can the label be guessed w/o looking at damage at all (location, mean color)
"""
import json
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from skimage.registration import phase_cross_correlation
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import cross_val_score
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import data

SPLITS = list(data.SPLIT_DIRS)
TEST_SPLITS = ("test_bal", "test_imb")
# blue / vermillion, colorblind safe
CLASS_COLORS = {0: "#0072b2", 1: "#d55e00"}
CLASS_LABELS = {0: "no damage", 1: "damage"}


def lonlat(split):
    """[N, 2] array of lon, lat pulled from the file names"""
    return np.array([[float(v) for v in b.split("_")] for b in data.building_ids(split)])


def to_metres(ll):
    """flat earth approx, good enough for distances under 1 km"""
    ll = np.asarray(ll)
    # 29.5 N is roughly the middle of the study area
    x = ll[:, 0] * 111_320 * np.cos(np.radians(29.5))
    return np.column_stack([x, ll[:, 1] * 110_900])


def by_class(y, mask=None):
    """count images per class, optionally only where mask is True"""
    y = y if mask is None else y[mask]
    return {"no_damage": int((y == 0).sum()), "damage": int((y == 1).sum()), "total": int(len(y))}


def overlap_table(hashes, ids, labels):
    """overlap between every pair of splits -> counted as images of split B that also show up in split A"""
    out = {}
    for i, a in enumerate(SPLITS):
        # location -> labels it has in split a
        labels_at = defaultdict(set)
        for b, lab in zip(ids[a], labels[a]):
            labels_at[b].add(int(lab))
        hashes_a = set(hashes[a])
        for b in SPLITS[i + 1:]:
            same_img = np.array([h in hashes_a for h in hashes[b]])
            same_loc = np.array([loc in labels_at for loc in ids[b]])
            opposite = np.array([(1 - lab) in labels_at.get(loc, ()) for loc, lab in zip(ids[b], labels[b])])
            same_label = np.array([lab in labels_at.get(loc, ()) for loc, lab in zip(ids[b], labels[b])])
            out[f"{b}_images_also_in_{a}"] = {
                "identical_image": by_class(labels[b], same_img),
                "same_location": by_class(labels[b], same_loc),
                "same_location_same_label": int(same_label.sum()),
                "same_location_same_label_and_identical": int((same_label & same_img).sum()),
                "same_location_opposite_label": int(opposite.sum()),
            }
    return out


def pixel_size(images, labels, coords, n_pairs=400):
    """estimate metres per pixel from neighbouring training tiles of the same class

    tiles of two buildings 10-40 m apart should be shifted copies of the same
    ground / we measure the shift w/ phase correlation, keep pairs where the
    overlap actually matches (correlation > 0.9), then compare shift to map distance
    """
    rng = np.random.default_rng(data.SEED)
    pairs = []
    for c in (0, 1):
        idx = np.flatnonzero(labels == c)
        dist, nb = NearestNeighbors(n_neighbors=2).fit(coords[idx]).kneighbors(coords[idx])
        for i in np.flatnonzero((dist[:, 1] > 10) & (dist[:, 1] < 40)):
            pairs.append((idx[i], idx[nb[i, 1]], dist[i, 1]))
    chosen = rng.choice(len(pairs), min(n_pairs, len(pairs)), replace=False)
    ratios = []
    for k in chosen:
        i, j, metres = pairs[k]
        a, b = images[i].mean(axis=2), images[j].mean(axis=2)
        dy, dx = phase_cross_correlation(a, b, normalization=None)[0].astype(int)
        if abs(dy) > 100 or abs(dx) > 100 or (dy == 0 and dx == 0):
            continue
        pa = a[max(dy, 0):128 + min(dy, 0), max(dx, 0):128 + min(dx, 0)]
        pb = b[max(-dy, 0):128 + min(-dy, 0), max(-dx, 0):128 + min(-dx, 0)]
        if np.corrcoef(pa.ravel(), pb.ravel())[0, 1] > 0.9:
            ratios.append(metres / np.hypot(dx, dy))
    return {"pairs_tried": int(len(chosen)), "pairs_verified_overlapping": len(ratios),
            "metres_per_pixel_median": round(float(np.median(ratios)), 3),
            "metres_per_pixel_iqr": [round(float(v), 3) for v in np.percentile(ratios, [25, 75])],
            "tile_width_m": round(float(np.median(ratios)) * 128, 1)}


def near_tiles(coords, labels, tile_m):
    """share of test images whose tile overlaps a training tile w/ the same label"""
    out = {}
    for s in TEST_SPLITS:
        out[s] = {}
        for c in (0, 1):
            nn = NearestNeighbors(n_neighbors=1).fit(coords["train"][labels["train"] == c])
            d = nn.kneighbors(coords[s][labels[s] == c])[0][:, 0]
            out[s][CLASS_LABELS[c].replace(" ", "_")] = {
                "median_distance_m": round(float(np.median(d)), 1),
                "share_within_half_tile": round(float((d < tile_m / 2).mean()), 4),
                "share_within_one_tile": round(float((d < tile_m).mean()), 4)}
    return out


def score_shortcut(model, Xtr, ytr, Xte, yte, masks):
    """fit a 'shortcut' classifier that never even sees the damage and score it"""
    model.fit(Xtr, ytr)
    p = model.predict_proba(Xte)[:, 1]
    out = {}
    for name, m in masks.items():
        pred = (p[m] > 0.5).astype(int)
        out[name] = {"n": by_class(yte, m), "accuracy": round(accuracy_score(yte[m], pred), 4),
                     "balanced_accuracy": round(balanced_accuracy_score(yte[m], pred), 4),
                     "macro_f1": round(f1_score(yte[m], pred, average="macro"), 4),
                     "roc_auc": round(roc_auc_score(yte[m], p[m]), 4)}
    return out


def colour_stats(X):
    """mean and std of each RGB channel -> 6 numbers per image"""
    X = X.astype(np.float32) / 255
    return np.hstack([X.mean(axis=(1, 2)), X.std(axis=(1, 2))])


def fig_samples(X, y):
    """4 random training tiles per class"""
    rng = np.random.default_rng(data.SEED)
    fig, axes = plt.subplots(2, 4, figsize=(6.5, 3.45))
    for row, c in zip(axes, (1, 0)):
        for ax, i in zip(row, rng.choice(np.flatnonzero(y == c), 4, replace=False)):
            ax.imshow(X[i])
            ax.set(xticks=[], yticks=[])
        row[0].set_ylabel(CLASS_LABELS[c].capitalize(), fontsize=10)
    fig.tight_layout(pad=0.4)
    fig.savefig(data.FIGURES_DIR / "samples.png", dpi=200)
    plt.close(fig)


def fig_pairs(X, y, ids, n=6):
    """locations that show up in both classes -> same building, two diffrent acquisitions"""
    where = defaultdict(dict)
    for i, (b, c) in enumerate(zip(ids, y)):
        where[b][int(c)] = i
    both = sorted(b for b, d in where.items() if len(d) == 2)
    pick = np.random.default_rng(data.SEED).choice(both, n, replace=False)
    fig, axes = plt.subplots(2, n, figsize=(6.5, 2.4))
    for r, c in enumerate((0, 1)):
        for ax, b in zip(axes[r], pick):
            ax.imshow(X[where[b][c]])
            ax.set(xticks=[], yticks=[])
        axes[r, 0].set_ylabel(CLASS_LABELS[c].capitalize(), fontsize=8.5)
    fig.tight_layout(pad=0.3)
    fig.savefig(data.FIGURES_DIR / "data_audit_pairs.png", dpi=200)
    plt.close(fig)


def fig_audit(coords, labels, hashes, ids):
    """left -> where the training tiles are / right -> how much of each test set we already saw"""
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(6.5, 2.9), width_ratios=[1.15, 1])
    for c in (1, 0):
        p = coords["train"][labels["train"] == c]
        ax.scatter(p[:, 0], p[:, 1], s=3, alpha=0.35, linewidths=0, color=CLASS_COLORS[c], label=CLASS_LABELS[c])
    ax.set(xlabel="Longitude", ylabel="Latitude")
    ax.set_title("Training tile locations", loc="left", fontsize=9)
    for h in ax.legend(frameon=False, markerscale=4, loc="lower right").legend_handles:
        h.set_alpha(1)

    seen_img = set(hashes["train"]) | set(hashes["val"])
    seen_loc = set(ids["train"]) | set(ids["val"])
    groups = [("Identical image in train/val", "#333333"), ("Only location in train/val", "#999999"),
              ("New building", "#dddddd")]
    rows = [(s, c) for s in TEST_SPLITS for c in (1, 0)]
    for k, (s, c) in enumerate(rows):
        m = labels[s] == c
        img = np.array([h in seen_img for h in hashes[s][m]])
        loc = np.array([b in seen_loc for b in ids[s][m]]) & ~img
        left = 0
        for share, (name, colour) in zip((img.mean(), loc.mean(), 1 - img.mean() - loc.mean()), groups):
            bx.barh(k, share * 100, left=left, color=colour, edgecolor="white", linewidth=1.2, height=0.65,
                    label=name if k == 0 else None)
            if share > 0.05:
                bx.text(left + share * 50, k, f"{share:.0%}", ha="center", va="center", fontsize=7.5,
                        color="white" if colour == "#333333" else "black")
            left += share * 100
    names = {"test_bal": "Balanced", "test_imb": "Imbalanced"}
    bx.set_yticks(range(4), [f"{names[s]}\n{CLASS_LABELS[c]}" for s, c in rows])
    bx.invert_yaxis()
    bx.set(xlabel="Share of test images (%)", xlim=(0, 100))
    bx.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.4, 1.0), fontsize=7.5, handlelength=1)
    fig.tight_layout(pad=0.5)
    fig.savefig(data.FIGURES_DIR / "data_audit.png", dpi=200)
    plt.close(fig)


def main():
    images, labels = {}, {}
    for s in SPLITS:
        images[s], labels[s] = data.load_images(s)
    hashes = {s: data._hashes(s) for s in SPLITS}
    ids = {s: data.building_ids(s) for s in SPLITS}
    coords = {s: lonlat(s) for s in SPLITS}
    metres = {s: to_metres(coords[s]) for s in SPLITS}
    audit = {"counts": {s: by_class(labels[s]) for s in SPLITS}}

    audit["within_split"] = {}
    for s in SPLITS:
        at = defaultdict(list)
        for b, c in zip(ids[s], labels[s]):
            at[b].append(int(c))
        repeated = [v for v in at.values() if len(v) > 1]
        audit["within_split"][s] = {
            "distinct_locations": len(at),
            "exact_duplicate_images_beyond_first": int(len(ids[s]) - len(set(hashes[s]))),
            "locations_with_more_than_one_image": len(repeated),
            "of_which_have_both_labels": sum(len(set(v)) == 2 for v in repeated)}
    audit["between_splits"] = overlap_table(hashes, ids, labels)
    audit["counts_after_masks"] = {s: {
        "unseen_image_mask": by_class(labels[s], data.unseen_image_mask(s)),
        "unseen_building_mask": by_class(labels[s], data.unseen_building_mask(s))} for s in TEST_SPLITS}

    audit["pixel_size_estimate"] = pixel_size(images["train"], labels["train"], metres["train"])
    tile = audit["pixel_size_estimate"]["tile_width_m"]
    audit["near_duplicates_same_label_train_tile"] = near_tiles(metres, labels, tile)

    audit["geographic_extent"] = {s: {CLASS_LABELS[c].replace(" ", "_"): {
        "lon": [float(coords[s][labels[s] == c][:, 0].min()), float(coords[s][labels[s] == c][:, 0].max())],
        "lat": [float(coords[s][labels[s] == c][:, 1].min()), float(coords[s][labels[s] == c][:, 1].max())]}
        for c in (0, 1)} for s in SPLITS}
    # no no_damage training tile is east of this
    east = float(coords["train"][labels["train"] == 0][:, 0].max())
    audit["east_of_all_no_damage_training_tiles"] = {
        "longitude": east, **{s: by_class(labels[s], coords[s][:, 0] > east) for s in SPLITS}}

    # shortcut 1 -> location only, k picked w/ grouped cv on train
    ks, cv = (1, 5, 15, 45, 101), data.cv_splits()
    cv_acc = {k: float(cross_val_score(KNeighborsClassifier(k), metres["train"], labels["train"], cv=cv).mean())
              for k in ks}
    k = max(cv_acc, key=cv_acc.get)
    masks = {"all": np.ones(len(labels["test_imb"]), bool), "unseen_buildings": data.unseen_building_mask("test_imb")}
    audit["location_only_knn_on_test_imb"] = {
        "k": k, "cv_accuracy_by_k": {str(a): round(b, 4) for a, b in cv_acc.items()},
        **score_shortcut(KNeighborsClassifier(k), metres["train"], labels["train"],
                         metres["test_imb"], labels["test_imb"], masks)}
    # shortcut 2 -> mean and spread of the 3 color channels, basically the overall look of the scene
    audit["colour_statistics_only_logreg_on_test_imb"] = score_shortcut(
        make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
        colour_stats(images["train"]), labels["train"], colour_stats(images["test_imb"]), labels["test_imb"], masks)

    (data.RESULTS_DIR / "audit.json").write_text(json.dumps(audit, indent=2))
    print(json.dumps(audit, indent=1))
    fig_samples(images["train"], labels["train"])
    fig_pairs(images["train"], labels["train"], ids["train"])
    fig_audit(coords, labels, hashes, ids)


if __name__ == "__main__":
    main()
