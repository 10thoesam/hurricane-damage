"""Dataset access shared by every script.

Label convention: damage = 1 (positive class), no_damage = 0.
Files are always listed in sorted order, so row i of a split refers to the same
image in every feature cache and every saved prediction file.
"""
import hashlib
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
PREDS_DIR = RESULTS_DIR / "preds"
FIGURES_DIR = ROOT / "figures"
CACHE_DIR = ROOT / "cache"
for _d in (RESULTS_DIR, PREDS_DIR, FIGURES_DIR, CACHE_DIR):
    _d.mkdir(parents=True, exist_ok=True)

SEED = 42
N_FOLDS = 5
SPLIT_DIRS = {
    "train": "train_another",
    "val": "validation_another",
    "test_bal": "test",
    "test_imb": "test_another",
}
CLASSES = ("no_damage", "damage")  # index = label


def list_split(split):
    """Return (paths, labels) for a split, in a fixed order."""
    paths, labels = [], []
    for label, name in enumerate(CLASSES):
        files = sorted((DATA_DIR / SPLIT_DIRS[split] / name).glob("*.jpeg"))
        paths += files
        labels += [label] * len(files)
    return paths, np.array(labels, dtype=np.int64)


def load_images(split):
    """Return (uint8 array [N, 128, 128, 3], labels). Cached in cache/ after first use."""
    cache = CACHE_DIR / f"images_{split}.npy"
    paths, y = list_split(split)
    if cache.exists():
        X = np.load(cache)
        if len(X) == len(y):
            return X, y
    X = np.stack([np.asarray(Image.open(p).convert("RGB")) for p in paths])
    np.save(cache, X)
    return X, y


def save_predictions(model, scores):
    """Save P(damage) per split. scores: dict with keys val, test_bal, test_imb."""
    arrays = {}
    for split in ("val", "test_bal", "test_imb"):
        _, y = list_split(split)
        s = np.asarray(scores[split], dtype=np.float64)
        assert s.shape == y.shape, (model, split, s.shape, y.shape)
        arrays[f"{split}_score"], arrays[f"{split}_y"] = s, y
    np.savez(PREDS_DIR / f"{model}.npz", **arrays)


def building_ids(split):
    """Location string (lon_lat, from the file name) of each image.

    The same building can appear several times, photographed on different days,
    so cross-validation must group by this id.
    """
    paths, _ = list_split(split)
    return np.array([p.stem for p in paths])


def _hashes(split):
    X, _ = load_images(split)
    return np.array([hashlib.md5(x.tobytes()).hexdigest() for x in X])


def unseen_image_mask(split):
    """True where the image is not pixel-identical to any train or val image."""
    seen = set(_hashes("train")) | set(_hashes("val"))
    return np.array([h not in seen for h in _hashes(split)])


def unseen_building_mask(split):
    """True where neither the image nor its exact location occurs in train or val."""
    seen = set(building_ids("train")) | set(building_ids("val"))
    return unseen_image_mask(split) & np.array([b not in seen for b in building_ids(split)])


def cv_splits():
    """5 stratified folds over the training set, never splitting a building."""
    _, y = list_split("train")
    cv = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    return list(cv.split(np.zeros(len(y)), y, building_ids("train")))
