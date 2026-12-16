"""Hand-crafted features for the classical models: HOG + colour histograms.

HOG (shape and texture): greyscale image, 9 orientations, 16x16-pixel cells,
2x2-cell blocks, L2-Hys normalisation. A 128x128 image has 8x8 cells, hence
7x7 blocks x 4 cells x 9 orientations = 1764 values.

Colour: one 32-bin histogram per channel of RGB and of HSV (6 x 32 = 192
values), each normalised to sum to 1. Flood water and debris change the overall
colour of a scene, which HOG cannot see.

Every image is processed on its own, so nothing is learned from the data here
and extracting features before cross-validation causes no leakage.

Run directly to build the cache:  python src/features.py
"""
import time

import numpy as np
from joblib import Parallel, delayed
from skimage.color import rgb2gray, rgb2hsv
from skimage.feature import hog

import data

N_JOBS = 9
HOG_PARAMS = dict(orientations=9, pixels_per_cell=(16, 16),
                  cells_per_block=(2, 2), block_norm="L2-Hys")
COLOR_BINS = 32
HOG_DIM = 1764
COLOR_DIM = 6 * COLOR_BINS

# Columns of the feature matrix that belong to each feature set.
FEATURE_SETS = {
    "hog": slice(0, HOG_DIM),
    "color": slice(HOG_DIM, HOG_DIM + COLOR_DIM),
    "both": slice(0, HOG_DIM + COLOR_DIM),
}


def color_histogram(image):
    """32-bin histograms of R, G, B, H, S, V, each summing to 1."""
    rgb = image / 255.0
    channels = np.concatenate([rgb, rgb2hsv(rgb)], axis=2).reshape(-1, 6)
    hists = [np.histogram(channels[:, c], bins=COLOR_BINS, range=(0, 1))[0] for c in range(6)]
    return np.concatenate(hists) / len(channels)


def extract_one(image):
    """Feature vector of one uint8 RGB image: HOG first, then colour."""
    return np.concatenate([hog(rgb2gray(image), **HOG_PARAMS), color_histogram(image)]).astype(np.float32)


def load_features(split):
    """Return (features [N, 1956], labels). Cached in cache/ after first use."""
    # The settings are part of the file name, so changing them rebuilds the cache.
    cache = data.CACHE_DIR / f"features_{split}_hog9x16x2_color{COLOR_BINS}.npy"
    images, y = data.load_images(split)
    if cache.exists():
        X = np.load(cache)
        if X.shape == (len(y), HOG_DIM + COLOR_DIM):
            return X, y
    X = np.stack(Parallel(n_jobs=N_JOBS, batch_size=64)(delayed(extract_one)(im) for im in images))
    assert X.shape == (len(y), HOG_DIM + COLOR_DIM) and np.isfinite(X).all()
    np.save(cache, X)
    return X, y


if __name__ == "__main__":
    print(f"HOG {HOG_DIM} + colour {COLOR_DIM} = {HOG_DIM + COLOR_DIM} features per image")
    for name in data.SPLIT_DIRS:
        start = time.time()
        print(name, load_features(name)[0].shape, f"{time.time() - start:.1f}s")
