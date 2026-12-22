"""Loading and batching of the cached Camelyon17-WILDS patches."""
import os

import numpy as np

CACHE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "patches.npz")

# WILDS domain splits: the hospital each split comes from.
HOSPITAL = {"train": "1-3", "id_val": "1-3", "ood_val": "4", "ood_test": "5"}


def load(path=CACHE):
    """Return {split: (x_uint8 (N,H,W,3), y (N,))} for the four WILDS splits."""
    z = np.load(path)
    return {s: (z[f"x_{s}"], z[f"y_{s}"]) for s in HOSPITAL}


def to_float(x):
    """uint8 (N,H,W,3) -> float32 (N,3,H,W) in [0,1]."""
    return (x.astype(np.float32) / 255.0).transpose(0, 3, 1, 2)


def batches(n, bs, rng=None):
    """Yield index arrays of size bs, shuffled when rng is given."""
    idx = np.arange(n)
    if rng is not None:
        rng.shuffle(idx)
    for i in range(0, n, bs):
        yield idx[i:i + bs]


def colour_stats(x):
    """Mean RGB of a uint8 patch stack, as a cheap summary of a hospital's staining."""
    return x.reshape(-1, 3).mean(0) / 255.0


def subsample(x, y, n, seed=0, balanced=True):
    """Take n patches, class-balanced by default."""
    rng = np.random.default_rng(seed)
    if not balanced:
        i = rng.choice(len(y), n, replace=False)
        return x[i], y[i]
    per = n // 2
    i = np.concatenate([rng.choice(np.flatnonzero(y == c), per, replace=False) for c in (0, 1)])
    rng.shuffle(i)
    return x[i], y[i]
