"""Training and evaluation for the Camelyon17 hospital-shift study."""
import numpy as np
import torch
import torch.nn as nn

from .data import batches, to_float
from .model import PatchNet, predict
from .stain import hed_jitter

torch.set_num_threads(2)


def flips(b, rng):
    """Random horizontal / vertical flips and 90-degree rotations (rotation-invariant tissue)."""
    if rng.random() < 0.5:
        b = b[:, :, :, ::-1]
    if rng.random() < 0.5:
        b = b[:, :, ::-1, :]
    k = rng.integers(4)
    return np.ascontiguousarray(np.rot90(b, k, axes=(2, 3)))


def train(x, y, epochs=6, bs=128, lr=2e-3, seed=0, stain_aug=False, prep=None, model=None, width=24,
          log=None):
    """Train a PatchNet on uint8 patches. prep: optional uint8 -> float32 NCHW preprocessing."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    m = PatchNet(width=width) if model is None else model
    opt = torch.optim.Adam(m.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs * max(1, len(y) // bs))
    lossf = nn.BCEWithLogitsLoss()
    yt = torch.from_numpy(y.astype(np.float32))
    for ep in range(epochs):
        m.train()
        tot = 0.0
        for idx in batches(len(y), bs, rng):
            b = to_float(x[idx]) if prep is None else prep(x[idx])
            b = flips(b, rng)
            if stain_aug:
                b = hed_jitter(b, rng)
            opt.zero_grad()
            loss = lossf(m(torch.from_numpy(b)), yt[idx])
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.detach().item() * len(idx)
        if log:
            print(f"  {log} epoch {ep + 1}/{epochs} loss {tot / len(y):.4f}", flush=True)
    return m.eval()


def auroc(y, p):
    """Rank-based AUROC (ties averaged)."""
    y = np.asarray(y)
    r = np.empty(len(p), dtype=float)
    order = np.argsort(p, kind="mergesort")
    sp = p[order]
    i = 0
    while i < len(sp):
        j = i
        while j + 1 < len(sp) and sp[j + 1] == sp[i]:
            j += 1
        r[order[i:j + 1]] = (i + j) / 2.0 + 1
        i = j + 1
    n1, n0 = (y == 1).sum(), (y == 0).sum()
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def evaluate(model, x, y, prep=None):
    p = predict(model, x, prep=prep)
    return {"acc": float(((p > 0.5) == (y == 1)).mean()), "auroc": float(auroc(y, p))}
