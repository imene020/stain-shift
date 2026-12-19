import copy
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score, roc_auc_score
from .model import Model
from .stain import hed_jitter


def standardize_omics(O, stats=None):
    """Per-centre z-scoring of gene expression (label-free batch correction)."""
    mu, sd = (O.mean(0), O.std(0) + 1e-6) if stats is None else stats
    return ((O - mu) / sd).astype(np.float32)


def train(X, O, G, M, mode="image", aug=False, epochs=10, bs=32, seed=0, lr=2e-3):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    m = Model(mode); opt = torch.optim.Adam(m.parameters(), lr=lr, weight_decay=1e-4)
    n = len(X)
    for _ in range(epochs):
        m.train(); perm = rng.permutation(n)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]; xb = X[idx]
            if aug:
                xb = hed_jitter(xb, rng)
            lg, lm = m(torch.from_numpy(xb), torch.from_numpy(O[idx]))
            loss = F.cross_entropy(lg, torch.from_numpy(G[idx]).long()) + \
                F.binary_cross_entropy_with_logits(lm, torch.from_numpy(M[idx]).float())
            opt.zero_grad(); loss.backward(); opt.step()
    m.eval()
    # "precise BN": re-estimate BatchNorm statistics on the clean source training set, so that
    # eval-mode statistics match the data (running averages are noisy with augmentation + small batches)
    return adabn(m, X, O)


@torch.no_grad()
def predict(m, X, O, bs=128):
    pg, pm = [], []
    for i in range(0, len(X), bs):
        lg, lm = m(torch.from_numpy(X[i:i + bs]), torch.from_numpy(O[i:i + bs]))
        pg.append(torch.softmax(lg, 1).numpy()); pm.append(torch.sigmoid(lm).numpy())
    return np.concatenate(pg), np.concatenate(pm)


@torch.no_grad()
def adabn(m, X, O, bs=64):
    m2 = copy.deepcopy(m)
    for mod in m2.modules():
        if isinstance(mod, torch.nn.BatchNorm2d):
            mod.reset_running_stats(); mod.momentum = None
    m2.train()
    for i in range(0, len(X), bs):
        m2(torch.from_numpy(X[i:i + bs]), torch.from_numpy(O[i:i + bs]))
    m2.eval()
    return m2


def ece(p, y, bins=10):
    conf = p.max(1); pred = p.argmax(1); e = 0.0
    for a, b in zip(np.linspace(0, 1, bins + 1)[:-1], np.linspace(0, 1, bins + 1)[1:]):
        s = (conf > a) & (conf <= b)
        if s.any():
            e += s.mean() * abs((pred[s] == y[s]).mean() - conf[s].mean())
    return float(e)


def scores(pg, pm, G, M):
    return {"grade_macroF1": float(f1_score(G, pg.argmax(1), average="macro")),
            "grade_acc": float((pg.argmax(1) == G).mean()),
            "grade_ECE": ece(pg, G),
            "MSI_AUROC": float(roc_auc_score(M, pm)) if len(set(M)) > 1 else float("nan")}
