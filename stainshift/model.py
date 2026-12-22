"""A small batch-normalised CNN for 64x64 H&E patches (tumour vs normal)."""
import numpy as np
import torch
import torch.nn as nn


def conv(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2))


class PatchNet(nn.Module):
    """4 conv blocks -> global average pool -> 1 logit. BatchNorm is kept so AdaBN is possible."""

    def __init__(self, width=24, in_ch=3):
        super().__init__()
        w = width
        self.f = nn.Sequential(conv(in_ch, w), conv(w, 2 * w), conv(2 * w, 4 * w), conv(4 * w, 4 * w),
                               nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.head = nn.Linear(4 * w, 1)

    def forward(self, x):
        return self.head(self.f(x)).squeeze(1)


def reset_bn(model):
    """Clear the running BatchNorm statistics so they can be re-estimated on another hospital (AdaBN)."""
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.reset_running_stats()
            m.momentum = None          # cumulative average over the passes we make
    return model


@torch.no_grad()
def adapt_bn(model, x, bs=256, passes=1):
    """Re-estimate BatchNorm statistics on *unlabelled* target patches. Weights are untouched."""
    import copy

    from .data import to_float
    m = reset_bn(copy.deepcopy(model)).train()
    for _ in range(passes):
        for i in range(0, len(x), bs):
            m(torch.from_numpy(to_float(x[i:i + bs])))
    return m.eval()


@torch.no_grad()
def predict(model, x, bs=512, prep=None):
    """Sigmoid probabilities for a uint8 patch stack."""
    from .data import to_float
    model.eval()
    out = []
    for i in range(0, len(x), bs):
        b = x[i:i + bs]
        b = to_float(b) if prep is None else prep(b)
        out.append(torch.sigmoid(model(torch.from_numpy(b))).numpy())
    return np.concatenate(out)
