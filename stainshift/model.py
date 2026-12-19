"""Image CNN, omics MLP and late-fusion model with two heads: grade (3 classes) and MSI (binary)."""
import torch
import torch.nn as nn


def conv(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2))


class ImageNet(nn.Module):
    def __init__(self, d=64):
        super().__init__()
        self.f = nn.Sequential(conv(3, 16), conv(16, 32), conv(32, 64), conv(64, d), nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.d = d

    def forward(self, x):
        return self.f(x)


class OmicsNet(nn.Module):
    def __init__(self, n_in, d=32):
        super().__init__()
        self.f = nn.Sequential(nn.Linear(n_in, 64), nn.ReLU(), nn.Dropout(0.2), nn.Linear(64, d), nn.ReLU())
        self.d = d

    def forward(self, o):
        return self.f(o)


class Model(nn.Module):
    """mode: 'image', 'omics' or 'fusion' (concatenated embeddings)."""
    def __init__(self, mode="image", n_genes=40):
        super().__init__()
        self.mode = mode
        self.img = ImageNet() if mode in ("image", "fusion") else None
        self.om = OmicsNet(n_genes) if mode in ("omics", "fusion") else None
        d = (self.img.d if self.img else 0) + (self.om.d if self.om else 0)
        self.grade = nn.Linear(d, 3); self.msi = nn.Linear(d, 1)

    def forward(self, x, o):
        z = [m(v) for m, v in ((self.img, x), (self.om, o)) if m is not None]
        z = torch.cat(z, 1)
        return self.grade(z), self.msi(z).squeeze(1)
