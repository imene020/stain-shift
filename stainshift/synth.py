"""Synthetic H&E colon-tissue patches with known grade and MSI status, plus matching omics vectors.

Tissue is generated as stain *concentration* maps (haematoxylin = nuclei, eosin = stroma/cytoplasm)
and converted to RGB with the Beer–Lambert law and a centre-specific stain matrix, which is exactly
what changes between hospitals and scanners. Biology:
  * grade 1–3: more, larger, more irregular nuclei and loss of gland lumens with higher grade
  * MSI-high: dense tumour-infiltrating lymphocytes (small dark round nuclei) + a transcriptomic
    signature (immune / interferon genes up) in the omics vector
"""
from dataclasses import dataclass
import numpy as np
from scipy import ndimage as ndi

# rows: optical density of H, E, residual per RGB channel (Ruifrok & Johnston-like defaults)
BASE_STAINS = np.array([[0.65, 0.70, 0.29], [0.07, 0.99, 0.11], [0.27, 0.57, 0.78]])


@dataclass
class Centre:
    name: str
    stains: np.ndarray
    h_scale: float = 1.0
    e_scale: float = 1.0
    blur: float = 0.0
    noise: float = 0.01
    background: float = 0.0  # extra global optical density (yellowish scan)


def _norm(m):
    return m / np.linalg.norm(m, axis=1, keepdims=True)


CENTRES = {
    "A": Centre("A", _norm(BASE_STAINS)),
    "B": Centre("B", _norm(np.array([[0.55, 0.78, 0.30], [0.10, 0.95, 0.30], [0.27, 0.57, 0.78]])),
                h_scale=1.35, e_scale=0.7, blur=0.8, noise=0.02),
    "C": Centre("C", _norm(np.array([[0.75, 0.60, 0.28], [0.02, 0.90, 0.45], [0.27, 0.57, 0.78]])),
                h_scale=0.75, e_scale=1.3, blur=0.4, noise=0.015, background=0.08),
}

N_GENES = 40


def _blobs(rng, size, n, rmin, rmax, irregular):
    yy, xx = np.mgrid[:size, :size]; out = np.zeros((size, size))
    for _ in range(n):
        cy, cx = rng.uniform(0, size, 2); r = rng.uniform(rmin, rmax)
        ang = np.arctan2(yy - cy, xx - cx)
        rr = r * (1 + irregular * (0.25 * np.sin(3 * ang + rng.uniform(0, 6)) + 0.15 * np.sin(5 * ang + rng.uniform(0, 6))))
        out = np.maximum(out, np.clip(1.3 - np.hypot(yy - cy, xx - cx) / rr, 0, 1))
    return out


def patch(rng, grade, msi, centre: Centre, size=64):
    yy, xx = np.mgrid[:size, :size]
    E = 0.35 + 0.15 * ndi.gaussian_filter(rng.normal(size=(size, size)), 3)
    # gland lumens (white, no stain): many clean lumens in grade 1, few in grade 3
    n_lumen = {1: 3, 2: 2, 3: 0}[grade] + rng.integers(0, 2)
    lumen = _blobs(rng, size, n_lumen, 6, 11, 0.1) > 0.3
    nuclei = _blobs(rng, size, {1: 14, 2: 24, 3: 36}[grade] + rng.integers(-3, 4),
                    {1: 1.8, 2: 2.3, 3: 2.8}[grade], {1: 2.6, 2: 3.6, 3: 4.6}[grade], {1: 0.1, 2: 0.4, 3: 0.8}[grade])
    H = 0.9 * nuclei
    if msi:  # tumour-infiltrating lymphocytes
        H = np.maximum(H, 1.1 * _blobs(rng, size, 14 + rng.integers(0, 8), 1.0, 1.5, 0.0))
    else:
        H = np.maximum(H, 1.1 * _blobs(rng, size, 6 + rng.integers(0, 8), 1.0, 1.5, 0.0))
    E = np.where(lumen, 0.02, E); H = np.where(lumen, 0, H)
    C = np.stack([H * centre.h_scale, E * centre.e_scale, np.full_like(H, centre.background)], -1)
    OD = C @ centre.stains
    if centre.blur:
        OD = ndi.gaussian_filter(OD, (centre.blur, centre.blur, 0))
    rgb = np.exp(-OD) + rng.normal(0, centre.noise, OD.shape)
    return np.clip(rgb, 0, 1).astype(np.float32)


def omics(rng, grade, msi, centre_name):
    """40-gene expression vector: proliferation genes track grade, immune/IFN genes track MSI,
    plus a small centre batch effect (different sequencing lab)."""
    g = rng.normal(0, 1, N_GENES)
    g[:8] += 0.35 * (grade - 2)            # proliferation
    g[8:16] += 0.35 * (1 if msi else -1)   # immune / interferon signature
    g += {"A": 0.0, "B": 0.25, "C": -0.2}[centre_name]
    return g.astype(np.float32)


def dataset(centre, n, seed, size=64, p_msi=0.35):
    rng = np.random.default_rng(seed)
    c = CENTRES[centre]
    X = np.empty((n, 3, size, size), np.float32); O = np.empty((n, N_GENES), np.float32)
    G = rng.integers(1, 4, n); M = (rng.random(n) < p_msi).astype(int)
    for i in range(n):
        X[i] = patch(rng, G[i], M[i], c, size).transpose(2, 0, 1)
        O[i] = omics(rng, G[i], M[i], centre)
    return X, O, G - 1, M
