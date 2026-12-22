"""Stain normalisation (Macenko) and stain augmentation (HED jitter) for H&E images in [0,1]."""
import numpy as np

IO = 1.0


def _od(rgb):
    return -np.log(np.clip(rgb, 1e-4, 1.0) / IO)


def macenko_params(rgb, beta=0.15, alpha=1.0):
    """Estimate the 2 stain vectors (H, E) and the 99th-percentile concentrations of one image (H,W,3)."""
    od = _od(rgb).reshape(-1, 3)
    od = od[od.max(1) > beta]   # keep stained pixels (eosin can have low red OD)
    if len(od) < 10:
        return None
    _, V = np.linalg.eigh(np.cov(od.T)); V = V[:, [2, 1]]
    V = V * np.sign(V.sum(0, keepdims=True))
    proj = od @ V; phi = np.arctan2(proj[:, 1], proj[:, 0])
    a1, a2 = np.percentile(phi, alpha), np.percentile(phi, 100 - alpha)
    v1 = V @ np.array([np.cos(a1), np.sin(a1)]); v2 = V @ np.array([np.cos(a2), np.sin(a2)])
    S = np.stack([v1, v2]) if v1[0] > v2[0] else np.stack([v2, v1])   # H has larger red OD
    S = S * np.sign(S.sum(1, keepdims=True)); S /= np.linalg.norm(S, axis=1, keepdims=True)
    C = np.linalg.lstsq(S.T, _od(rgb).reshape(-1, 3).T, rcond=None)[0]
    return S, np.percentile(np.clip(C, 0, None), 99, axis=1)


def macenko_normalize(rgb, ref):
    """Map an image (H,W,3) onto the reference stain vectors / concentration range (S_ref, maxC_ref)."""
    p = macenko_params(rgb)
    if p is None:
        return rgb
    S, maxC = p; S_ref, maxC_ref = ref
    C = np.linalg.lstsq(S.T, _od(rgb).reshape(-1, 3).T, rcond=None)[0]
    C = np.clip(C, 0, None) * (maxC_ref / np.maximum(maxC, 1e-6))[:, None]
    out = IO * np.exp(-(S_ref.T @ C)).T.reshape(rgb.shape)
    return np.clip(out, 0, 1).astype(np.float32)


def normalize_batch(x_uint8, ref):
    """Macenko-normalise a uint8 patch stack (N,H,W,3) onto `ref`; returns float32 (N,3,H,W)."""
    out = np.empty((len(x_uint8), 3) + x_uint8.shape[1:3], dtype=np.float32)
    for i, p in enumerate(x_uint8):
        out[i] = macenko_normalize(p.astype(np.float32) / 255.0, ref).transpose(2, 0, 1)
    return out


def reference(images):
    """Pool reference stain parameters from several (H,W,3) source images."""
    ps = [p for p in (macenko_params(im) for im in images) if p is not None]
    S = np.mean([p[0] for p in ps], 0); S /= np.linalg.norm(S, axis=1, keepdims=True)
    return S, np.mean([p[1] for p in ps], 0)


HED = np.array([[0.65, 0.70, 0.29], [0.07, 0.99, 0.11], [0.27, 0.57, 0.78]])
HED = HED / np.linalg.norm(HED, axis=1, keepdims=True)
HED_INV = np.linalg.inv(HED)


def hed_jitter(batch, rng, sigma=0.25, bias=0.05):
    """Random per-image scaling/shift of the H, E, D concentrations (Tellez et al. style). batch (N,3,H,W)."""
    out = np.empty_like(batch)
    for i, x in enumerate(batch):
        rgb = x.transpose(1, 2, 0)
        C = _od(rgb).reshape(-1, 3) @ HED_INV
        C = C * rng.uniform(1 - sigma, 1 + sigma, 3) + rng.uniform(-bias, bias, 3)
        out[i] = np.clip(np.exp(-(C @ HED)), 0, 1).reshape(rgb.shape).transpose(2, 0, 1)
    return out.astype(np.float32)
