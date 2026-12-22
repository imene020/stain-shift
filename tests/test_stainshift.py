import numpy as np
import pytest
import torch

from stainshift.data import HOSPITAL, colour_stats, load, subsample, to_float
from stainshift.model import PatchNet, adapt_bn, predict
from stainshift.stain import hed_jitter, macenko_params, normalize_batch, reference
from stainshift.train import auroc

pytestmark = pytest.mark.filterwarnings("ignore")


@pytest.fixture(scope="module")
def data():
    try:
        return load()
    except FileNotFoundError:
        pytest.skip("run `python extract.py` first to cache the Camelyon17 patches")


def test_splits_are_the_wilds_hospital_domains(data):
    """The four splits are the WILDS domain splits: training hospitals, hospital 4, hospital 5."""
    assert set(data) == set(HOSPITAL)
    for s, (x, y) in data.items():
        assert x.dtype == np.uint8 and x.ndim == 4 and x.shape[3] == 3
        assert set(np.unique(y)) == {0, 1}
        assert abs(y.mean() - 0.5) < 0.01, f"{s} is not class-balanced"
    assert len(data["train"][1]) >= 10000


def test_hospitals_really_do_look_different(data):
    """The shift this project is about is visible in the raw pixels, not an artefact of the model."""
    home = colour_stats(data["id_val"][0])
    for s in ("ood_val", "ood_test"):
        d = np.abs(colour_stats(data[s][0]) - home).max()
        assert d > 0.05, f"{s} has the same mean colour as the training hospitals"


def test_macenko_moves_a_patch_towards_the_reference(data):
    """Normalising towards a reference brings the estimated stain vectors closer to it."""
    src, tgt = data["train"][0][:100], data["ood_test"][0][:20]
    ref = reference([p.astype(np.float32) / 255.0 for p in src])
    out = normalize_batch(tgt, ref)
    assert out.shape == (20, 3) + tgt.shape[1:3]
    assert out.min() >= 0.0 and out.max() <= 1.0

    def gap(img):
        p = macenko_params(img)
        return np.nan if p is None else float(np.abs(p[0] - ref[0]).mean())

    before = [gap(p.astype(np.float32) / 255.0) for p in tgt]
    after = [gap(p.transpose(1, 2, 0)) for p in out]
    before, after = np.array(before), np.array(after)
    ok = ~(np.isnan(before) | np.isnan(after))
    assert (after[ok] < before[ok]).mean() > 0.8


def test_greyscale_removes_colour(data):
    from run_all import grey
    g = grey(data["train"][0][:50])
    assert np.allclose(g[:, 0], g[:, 1]) and np.allclose(g[:, 1], g[:, 2])


def test_hed_jitter_changes_colour_but_keeps_the_range(data):
    rng = np.random.default_rng(0)
    b = to_float(data["train"][0][:16])
    out = hed_jitter(b, rng)
    assert out.shape == b.shape and out.min() >= 0.0 and out.max() <= 1.0
    assert np.abs(out - b).mean() > 0.01


def test_auroc_matches_the_definition():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 300)
    p = rng.random(300) + 0.4 * y
    pos, neg = p[y == 1], p[y == 0]
    brute = np.mean((pos[:, None] > neg[None]) + 0.5 * (pos[:, None] == neg[None]))
    assert abs(auroc(y, p) - brute) < 1e-9
    assert auroc(np.array([0, 0, 1, 1]), np.array([0.1, 0.2, 0.3, 0.4])) == 1.0


def test_adabn_changes_statistics_but_not_weights(data):
    m = PatchNet(width=8).eval()
    x = data["ood_test"][0][:256]
    a = adapt_bn(m, x)
    w0 = dict(m.named_parameters())
    for n, p in a.named_parameters():
        assert torch.equal(p, w0[n]), f"AdaBN changed the weight {n}"
    bn = [b for b in a.modules() if isinstance(b, torch.nn.BatchNorm2d)][0]
    bn0 = [b for b in m.modules() if isinstance(b, torch.nn.BatchNorm2d)][0]
    assert not torch.allclose(bn.running_mean, bn0.running_mean)


def test_few_label_pool_is_disjoint_from_the_evaluation_patches(data):
    """The patches used for fine-tuning must never appear in the target-hospital test set."""
    from run_all import N_ADAPT
    x, y = data["ood_test"]
    assert len(x) > N_ADAPT + 1000
    xk, yk = subsample(x[:N_ADAPT], y[:N_ADAPT], 200, seed=0)
    assert set(np.unique(yk)) == {0, 1} and abs(yk.mean() - 0.5) < 1e-9
    pool = {p.tobytes() for p in x[:N_ADAPT]}
    assert not any(p.tobytes() in pool for p in x[N_ADAPT:N_ADAPT + 500])


def test_predict_returns_probabilities(data):
    m = PatchNet(width=8)
    p = predict(m, data["id_val"][0][:64])
    assert p.shape == (64,) and p.min() >= 0 and p.max() <= 1
