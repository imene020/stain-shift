import numpy as np
import torch
from stainshift.synth import dataset, CENTRES, N_GENES
from stainshift.stain import macenko_params, macenko_normalize, reference, hed_jitter
from stainshift.model import Model
from stainshift.train import scores, standardize_omics, ece


def test_dataset_shapes_and_labels():
    X, O, G, M = dataset("A", 12, 0)
    assert X.shape == (12, 3, 64, 64) and O.shape == (12, N_GENES)
    assert set(G) <= {0, 1, 2} and set(M) <= {0, 1}
    assert 0 <= X.min() and X.max() <= 1


def test_centres_differ_in_colour():
    a = dataset("A", 30, 1)[0].mean((0, 2, 3)); b = dataset("B", 30, 1)[0].mean((0, 2, 3))
    assert np.abs(a - b).sum() > 0.03


def test_macenko_recovers_eosin_vector_and_is_near_identity_on_source():
    X = dataset("A", 20, 2)[0]
    S, _ = macenko_params(X[0].transpose(1, 2, 0))
    assert S[1, 1] > 0.9                       # eosin vector dominated by green OD
    ref = reference([x.transpose(1, 2, 0) for x in X])
    im = X[3].transpose(1, 2, 0)
    assert np.abs(macenko_normalize(im, ref) - im).mean() < 0.03


def test_macenko_moves_other_centre_towards_source():
    Xa = dataset("A", 30, 3)[0]; Xb = dataset("C", 30, 3)[0]
    ref = reference([x.transpose(1, 2, 0) for x in Xa])
    nb = np.stack([macenko_normalize(x.transpose(1, 2, 0), ref) for x in Xb]).mean((0, 1, 2))
    assert np.abs(nb - Xa.mean((0, 2, 3))).sum() < np.abs(Xb.mean((0, 2, 3)) - Xa.mean((0, 2, 3))).sum()


def test_hed_jitter_range():
    X = dataset("A", 4, 4)[0]
    J = hed_jitter(X, np.random.default_rng(0))
    assert J.shape == X.shape and J.min() >= 0 and J.max() <= 1


def test_models_forward():
    x = torch.zeros(2, 3, 64, 64); o = torch.zeros(2, N_GENES)
    for mode in ["image", "omics", "fusion"]:
        g, m = Model(mode)(x, o)
        assert g.shape == (2, 3) and m.shape == (2,)


def test_metrics_and_omics_standardisation():
    G = np.array([0, 1, 2, 0]); M = np.array([0, 1, 1, 0])
    pg = np.eye(3)[G]; pm = M.astype(float)
    s = scores(pg, pm, G, M)
    assert s["grade_macroF1"] == 1.0 and s["MSI_AUROC"] == 1.0 and ece(pg, G) == 0.0
    O = np.random.default_rng(0).normal(3, 2, (50, 5))
    Z = standardize_omics(O)
    assert np.allclose(Z.mean(0), 0, atol=1e-5) and np.allclose(Z.std(0), 1, atol=1e-3)
