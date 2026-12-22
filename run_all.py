"""Does a tumour classifier survive a change of hospital? Camelyon17-WILDS.

Train on hospitals 1-3 (WILDS id_train), test on the same hospitals (id_val) and on two
hospitals never seen in training: hospital 4 (ood_val) and hospital 5 (ood_test).

Usage:
  python run_all.py data                 cache the dataset summary
  python run_all.py <config> <seed>      train one configuration with one seed
  python run_all.py few_label <seed>     how many labelled target patches close the gap
  python run_all.py collect              average the seeds into results.json

Configurations: source_only, macenko, stain_aug, greyscale.
Each is also evaluated with AdaBN (BatchNorm statistics re-fitted on unlabelled target patches).
"""
import json
import os
import sys
import time

import numpy as np

from stainshift.data import colour_stats, load, subsample, to_float
from stainshift.model import adapt_bn
from stainshift.stain import normalize_batch, reference
from stainshift.train import evaluate, train

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(HERE, "results", "runs")
OUT = os.path.join(HERE, "results", "results.json")

N_TRAIN = 12000
EPOCHS = 4
SEEDS = (0, 1)
TARGET = "ood_test"          # hospital 5: the hospital we must work on but never trained on
N_ADAPT = 4000               # unlabelled / fine-tuning pool from the target hospital
CONFIGS = ("source_only", "macenko", "stain_aug", "greyscale")


def grey(x):
    """uint8 (N,H,W,3) -> float32 (N,3,H,W) with the colour removed (luminance in all 3 channels)."""
    f = to_float(x)
    g = (0.299 * f[:, 0] + 0.587 * f[:, 1] + 0.114 * f[:, 2])[:, None]
    return np.repeat(g, 3, axis=1)


def make_prep(name, xtr):
    """Preprocessing for a configuration. The Macenko reference uses training hospitals only."""
    if name == "macenko":
        ref = reference([p.astype(np.float32) / 255.0 for p in xtr[:200]])
        return lambda b: normalize_batch(b, ref)
    if name == "greyscale":
        return grey
    return None


def eval_all(model, d, prep=None, adapt=False):
    """Evaluate on the three held-out splits; with adapt=True re-fit BN on each target hospital."""
    out = {}
    for split in ("id_val", "ood_val", TARGET):
        x, y = d[split]
        m = adapt_bn(model, x[:N_ADAPT]) if adapt else model
        out[split] = evaluate(m, x, y, prep=prep)
    return out


def run_config(name, seed):
    t0 = time.time()
    d = load()
    xtr, ytr = d["train"]
    prep = make_prep(name, xtr)
    xs, ys = subsample(xtr, ytr, N_TRAIN, seed=seed)
    m = train(xs, ys, epochs=EPOCHS, seed=seed, prep=prep, stain_aug=(name == "stain_aug"),
              log=f"{name}/{seed}")
    out = {name: eval_all(m, d, prep=prep), name + "+adabn": eval_all(m, d, prep=prep, adapt=True)}
    save(f"{name}_{seed}", out)
    import torch
    torch.save(m.state_dict(), os.path.join(RUNS, f"{name}_{seed}.pt"))
    print(json.dumps(out, indent=1), f"{time.time() - t0:.0f}s", flush=True)


def run_few_label(seed):
    """Start from the stain-augmented model + AdaBN, then add k labelled patches from hospital 5."""
    import torch

    from stainshift.model import PatchNet
    t0 = time.time()
    d = load()
    xt, yt = d[TARGET]
    base = PatchNet()
    base.load_state_dict(torch.load(os.path.join(RUNS, f"stain_aug_{seed}.pt")))
    out = {}
    for k in (0, 10, 50, 200, 1000):
        m = adapt_bn(base, xt[:N_ADAPT])
        if k:
            xk, yk = subsample(xt[:N_ADAPT], yt[:N_ADAPT], k, seed=seed)
            m = train(xk, yk, epochs=12, bs=min(32, k), lr=5e-4, seed=seed, model=m)
        out[str(k)] = evaluate(m, xt[N_ADAPT:], yt[N_ADAPT:])
        print(k, out[str(k)], flush=True)
    save(f"few_label_{seed}", {"few_label": out})
    print(f"{time.time() - t0:.0f}s", flush=True)


def save(tag, obj):
    os.makedirs(RUNS, exist_ok=True)
    json.dump(obj, open(os.path.join(RUNS, tag + ".json"), "w"), indent=1)


def mean_runs(runs):
    """Average a list of {split: {metric: value}}, keeping the spread across seeds."""
    out = {}
    for split in runs[0]:
        out[split] = {}
        for k in runs[0][split]:
            v = [r[split][k] for r in runs]
            out[split][k] = round(float(np.mean(v)), 4)
            out[split][k + "_sd"] = round(float(np.std(v)), 4)
    return out


def collect():
    d = load()
    res = {"data": {s: {"n": int(len(y)), "tumour_rate": round(float(y.mean()), 3),
                        "mean_rgb": [round(float(c), 3) for c in colour_stats(x)],
                        "hospitals": {"train": "1-3", "id_val": "1-3", "ood_val": "4",
                                      "ood_test": "5"}[s]}
                    for s, (x, y) in d.items()},
           "setup": {"n_train": N_TRAIN, "epochs": EPOCHS, "seeds": list(SEEDS),
                     "patch_px": int(d["train"][0].shape[1]), "target": TARGET,
                     "n_adapt": N_ADAPT},
           "experiments": {}, "few_label": {}}
    for name in CONFIGS:
        for key in (name, name + "+adabn"):
            runs = []
            for s in SEEDS:
                p = os.path.join(RUNS, f"{name}_{s}.json")
                if os.path.exists(p):
                    runs.append(json.load(open(p))[key])
            if runs:
                res["experiments"][key] = mean_runs(runs)
    fl = [json.load(open(os.path.join(RUNS, f"few_label_{s}.json")))["few_label"]
          for s in SEEDS if os.path.exists(os.path.join(RUNS, f"few_label_{s}.json"))]
    if fl:
        res["few_label"] = mean_runs(fl)
    json.dump(res, open(OUT, "w"), indent=1)
    print(json.dumps(res, indent=1), flush=True)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "collect":
        collect()
    elif cmd == "few_label":
        run_few_label(int(sys.argv[2]))
    else:
        run_config(cmd, int(sys.argv[2]))
