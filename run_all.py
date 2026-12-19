"""Train on hospital A, test on hospitals B and C (different stains, scanners, sequencing batch).
Compares stain normalisation, stain augmentation, AdaBN and image+omics fusion. 2 seeds.
Writes results/results.json, results/scores.png, results/examples.png."""
import json, os, time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from stainshift.synth import dataset
from stainshift.train import train, predict, scores, standardize_omics, adabn
from stainshift.stain import reference, macenko_normalize

SEEDS = [0, 1]
CENTRES = ["A", "B", "C"]
METHODS = ["image: source only", "image: Macenko normalisation", "image: stain augmentation",
           "image: stain aug + AdaBN", "omics only", "fusion: image (stain aug) + omics"]


def norm_all(X, ref):
    return np.stack([macenko_normalize(x.transpose(1, 2, 0), ref).transpose(2, 0, 1) for x in X])


def main():
    os.makedirs("results", exist_ok=True); t0 = time.time()
    raw = {c: {m: [] for m in METHODS} for c in CENTRES}
    for s in SEEDS:
        X, O, G, M = dataset("A", 1200, 10 + s); Os = standardize_omics(O)
        ref = reference([x.transpose(1, 2, 0) for x in X[:60]])
        Xn = norm_all(X, ref)
        models = {
            "image: source only": train(X, Os, G, M, "image", epochs=15, seed=s),
            "image: Macenko normalisation": train(Xn, Os, G, M, "image", epochs=15, seed=s),
            "image: stain augmentation": train(X, Os, G, M, "image", aug=True, epochs=15, seed=s),
            "omics only": train(X, Os, G, M, "omics", epochs=15, seed=s),
            "fusion: image (stain aug) + omics": train(X, Os, G, M, "fusion", aug=True, epochs=15, seed=s)}
        print("seed", s, "trained", round(time.time() - t0), "s")
        for c in CENTRES:
            Xt, Ot, Gt, Mt = dataset(c, 400, 500 + s); Ots = standardize_omics(Ot)
            preds = {m: predict(models[m], Xt, Ots) for m in ["image: source only", "image: stain augmentation", "omics only",
                                                             "fusion: image (stain aug) + omics"]}
            preds["image: Macenko normalisation"] = predict(models["image: Macenko normalisation"], norm_all(Xt, ref), Ots)
            preds["image: stain aug + AdaBN"] = predict(adabn(models["image: stain augmentation"], Xt, Ots), Xt, Ots)
            for m, (pg, pm) in preds.items():
                raw[c][m].append(scores(pg, pm, Gt, Mt))
    summ = {c: {m: {k: round(float(np.mean([r[k] for r in v])), 3) for k in v[0]} for m, v in raw[c].items()} for c in CENTRES}
    json.dump({"seeds": SEEDS, "train_patches": 1200, "test_patches_per_centre": 400, "results": summ,
               "runtime_s": round(time.time() - t0)}, open("results/results.json", "w"), indent=2)
    for c in CENTRES:
        print(c); [print("  ", m, summ[c][m]) for m in METHODS]

    fig, axs = plt.subplots(1, 2, figsize=(12, 4))
    cols = {"A": "#7f8c8d", "B": "#2471a3", "C": "#c0392b"}; x = np.arange(len(METHODS)); w = 0.27
    for ax, key, title in [(axs[0], "grade_macroF1", "tumour grade (macro-F1)"), (axs[1], "MSI_AUROC", "MSI status (AUROC)")]:
        for k, c in enumerate(CENTRES):
            ax.bar(x + (k - 1) * w, [summ[c][m][key] for m in METHODS], w, color=cols[c], label=f"hospital {c}" + (" (train)" if c == "A" else ""))
        ax.set_xticks(x, [m.replace(": ", ":\n") for m in METHODS], fontsize=7); ax.set_title(title); ax.set_ylim(0, 1.05)
    axs[0].legend(fontsize=8); fig.tight_layout(); fig.savefig("results/scores.png", dpi=150)

    fig, ax = plt.subplots(2, 3, figsize=(7, 5))
    X, *_ = dataset("A", 60, 10); ref = reference([x.transpose(1, 2, 0) for x in X])
    for j, c in enumerate(CENTRES):
        Xt, *_ = dataset(c, 1, 7)
        ax[0, j].imshow(Xt[0].transpose(1, 2, 0)); ax[0, j].set_title(f"hospital {c}", fontsize=8)
        ax[1, j].imshow(macenko_normalize(Xt[0].transpose(1, 2, 0), ref)); ax[1, j].set_title("Macenko-normalised", fontsize=8)
        ax[0, j].axis("off"); ax[1, j].axis("off")
    fig.tight_layout(); fig.savefig("results/examples.png", dpi=110)


if __name__ == "__main__":
    main()
