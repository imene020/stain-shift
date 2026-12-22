"""Two figures: what the hospitals look like, and what each fix does to the held-out hospital."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from run_all import grey
from stainshift.data import load
from stainshift.stain import normalize_batch, reference

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
INK = "#1f2328"
BARS = {"id_val": "#3b6ea5", "ood_val": "#d98c3f", "ood_test": "#b4495a"}
LABEL = {"id_val": "hospitals 1-3 (seen)", "ood_val": "hospital 4 (unseen)",
         "ood_test": "hospital 5 (unseen)"}


def fig_examples(d):
    ref = reference([p.astype(np.float32) / 255.0 for p in d["train"][0][:200]])
    rows = [("hospitals 1-3", d["id_val"][0]), ("hospital 4", d["ood_val"][0]),
            ("hospital 5", d["ood_test"][0])]
    cols = ["raw", "Macenko-normalised", "greyscale"]
    fig, ax = plt.subplots(3, 3, figsize=(11.5, 3.4))
    for i, (name, x) in enumerate(rows):
        strip = np.concatenate(list(x[:4]), axis=1)
        mac = normalize_batch(x[:4], ref).transpose(0, 2, 3, 1)
        gre = grey(x[:4]).transpose(0, 2, 3, 1)
        for j, im in enumerate([strip / 255.0,
                                np.concatenate(list(mac), axis=1),
                                np.concatenate(list(gre), axis=1)]):
            ax[i, j].imshow(np.clip(im, 0, 1))
            ax[i, j].set_xticks([]); ax[i, j].set_yticks([])
            if i == 0:
                ax[i, j].set_title(cols[j], fontsize=10, color=INK)
        ax[i, 0].set_ylabel(name, fontsize=10, color=INK)
    fig.suptitle("Camelyon17: the same tissue, stained and scanned in three hospitals",
                 fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(os.path.join(RES, "examples.png"), dpi=130)
    plt.close(fig)


def fig_scores(r):
    exps = list(r["experiments"])
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.6), gridspec_kw={"width_ratios": [2.1, 1]})
    w = 0.26
    xs = np.arange(len(exps))
    for k, split in enumerate(BARS):
        v = [r["experiments"][e][split]["auroc"] for e in exps]
        sd = [r["experiments"][e][split]["auroc_sd"] for e in exps]
        ax[0].bar(xs + (k - 1) * w, v, w, yerr=sd, capsize=2, color=BARS[split], label=LABEL[split])
    ax[0].axhline(0.5, color="#888", lw=1, ls="--")
    ax[0].text(len(exps) - 0.45, 0.515, "chance", fontsize=8, color="#888", ha="right")
    ax[0].set_xticks(xs); ax[0].set_xticklabels(exps, rotation=30, ha="right", fontsize=9)
    ax[0].set_ylabel("AUROC, tumour vs normal"); ax[0].set_ylim(0.3, 1.02)
    ax[0].legend(frameon=False, fontsize=9, loc="lower left")
    ax[0].set_title("Every colour fix helps one hospital and hurts the other", fontsize=11, color=INK)

    ks = sorted(r["few_label"], key=int)
    v = [r["few_label"][k]["auroc"] for k in ks]
    sd = [r["few_label"][k]["auroc_sd"] for k in ks]
    ax[1].errorbar(range(len(ks)), v, yerr=sd, marker="o", color="#b4495a", capsize=3)
    ax[1].set_xticks(range(len(ks))); ax[1].set_xticklabels(ks)
    ax[1].set_xlabel("labelled patches from hospital 5")
    ax[1].set_ylabel("AUROC on hospital 5"); ax[1].set_ylim(0.6, 1.02)
    ax[1].set_title("A few labels beat every fix", fontsize=11, color=INK)
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(RES, "scores.png"), dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    d = load()
    fig_examples(d)
    fig_scores(json.load(open(os.path.join(RES, "results.json"))))
    print("wrote examples.png and scores.png")
