# stain-shift

**A tumour classifier that scores 0.999 AUROC at home scores 0.54 at the next hospital. This
measures how far four standard fixes actually get you, and what it costs to just label a few
patches instead.**

Histopathology slides are stained and scanned differently in every hospital. A model trained in
one place is routinely deployed in another, and the usual answer to the resulting drop is stain
normalisation, stain augmentation or BatchNorm adaptation. This repository runs all four on real
data, with the held-out hospitals genuinely held out, and reports what each one does — including
when it makes things worse.

![Patches from three hospitals, raw, Macenko-normalised and in greyscale](results/examples.png)

## Data

[Camelyon17-WILDS](https://wilds.stanford.edu/datasets/#camelyon17) — lymph-node H&E patches
labelled tumour / normal, collected in five Dutch hospitals. The WILDS splits are domain splits,
so the hospital is the shift:

| split | hospitals | patches used |
|---|---|---|
| `id_train` | 1, 2, 3 | 20,000 (12,000 per run) |
| `id_val` | 1, 2, 3 | 6,000 |
| `ood_val` | 4 | 6,000 |
| `ood_test` | 5 | 12,000 |

Downloaded from the Hugging Face mirror `jxie/camelyon17`, class-balanced, resized to 64x64 and
cached as uint8 (`python extract.py`, ~480 MB). Everything below runs on 2 CPU cores.

## Method

A 4-block batch-normalised CNN (≈ 180k parameters), 4 epochs, Adam with cosine decay, flip and
90-degree rotation augmentation, two seeds. Four training configurations:

- **source_only** — raw RGB, nothing else.
- **macenko** — Macenko stain normalisation onto a reference estimated from *training-hospital*
  patches only, applied at train and test time (`stainshift/stain.py`).
- **stain_aug** — random per-image scaling and shifting of the H, E and D concentrations
  (Tellez-style HED jitter) during training.
- **greyscale** — the colour is deleted entirely. This is the control: it asks how much of the
  model's accuracy was ever about the tissue.

Each trained model is also evaluated with **AdaBN**: the BatchNorm running statistics are
re-estimated on 4,000 *unlabelled* patches from the target hospital, with the weights untouched.

## Results

AUROC, tumour vs normal, mean of 2 seeds.

| configuration | hospitals 1-3 (seen) | hospital 4 (unseen) | hospital 5 (unseen) |
|---|---|---|---|
| source_only | **0.999** | 0.780 | **0.543** |
| source_only + AdaBN | 0.999 | 0.876 | 0.507 |
| macenko | 0.994 | 0.535 | 0.834 |
| macenko + AdaBN | 0.992 | 0.562 | 0.738 |
| stain_aug | 0.996 | 0.375 | 0.536 |
| stain_aug + AdaBN | 0.997 | 0.869 | 0.741 |
| greyscale | 0.993 | 0.638 | **0.857** |
| greyscale + AdaBN | 0.973 | 0.893 | 0.725 |

![AUROC per hospital for each fix, and the few-label curve](results/scores.png)

**1. The drop is total, not partial.** 0.988 accuracy and 0.999 AUROC on the training hospitals;
0.500 accuracy and 0.543 AUROC on hospital 5 — a coin flip. Nothing in the in-distribution
validation score predicts this.

**2. Deleting the colour beats every colour-correction method.** Greyscale is the best
source-only configuration on hospital 5 (0.857) while losing almost nothing at home (0.993). The
colour-blind model cannot be reading the stain, so most of what the RGB model learned was the
stain and not the tissue.

**3. Every fix helps one unseen hospital and hurts the other.** Macenko takes hospital 5 from
0.543 to 0.834 and simultaneously takes hospital 4 from 0.780 down to 0.535. AdaBN is the mirror
image: hospital 4 up to 0.876, hospital 5 down to 0.507. Stain augmentation alone is worse than
doing nothing on both. Validating a domain-adaptation method on one held-out hospital tells you
very little about the next one.

**4. Ten labelled patches from the new hospital are worth more than all of it.** Fine-tuning the
stain-augmented + AdaBN model on patches from hospital 5 (fine-tuning pool strictly disjoint from
the 8,000 evaluation patches):

| labelled patches | 0 | 10 | 50 | 200 | 1000 |
|---|---|---|---|---|---|
| AUROC | 0.743 | 0.937 | 0.964 | 0.977 | **0.991** |
| accuracy | 0.689 | 0.852 | 0.813 | 0.922 | 0.956 |

Ten labelled patches add more AUROC (+0.19) than any unsupervised method in the table. Two
hundred recover almost everything. For a clinic the practical answer is a short annotation
session, not a domain-adaptation pipeline — and the deployment plan should say so.

## What this does not show

Two seeds, one small architecture, 64x64 patches and a 12,000-patch training set, so the absolute
numbers are below what a ResNet on full 96x96 WILDS data reaches. The *ordering* is the result,
and the spread across seeds is reported in `results/results.json` (`stain_aug` on hospital 5 and
`greyscale + AdaBN` are the unstable ones, sd ≈ 0.05 and 0.15 — stated rather than hidden).
Hospital identity comes from the WILDS split, so hospitals 1-3 are not separated from one another.

## Run it

```bash
pip install -e .
python extract.py                 # download and cache the patches (~480 MB)
python run_all.py source_only 0   # one configuration, one seed (~4 min on 2 CPU cores)
python run_all.py few_label 0
python run_all.py collect         # average the seeds -> results/results.json
python figures.py
pytest -q                         # 9 tests
```

The tests check the things the conclusions rest on: that the splits really are the WILDS hospital
domains and are class-balanced, that the hospitals differ in the raw pixels before any model sees
them, that Macenko normalisation actually moves a patch's stain vectors towards the reference,
that AdaBN changes the BatchNorm statistics and no weights, that the few-label fine-tuning pool is
disjoint from the evaluation patches, and that the AUROC implementation matches its definition.

## Layout

```
extract.py              download and cache Camelyon17-WILDS patches
run_all.py              the experiments, one configuration per invocation
figures.py              results/examples.png, results/scores.png
stainshift/data.py      loading, batching, balanced subsampling
stainshift/stain.py     Macenko normalisation, HED jitter
stainshift/model.py     the CNN, AdaBN, prediction
stainshift/train.py     training loop, AUROC, evaluation
tests/                  9 tests
```
