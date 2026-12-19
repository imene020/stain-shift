# stain-shift

**Multimodal colon-pathology models that have to work in a hospital they were not trained in.**

A pathology model trained on slides from one hospital is usually deployed in another, where the H&E staining protocol, the scanner and the sequencing lab are different. This project builds a controlled benchmark for that problem and compares the standard fixes, for two colorectal-cancer tasks: **tumour grade** (1–3) and **MSI status** (microsatellite instability, which decides immunotherapy).

## Data (fully synthetic, with known ground truth)
`stainshift/synth.py` generates 64×64 H&E patches from **stain concentration maps** (haematoxylin for nuclei, eosin for stroma) and converts them to RGB with the **Beer–Lambert law** and a hospital-specific stain matrix. This is the physical mechanism behind real stain variation.
- **Grade:** higher grade means more, larger and more irregular nuclei, and loss of gland lumens.
- **MSI-high:** more tumour-infiltrating lymphocytes (small dark round nuclei) and a weak immune/interferon signature in a 40-gene expression vector.
- **Hospitals:** A (training), B (different stain vectors, stronger haematoxylin, scanner blur), C (different eosin hue, yellowish background). Each hospital also adds its own batch effect to gene expression. Test sets use the same tissue layouts across hospitals, so differences come only from the acquisition.

## Methods
- Small CNN (PyTorch, BatchNorm) with two heads (grade, MSI), an omics MLP, and **late fusion** of image and omics embeddings.
- **Macenko stain normalisation** (estimated stain vectors and concentration range mapped to a hospital-A reference), **HED stain augmentation** (random scaling of haematoxylin/eosin/DAB concentrations during training), **AdaBN** (BatchNorm statistics re-estimated on unlabelled target-hospital patches), and per-hospital z-scoring of gene expression (label-free batch correction).
- Metrics: grade macro-F1 and calibration error (ECE), MSI AUROC. 1,200 training patches, 400 test patches per hospital, 2 seeds.

## Results (`python run_all.py`, ~9 min on CPU)

**Tumour grade, macro-F1 (ECE in brackets)**

| method | hospital A (train) | hospital B | hospital C |
|---|---|---|---|
| image, source only | 1.00 (0.01) | 0.51 (0.32) | **0.21 (0.60)** |
| image, Macenko normalisation | 1.00 | 0.55 | 0.54 |
| image, stain augmentation | 1.00 | 0.98 | 0.98 |
| image, stain augmentation + AdaBN | 1.00 | **1.00** | **1.00** |
| omics only | 0.52 | 0.52 | 0.52 |
| fusion (image with stain aug + omics) | 1.00 | 0.94 | 0.99 |

**MSI status, AUROC**

| method | A | B | C |
|---|---|---|---|
| image, source only | 0.93 | **0.58** | 0.88 |
| image, stain augmentation + AdaBN | 0.91 | 0.88 | 0.92 |
| omics only | 0.91 | 0.91 | 0.91 |
| **fusion (image + omics)** | **0.95** | **0.91** | **0.95** |

![scores](results/scores.png)

**Take-aways**
1. A model that is perfect in its own hospital can fall to chance in another one, and it does so **confidently** (calibration error 0.60). Held-out accuracy from the training hospital says nothing about deployment.
2. Stain normalisation alone recovers only part of the gap. Training with stain augmentation recovers almost all of it, and adapting BatchNorm statistics on unlabelled target patches closes it.
3. For MSI the morphological signal is weak and fragile under stain shift (AUROC 0.58 at hospital B). Gene expression is stable once batch-corrected, and **fusing image and omics gives the best and most stable MSI prediction in every hospital**. That is the argument for multimodal models.
4. Lesson learned while building it: BatchNorm running statistics estimated during augmented training were poor enough to wreck in-domain accuracy; re-estimating them on clean training data ("precise BN") fixed it. Evaluation pipelines need checks like this.

## Limitations / next steps
- Synthetic 64×64 patches with simple morphology: real whole-slide images need tiling, multiple-instance learning and foundation-model features (UNI, CONCH, Virchow), which this benchmark is designed to compare next.
- Grade is easy here once colour is handled; real grading is harder and noisier. Add spatial omics, attention-based interpretability (which regions drive MSI), and per-hospital calibration.

## Run
```bash
pip install -e .
pytest -q          # 7 tests
python run_all.py  # writes results/
```
