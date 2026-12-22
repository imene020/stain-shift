"""Download Camelyon17-WILDS patches from the Hugging Face hub and cache them as uint8 arrays.

WILDS splits the 5 Camelyon17 hospitals by domain:
  id_train / id_val  -> hospitals 1, 2, 3  (training hospitals)
  ood_val            -> hospital 4         (held-out hospital, used here for model selection)
  ood_test           -> hospital 5         (held-out hospital, never seen during training)

Patches are 96x96 H&E tiles labelled tumour (1) / normal (0).
We keep a balanced subsample at 64x64 so the whole study fits in memory on a CPU box.
"""
import io
import os
import sys

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from PIL import Image

REPO = "jxie/camelyon17"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "patches.npz")
SIZE = 64

FILES = {
    "train": [
        "data/id_train-00000-of-00003-da7f777dde05cdc6.parquet",
        "data/id_train-00001-of-00003-1e758f9bb82bcfa1.parquet",
        "data/id_train-00002-of-00003-c624aac83e3fe9f4.parquet",
    ],
    "id_val": ["data/id_val-00000-of-00001-2016d95c986aa53e.parquet"],
    "ood_val": ["data/ood_val-00000-of-00001-5c0c47fc6c1fd0d1.parquet"],
    "ood_test": ["data/ood_test-00000-of-00001-4e2cffbdce8ec122.parquet"],
}
N_PER_CLASS = {"train": 10000, "id_val": 3000, "ood_val": 3000, "ood_test": 6000}


def decode(buf):
    im = Image.open(io.BytesIO(buf)).convert("RGB")
    if im.size != (SIZE, SIZE):
        im = im.resize((SIZE, SIZE), Image.BILINEAR)
    return np.asarray(im, dtype=np.uint8)


def take(split):
    """Stream the parquet shards and keep a class-balanced subsample."""
    want = N_PER_CLASS[split]
    keep = {0: [], 1: []}
    for fn in FILES[split]:
        path = hf_hub_download(REPO, fn, repo_type="dataset")
        pf = pq.ParquetFile(path)
        for batch in pf.iter_batches(batch_size=512, columns=["image", "label"]):
            imgs = batch.column("image").to_pylist()
            labs = batch.column("label").to_pylist()
            for im, y in zip(imgs, labs):
                y = int(y)
                if len(keep[y]) < want:
                    keep[y].append(decode(im["bytes"]))
            if len(keep[0]) >= want and len(keep[1]) >= want:
                break
        os.remove(path)
        if len(keep[0]) >= want and len(keep[1]) >= want:
            break
    x = np.stack(keep[0] + keep[1])
    y = np.array([0] * len(keep[0]) + [1] * len(keep[1]), dtype=np.int64)
    rng = np.random.default_rng(0)
    p = rng.permutation(len(y))
    print(f"{split}: {len(y)} patches, {y.mean():.2f} tumour", flush=True)
    return x[p], y[p]


def main():
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    only = sys.argv[1:] or list(FILES)
    out = dict(np.load(OUT)) if os.path.exists(OUT) else {}
    for split in only:
        x, y = take(split)
        out[f"x_{split}"], out[f"y_{split}"] = x, y
    np.savez_compressed(OUT, **out)
    print("wrote", OUT, os.path.getsize(OUT) / 1e6, "MB")


if __name__ == "__main__":
    sys.exit(main())
