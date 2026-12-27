#!/usr/bin/env python3
"""Build the COCO-30k reference features used for every text-to-image FID in the paper.

Source: the Hugging Face dataset ``sayakpaul/coco-30-val-2014`` (30,000 COCO val2014 images).
Each image is converted to RGB, resized with PIL bicubic so that the shorter side is 256 px,
centre-cropped to 256 x 256, mapped to [-1, 1], and passed through the Inception extractor
(``maskcommit.eval.inception``). Features are stored as float16, in dataset order.

    python scripts/build_coco_reference.py --out data/reference/coco30k_inception.npz

Check the float16 feature bytes rather than the archive, whose metadata may differ.
Bit-identical features can depend on the GPU family and library versions.
"""
from __future__ import annotations

import argparse
import io
import hashlib
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from maskcommit.eval.inception import InceptionFeat  # noqa: E402

REPO = "sayakpaul/coco-30-val-2014"
REVISION = "abdde3200f533ddae5bed2438057f1f7ea2d5131"
FEATURE_SHA256 = "871e760c0d7512fba3d8e0c66fcf5539417ca9cba9e6b0875556a5fc10a9a614"


def parquet_files(revision=None):
    from huggingface_hub import snapshot_download
    p = snapshot_download(repo_id=REPO, repo_type="dataset", revision=revision)
    files = sorted(os.path.join(r, f) for r, _, names in os.walk(p) for f in names if f.endswith(".parquet"))
    if not files:
        raise SystemExit(f"no parquet files under {p}")
    return files


def crop256(raw: bytes) -> torch.Tensor:
    from PIL import Image
    pil = Image.open(io.BytesIO(raw)).convert("RGB")
    w, h = pil.size
    s = 256 / min(w, h)
    pil = pil.resize((max(round(w * s), 256), max(round(h * s), 256)), Image.BICUBIC)
    w, h = pil.size
    left, top = (w - 256) // 2, (h - 256) // 2
    pil = pil.crop((left, top, left + 256, top + 256))
    arr = np.asarray(pil, dtype=np.float32) / 127.5 - 1.0
    return torch.from_numpy(arr).permute(2, 0, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/reference/coco30k_inception.npz")
    ap.add_argument("--n-ref", type=int, default=30000)
    ap.add_argument("--revision", default=REVISION, help="dataset revision (default: paper)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch", type=int, default=100)
    a = ap.parse_args()
    import pyarrow.parquet as pq

    inc = InceptionFeat(a.device)
    feats, buf, n, t0 = [], [], 0, time.time()

    def flush():
        nonlocal buf
        if buf:
            feats.append(inc.from_tensor(torch.stack(buf).to(a.device), convention="reference").astype(np.float16))
            buf = []

    for f in parquet_files(a.revision):
        cols = pq.ParquetFile(f).schema_arrow.names
        img_col = next(c for c in cols if c in ("image", "img"))
        for batch in pq.ParquetFile(f).iter_batches(batch_size=256, columns=[img_col]):
            for im in batch.column(img_col).to_pylist():
                if n >= a.n_ref:
                    break
                buf.append(crop256(im["bytes"] if isinstance(im, dict) else im))
                n += 1
                if len(buf) >= a.batch:
                    flush()
            if n >= a.n_ref:
                break
        if n >= a.n_ref:
            break
    flush()
    if n != a.n_ref or n < 2:
        raise ValueError(f"expected {a.n_ref} reference images, found {n}")
    F = np.concatenate(feats)
    if F.shape != (n, 2048) or not np.isfinite(F).all():
        raise ValueError("invalid reference features")
    digest = hashlib.sha256(F.tobytes()).hexdigest()
    print("feature bytes sha256", digest)
    if n == 30000 and digest != FEATURE_SHA256:
        print("WARNING: these features differ from the paper's COCO reference", file=sys.stderr)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, feats=F, n=np.array([len(F)]))
    print(f"{F.shape[0]} reference features -> {a.out} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
