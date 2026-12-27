#!/usr/bin/env python3
"""Convert the released ImageNet-256 training statistics (.pt with mu and cov) to the npz read by analyze.py.

    python scripts/convert_imagenet_stats.py data/reference/ImageNet_256_train_stats.pt data/reference/imagenet256_train.npz

Expected sha256 of the .pt file: 08102a8edf21c95f129a5c2cacd52848a470e630edbceb8344b5b1fdf72c56ca.
"""
import hashlib
import io
import sys
from pathlib import Path

import numpy as np
import torch

src, dst = sys.argv[1], sys.argv[2]
raw = Path(src).read_bytes()
if hashlib.sha256(raw).hexdigest() != "08102a8edf21c95f129a5c2cacd52848a470e630edbceb8344b5b1fdf72c56ca":
    raise SystemExit("Unexpected ImageNet statistics hash. Use weights/download_weights.sh maskgit.")
st = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
if sorted(st) != ["cov", "mu"]:
    raise ValueError("Expected ImageNet covariance and mean")
mu, cov = st["mu"].numpy(), st["cov"].numpy()
if mu.shape != (2048,) or cov.shape != (2048, 2048) or not (np.isfinite(mu).all() and np.isfinite(cov).all()):
    raise ValueError("Invalid ImageNet reference dimensions or non-finite values")
Path(dst).parent.mkdir(parents=True, exist_ok=True)
np.savez(dst, mu=mu, sigma=cov)
print("wrote", dst)
