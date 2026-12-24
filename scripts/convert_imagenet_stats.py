#!/usr/bin/env python3
"""Convert the released ImageNet-256 training statistics (.pt with mu and cov) to the npz read by analyze.py.

    python scripts/convert_imagenet_stats.py data/reference/ImageNet_256_train_stats.pt data/reference/imagenet256_train.npz

Expected sha256 of the .pt file: 08102a8edf21c95f129a5c2cacd52848a470e630edbceb8344b5b1fdf72c56ca.
"""
import hashlib
import sys

import numpy as np
import torch

src, dst = sys.argv[1], sys.argv[2]
print("sha256", hashlib.sha256(open(src, "rb").read()).hexdigest())
st = torch.load(src, map_location="cpu", weights_only=True)
assert sorted(st) == ["cov", "mu"], sorted(st)
mu, cov = st["mu"].numpy(), st["cov"].numpy()
assert mu.shape == (2048,) and cov.shape == (2048, 2048)
np.savez(dst, mu=mu, sigma=cov)
print("wrote", dst)
