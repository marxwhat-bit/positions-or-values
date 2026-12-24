#!/usr/bin/env python3
"""Collect the per-batch MaskGIT features of one cell into the file read by analyze.py.

    python scripts/collect_maskgit.py --experiment configs/<experiment>.json --cell <cell>

Every image is one resampling unit (a class-replicate pair) and units are resampled within
their class (``stratum``), as in the paper.
"""
import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

ap = argparse.ArgumentParser()
ap.add_argument("--experiment", required=True, type=Path)
ap.add_argument("--cell", required=True)
a = ap.parse_args()
exp = json.loads(a.experiment.read_text())
lay = json.loads((ROOT / exp["panel"]).read_text())["layout"]
src = ROOT / "outputs" / a.experiment.stem / a.cell
bs, n = lay["batch_size"], lay["images"]
feats = np.empty((n, 2048), dtype=np.float32)
for b in range(lay["batches"]):
    with np.load(src / f"batch{b:05d}.npz") as z:
        ids = z["ids"]
        assert np.array_equal(ids, np.arange(b * bs, (b + 1) * bs)), b
        feats[ids] = z["features"]
ids = np.arange(n)
out = ROOT / "outputs" / a.experiment.stem / "features" / f"{a.cell}.npz"
out.parent.mkdir(parents=True, exist_ok=True)
np.savez(out, inception=feats, unit=ids, stratum=ids // lay["images_per_class"])
print(f"{n} features -> {out}")
