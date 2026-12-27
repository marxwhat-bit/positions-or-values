#!/usr/bin/env python3
"""Collect the per-batch MaskGIT features of one cell into the file read by analyze.py.

    python scripts/collect_maskgit.py --experiment configs/<experiment>.json --cell <cell>

Every image is one resampling unit (a class-replicate pair) and units are resampled within
their class (``stratum``), as in the paper.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.generate import check_maskgit_layout, load_maskgit_batch, save_npz  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--experiment", required=True, type=Path)
ap.add_argument("--cell", required=True)
a = ap.parse_args()
exp = json.loads(a.experiment.read_text())
if a.cell not in exp["cells"] or exp["model"] != "maskgit":
    ap.error("choose a MaskGIT experiment and one of its cells")
p = check_maskgit_layout(json.loads((ROOT / exp["panel"]).read_text()))
src = ROOT / "outputs" / a.experiment.stem / a.cell
bs = p["batch_size"]
feats = np.empty((p["images"], 2048), dtype=np.float32)
for b in range(p["batches"]):
    feats[b * bs:(b + 1) * bs] = load_maskgit_batch(src / f"batch{b:05d}.npz", p, b)
ids = np.arange(p["images"])
out = ROOT / "outputs" / a.experiment.stem / "features" / f"{a.cell}.npz"
save_npz(out, inception=feats, unit=ids, stratum=ids // p["images_per_class"])
print(f"{p['images']} features -> {out}")
