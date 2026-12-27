#!/usr/bin/env python3
"""Inception features and CLIP scores for one generated cell (a folder of PNGs).

    python scripts/score.py --experiment configs/<experiment>.json --cell <cell> \
        [--images outputs/<experiment>/<cell>] [--out outputs/<experiment>/features/<cell>.npz] [--device cuda]

Images are named ``<row>_<j>.png`` (row: panel row index, j: image index within the row) by
scripts/generate.py. The output npz holds ``inception`` (rows x 2048, float32), one array per
alignment metric of the experiment, ``unit`` (the row index of every image; images of a row
are contiguous; with ``rows_per_unit`` in the experiment, consecutive rows form one unit, e.g. the
replicates of one prompt) and the image names. Class-conditional experiments are scored inside
generate.py (features from the decoded float images, as in the paper) and do not use this script.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.generate import amused_shards, checked_range, save_npz  # noqa: E402
from maskcommit.eval.inception import InceptionFeat  # noqa: E402
from maskcommit.eval.clip_score import ClipScorer  # noqa: E402


def inline_features(folder, cell, n, k, rows=None):
    """Check that aMUSEd shards tile the panel once in its original order."""
    cursor = 0
    arrays = []
    for lo, hi, path in sorted(amused_shards(folder, cell)):
        if lo != cursor or not lo < hi <= n:
            raise ValueError(f"gap or overlap in aMUSEd features at {path}")
        checked_range(f"{lo}:{hi}", n, rows)
        with np.load(path, allow_pickle=False) as z:
            if not np.array_equal(z["unit"], np.repeat(np.arange(lo, hi), k)):
                raise ValueError(f"unexpected aMUSEd unit IDs in {path}")
            x = z["inception"]
            if x.shape != ((hi - lo) * k, 2048) or not np.isfinite(x).all():
                raise ValueError(f"invalid aMUSEd features in {path}")
            arrays.append(x.astype(np.float32))
        cursor = hi
    if cursor != n:
        raise ValueError(f"aMUSEd needs inline features for {n} rows, found {cursor}")
    return np.concatenate(arrays)


def scoring_order(rows, k, amused):
    """The original aMUSEd CLIP batches used one seed per batch of 20 prompts."""
    order = np.arange(len(rows) * k)
    if amused:
        return order.reshape(len(rows), k).T.ravel()
    return order


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--experiment", required=True, type=Path)
    ap.add_argument("--cell", required=True)
    ap.add_argument("--images", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch", type=int, help="override the per-study scoring batch size")
    a = ap.parse_args()
    exp = json.loads(a.experiment.read_text())
    if a.cell not in exp["cells"] or exp["model"] == "maskgit":
        ap.error("choose a text-to-image experiment and one of its cells")
    amused = exp["model"] == "amused"
    if a.batch is None:
        a.batch = exp.get("score_batch", 20 if amused else 32)
    if a.batch < 1:
        ap.error("batch size must be positive")
    name = a.experiment.stem
    images = a.images or ROOT / "outputs" / name / a.cell
    out = a.out or ROOT / "outputs" / name / "features" / f"{a.cell}.npz"
    panel = json.loads((ROOT / exp["panel"]).read_text())
    rows = panel["rows"]
    k = int(exp.get("images_per_row", 1))
    files = [images / f"{i:06d}_{j}.png" for i in range(len(rows)) for j in range(k)]
    missing = [f for f in files if not f.exists()]
    if missing:
        raise SystemExit(f"{len(missing)} images missing, first: {missing[0]}")
    # aMUSEd: Inception features were computed by generate.py from the decoded float images.
    inline = None
    if amused:
        inline = inline_features(images.parent / "features", a.cell, len(rows), k, rows)
    inc = None if inline is not None else InceptionFeat(a.device)
    scorers = {m: ClipScorer(m, a.device, half=inline is not None) for m in exp.get("alignment", [])}
    feats, scores = [], {m: [] for m in scorers}
    order = scoring_order(rows, k, inline is not None)
    for s in range(0, len(files), a.batch):
        chunk = [files[i] for i in order[s:s + a.batch]]
        arrs = [np.asarray(Image.open(f).convert("RGB")) for f in chunk]
        if inc is not None:
            feats.append(inc.from_uint8(arrs).astype(np.float32))
        prompts = [rows[int(f.stem.split("_")[0])]["prompt"] for f in chunk]
        pils = [Image.fromarray(x) for x in arrs]
        for m, sc in scorers.items():
            scores[m].append(sc(pils, prompts))
    unit = np.repeat(np.arange(len(rows)) // int(exp.get("rows_per_unit", 1)), k)
    features = inline if inline is not None else np.concatenate(feats)
    if features.shape != (len(files), 2048) or not np.isfinite(features).all():
        raise ValueError("invalid Inception features")
    # Restore prompt-major order so replicate-level CLIP scores and Inception rows stay paired.
    metrics = {}
    for m, parts in scores.items():
        values = np.concatenate(parts)
        if values.shape != (len(files),) or not np.isfinite(values).all():
            raise ValueError(f"invalid {m} scores")
        metrics[m] = values[np.argsort(order)]
    save_npz(out, inception=features, unit=unit, names=np.array([f.name for f in files]), **metrics)
    print(f"{len(files)} images -> {out}")


if __name__ == "__main__":
    main()
