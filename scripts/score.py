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
from maskcommit.eval.inception import InceptionFeat  # noqa: E402
from maskcommit.eval.clip_score import ClipScorer  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--experiment", required=True, type=Path)
    ap.add_argument("--cell", required=True)
    ap.add_argument("--images", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch", type=int, default=32)
    a = ap.parse_args()
    exp = json.loads(a.experiment.read_text())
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
    parts = sorted(out.parent.glob(f"{a.cell}.*-*.npz"), key=lambda f: int(f.name.split(".")[-2].split("-")[0]))
    inline = None
    if parts:
        inline = np.concatenate([np.load(f)["inception"] for f in parts]).astype(np.float32)
        if len(inline) != len(files):
            raise SystemExit(f"inline features cover {len(inline)} of {len(files)} images")
    inc = None if inline is not None else InceptionFeat(a.device)
    scorers = {m: ClipScorer(m, a.device) for m in exp.get("alignment", [])}
    feats, scores = [], {m: [] for m in scorers}
    for s in range(0, len(files), a.batch):
        chunk = files[s:s + a.batch]
        arrs = [np.asarray(Image.open(f).convert("RGB")) for f in chunk]
        if inc is not None:
            feats.append(inc.from_uint8(arrs).astype(np.float32))
        prompts = [rows[int(f.stem.split("_")[0])]["prompt"] for f in chunk]
        pils = [Image.fromarray(x) for x in arrs]
        for m, sc in scorers.items():
            scores[m].append(sc(pils, prompts))
    unit = np.repeat(np.arange(len(rows)) // int(exp.get("rows_per_unit", 1)), k)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, inception=inline if inline is not None else np.concatenate(feats), unit=unit,
             names=np.array([f.name for f in files]),
             **{m: np.concatenate(v) for m, v in scores.items()})
    print(f"{len(files)} images -> {out}")


if __name__ == "__main__":
    main()
