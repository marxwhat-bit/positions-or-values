#!/usr/bin/env python3
"""Generate the images of one cell of an experiment.

    python scripts/generate.py --experiment configs/<experiment>.json --cell <cell> [--rows START:STOP] \
        [--device cuda] [--png-limit N]

Text-to-image models write ``outputs/<experiment>/<cell>/<row>_<j>.png`` (row: panel row, j: image
index within the row); score them with scripts/score.py. aMUSEd additionally writes Inception features
computed from the decoded float images (``outputs/<experiment>/features/<cell>.<start>-<stop>.npz``),
which is how the paper scored aMUSEd. Class-conditional MaskGIT writes Inception features per batch
(``outputs/<experiment>/<cell>/batch<b>.npz``), computed from the decoded float images as in the paper;
``--png-limit`` saves the first N images as PNG for inspection. Existing outputs are skipped, so an
interrupted run can be restarted with the same command. ``--rows`` restricts text-to-image runs to a
contiguous range of panel rows (it must start and end at batch boundaries for bit-identical images).
"""
from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def save_png(arr: np.ndarray, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.png")
    Image.fromarray(arr).save(tmp)
    tmp.replace(path)


def attach_batch_seeds(rows, panel, cell):
    """aMUSEd: copy the batch seeds of the cell's seed stream (and block) onto each row."""
    by_start = {int(e["batch_start"]): e for e in panel["batch_seeds"]}
    stream, block = cell["seed_stream"], cell.get("seed_block")
    out = []
    for r in rows:
        e = by_start[int(r["batch_start"])]
        seeds = e[stream] if block is None else e[stream][int(block)]
        out.append(dict(r, seeds=seeds, value_seeds=e.get("value_seed")))
    return out


def run_maskgit(mod, exp, cell, out, device, png_limit):
    import torch
    from maskcommit.eval.inception import InceptionFeat
    panel = json.loads((ROOT / exp["panel"]).read_text())
    lay, seeds = panel["layout"], panel["batch_seeds"]
    model = mod.load(device)
    inc = InceptionFeat(device)
    n_batches = lay["batches"]
    for b in range(n_batches):
        f = out / f"batch{b:05d}.npz"
        if f.exists():
            continue
        images, ids = mod.generate(model, cell, b, seeds[b], batch_size=lay["batch_size"],
                                   per_class=lay["images_per_class"], device=device)
        feats = inc.from_tensor(images, convention="maskgit")
        f.parent.mkdir(parents=True, exist_ok=True)
        np.savez(f, ids=ids, labels=ids // lay["images_per_class"], features=feats.astype(np.float32))
        if png_limit and ids[0] < png_limit:
            px = ((images.float() + 1) * 127.5).clamp(0, 255).round().to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()
            for i, a in zip(ids, px):
                if i < png_limit:
                    save_png(a, out / f"{int(i):06d}_0.png")
        print(f"batch {b + 1}/{n_batches}", flush=True)


def run_amused(mod, exp, cell, rows, lo, hi, out, device):
    import torch
    from maskcommit.eval.inception import InceptionFeat
    feat_file = out.parent / "features" / f"{out.name}.{lo}-{hi}.npz"
    if feat_file.exists():
        return
    model = mod.load(device)
    inc = InceptionFeat(device)
    k = len(cell.get("futures", (0, 1)))
    feats = np.zeros((len(rows) * k, 2048), dtype=np.float16)
    for item in mod.iter_batches(model, cell, rows, device):
        with mod.precision():
            f = inc.from_tensor(mod.inception_input(item["images"]), convention="reference")
        px = mod.to_uint8(item["images"])
        for j, ri in enumerate(item["rows"]):
            feats[ri * k + item["future_index"]] = f[j].astype(np.float16)
            save_png(px[j], out / f"{lo + ri:06d}_{item['future_index']}.png")
    feat_file.parent.mkdir(parents=True, exist_ok=True)
    np.savez(feat_file, inception=feats, unit=np.repeat(np.arange(lo, hi), k))
    del torch


def run_png(mod, exp, cell, rows, lo, out, device, chunk=8):
    """Models that generate one prompt per call (Meissonic, MMaDA, LaViDa-O): rows are processed in small
    chunks and saved as they finish, so an interrupted run resumes where it stopped."""
    k = int(exp.get("images_per_row", 1))

    def done(i):
        return all((out / f"{lo + i:06d}_{j}.png").exists() for j in range(k))

    model = None
    for s in range(0, len(rows), chunk):
        idx = [i for i in range(s, min(s + chunk, len(rows))) if not done(i)]
        if not idx:
            continue
        if model is None:
            model = mod.load(device)
        images = mod.generate(model, cell, [rows[i] for i in idx], device)
        assert len(images) == len(idx) * k
        for n, arr in enumerate(images):
            save_png(arr, out / f"{lo + idx[n // k]:06d}_{n % k}.png")
        print(f"rows {lo + s}-{lo + min(s + chunk, len(rows)) - 1} done", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--experiment", required=True, type=Path)
    ap.add_argument("--cell", required=True)
    ap.add_argument("--rows", default=None, help="START:STOP panel rows (text-to-image)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--png-limit", type=int, default=0)
    a = ap.parse_args()
    exp = json.loads(a.experiment.read_text())
    cell = dict(exp["cells"][a.cell])
    mod = importlib.import_module(f"maskcommit.models.{exp['model']}")
    out = ROOT / "outputs" / a.experiment.stem / a.cell
    if exp["model"] == "maskgit":
        run_maskgit(mod, exp, cell, out, a.device, a.png_limit)
        return
    panel = json.loads((ROOT / exp["panel"]).read_text())
    rows = panel["rows"]
    lo, hi = (0, len(rows)) if a.rows is None else map(int, a.rows.split(":"))
    rows = rows[lo:hi]
    if exp["model"] == "amused":
        rows = attach_batch_seeds(rows, panel, cell)
        run_amused(mod, exp, cell, rows, lo, hi, out, a.device)
    else:
        run_png(mod, exp, cell, rows, lo, out, a.device)


if __name__ == "__main__":
    main()
