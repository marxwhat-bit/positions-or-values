#!/usr/bin/env python3
"""Generate the images of one cell of an experiment.

    python scripts/generate.py --experiment configs/<experiment>.json --cell <cell> [--rows START:STOP] \
        [--device cuda] [--png-limit N] [--batches START:STOP]

Text-to-image models write ``outputs/<experiment>/<cell>/<row>_<j>.png`` (row: panel row, j: image
index within the row); score them with scripts/score.py. aMUSEd additionally writes Inception features
computed from the decoded float images (``outputs/<experiment>/features/<cell>.<start>-<stop>.npz``),
which is how the paper scored aMUSEd. Class-conditional MaskGIT writes Inception features per batch
(``outputs/<experiment>/<cell>/batch<b>.npz``), computed from the decoded float images as in the paper;
``--png-limit`` saves the first N images as PNG for inspection. Existing outputs are skipped, so an
interrupted run can be restarted with the same command. Use ``--batches 0:1`` for a one-batch MaskGIT
smoke test. ``--rows`` restricts text-to-image runs to a contiguous range of panel rows. For aMUSEd
both endpoints must be batch boundaries.
"""
from __future__ import annotations

import argparse
import importlib
import json
import sys
from tempfile import NamedTemporaryFile
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def atomic_write(path, write):
    """Publish a complete file, even if the worker is interrupted during a write."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
        try:
            write(stream)
            stream.close()
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)


def save_png(arr: np.ndarray, path: Path):
    atomic_write(path, lambda stream: Image.fromarray(arr).save(stream, format="PNG"))


def save_npz(path, **arrays):
    atomic_write(path, lambda stream: np.savez(stream, **arrays))


def checked_range(spec, size, rows=None):
    """Half-open shard limits. Never split a batch-wide random stream."""
    if spec is None:
        return 0, size
    try:
        start, stop = map(int, spec.split(":"))
    except ValueError as e:
        raise ValueError("expected START:STOP with two integer indices") from e
    if not 0 <= start < stop <= size:
        raise ValueError(f"expected 0 <= START < STOP <= {size}")
    if rows is not None:
        for endpoint in (start, stop):
            if 0 < endpoint < size and rows[endpoint - 1]["batch_start"] == rows[endpoint]["batch_start"]:
                raise ValueError(f"row boundary {endpoint} splits an aMUSEd batch")
    return start, stop


def amused_shards(folder, cell):
    """List panel ranges encoded by the aMUSEd feature shard names."""
    for path in folder.glob(f"{cell}.*-*.npz"):
        lo, hi = map(int, path.name[len(cell)+1:-4].split("-"))
        yield lo, hi, path


def check_maskgit_layout(panel):
    lay = panel["layout"]
    n_batches, tail = divmod(lay["images"], lay["batch_size"])
    if tail or len(panel["batch_seeds"]) != n_batches or lay["batches"] != n_batches:
        raise ValueError("MaskGIT requires complete batches")
    if lay["images"] != lay["classes"] * lay["images_per_class"]:
        raise ValueError("MaskGIT requires complete classes")
    return lay


def load_maskgit_batch(path, layout, b):
    bs = layout["batch_size"]
    ids = np.arange(b * bs, (b + 1) * bs)
    with np.load(path, allow_pickle=False) as z:
        if not np.array_equal(z["ids"], ids):
            raise ValueError(f"unexpected image IDs in batch {b}")
        if not np.array_equal(z["labels"], ids // layout["images_per_class"]):
            raise ValueError(f"unexpected class labels in batch {b}")
        features = z["features"]
        if features.shape != (bs, 2048) or not np.isfinite(features).all():
            raise ValueError(f"invalid features in batch {b}")
    return features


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


def run_maskgit(mod, exp, cell, out, device, png_limit, batches=None):
    import torch
    from maskcommit.eval.inception import InceptionFeat
    raw = json.loads((ROOT / exp["panel"]).read_text())
    panel, seeds = check_maskgit_layout(raw), raw["batch_seeds"]
    n_batches = panel["batches"]
    start, stop = checked_range(batches, n_batches)
    model = inc = None
    for b in range(start, stop):
        f = out / f"batch{b:05d}.npz"
        if f.exists():
            load_maskgit_batch(f, panel, b)
            continue
        if model is None:
            model = mod.load(device)
            inc = InceptionFeat(device)
        images, ids = mod.generate(model, cell, b, seeds[b], batch_size=panel["batch_size"],
                                   per_class=panel["images_per_class"], device=device)
        if not np.array_equal(ids, np.arange(b * panel["batch_size"], (b + 1) * panel["batch_size"])):
            raise ValueError(f"unexpected image IDs in batch {b}")
        feats = inc.from_tensor(images, convention="maskgit")
        if feats.shape != (panel["batch_size"], 2048) or not np.isfinite(feats).all():
            raise ValueError(f"invalid Inception features in batch {b}")
        if png_limit and ids[0] < png_limit:
            px = ((images.float() + 1) * 127.5).clamp(0, 255).round().to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()
            for i, a in zip(ids, px):
                if i < png_limit:
                    save_png(a, out / f"{int(i):06d}_0.png")
        save_npz(f, ids=ids, labels=ids // panel["images_per_class"], features=feats.astype(np.float32))
        print(f"batch {b + 1}/{n_batches}", flush=True)


def run_amused(mod, exp, cell, rows, lo, hi, out, device):
    from maskcommit.eval.inception import InceptionFeat
    feat_file = out.parent / "features" / f"{out.name}.{lo}-{hi}.npz"
    k = len(cell.get("futures", (0, 1)))
    if k != exp.get("images_per_row", 1):
        raise ValueError("aMUSEd needs one future per image slot")
    for start, stop, path in amused_shards(feat_file.parent, out.name):
        if path != feat_file and start < hi and lo < stop:
            raise ValueError(f"range {lo}:{hi} overlaps {path}. Resume with the original shard boundaries.")
    if feat_file.exists() and all((out / f"{i:06d}_{j}.png").exists() for i in range(lo, hi) for j in range(k)):
        return
    model = mod.load(device)
    inc = InceptionFeat(device)
    feats = np.full((len(rows) * k, 2048), np.nan, dtype=np.float16)
    for item in mod.iter_batches(model, cell, rows, device):
        with mod.precision():
            f = inc.from_tensor(mod.inception_input(item["images"]), convention="reference")
        px = mod.to_uint8(item["images"])
        for j, ri in enumerate(item["rows"]):
            feats[ri * k + item["future_index"]] = f[j].astype(np.float16)
            save_png(px[j], out / f"{lo + ri:06d}_{item['future_index']}.png")
    if not np.isfinite(feats).all():
        raise ValueError("missing or nonfinite aMUSEd features")
    save_npz(feat_file, inception=feats, unit=np.repeat(np.arange(lo, hi), k))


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
        if len(images) != len(idx) * k:
            raise ValueError("wrong number of generated images for panel rows")
        for n, arr in enumerate(images):
            save_png(arr, out / f"{lo + idx[n // k]:06d}_{n % k}.png")
        print(f"rows {lo + s}-{lo + min(s + chunk, len(rows)) - 1} done", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--experiment", required=True, type=Path)
    ap.add_argument("--cell", required=True)
    ap.add_argument("--rows", default=None, help="START:STOP panel rows (text-to-image)")
    ap.add_argument("--batches", default=None, help="START:STOP complete MaskGIT batches")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--png-limit", type=int, default=0)
    a = ap.parse_args()
    exp = json.loads(a.experiment.read_text())
    if a.cell not in exp["cells"]:
        ap.error("unknown cell for this experiment")
    if a.png_limit < 0:
        ap.error("--png-limit must be nonnegative")
    cell = dict(exp["cells"][a.cell])
    mod = importlib.import_module(f"maskcommit.models.{exp['model']}")
    out = ROOT / "outputs" / a.experiment.stem / a.cell
    if exp["model"] == "maskgit":
        if a.rows is not None:
            ap.error("--rows applies to text-to-image. Use --batches to limit MaskGIT.")
        run_maskgit(mod, exp, cell, out, a.device, a.png_limit, a.batches)
        return
    if a.batches is not None or a.png_limit:
        ap.error("--batches and --png-limit only apply to MaskGIT")
    panel = json.loads((ROOT / exp["panel"]).read_text())
    rows = panel["rows"]
    lo, hi = checked_range(a.rows, len(rows), rows if exp["model"] == "amused" else None)
    rows = rows[lo:hi]
    if exp["model"] == "amused":
        rows = attach_batch_seeds(rows, panel, cell)
        run_amused(mod, exp, cell, rows, lo, hi, out, a.device)
    else:
        run_png(mod, exp, cell, rows, lo, out, a.device)


if __name__ == "__main__":
    main()
