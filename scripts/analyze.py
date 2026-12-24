#!/usr/bin/env python3
"""Paired bootstrap contrasts for one experiment from per-cell feature files.

    python scripts/analyze.py --experiment configs/<experiment>.json --features outputs/<experiment>/features \
        --out results/<experiment>.json [--level 0.95] [--workers 8]

Each cell's feature file (written by scripts/score.py) holds ``inception`` (rows x 2048), the
alignment metrics listed in the experiment, ``unit`` (the prompt or class-replicate index of each
row) and, for class-conditional models, ``stratum`` (the class of each unit). Rows of one unit
must be contiguous and every unit must have the same number of rows.

Use ``--level 0.90`` to obtain one-sided 95% upper limits (upper ends of the 90% intervals).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from maskcommit.eval.fid import reference_from_npz  # noqa: E402
from maskcommit.eval.fid import fid_rows  # noqa: E402
from maskcommit.stats.blocks import t_interval  # noqa: E402
from maskcommit.stats.paired import analyse  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def block_contrasts(folder: Path, spec, ref, level):
    """FID gains per independent evaluation block and a Student-t interval over blocks."""
    rm, rc, sr = ref
    out = {}
    for bc in spec:
        gains = []
        for a, b in bc["pairs"]:
            fids = []
            for c in (a, b):
                with np.load(folder / f"{c}.npz", allow_pickle=False) as z:
                    X = z["inception"].astype(np.float64)
                rows = np.arange(len(X))
                fids.append(fid_rows(X, X @ sr, (X * X).sum(1), rows, float(np.trace(rc)), rm, len(X)))
            gains.append(fids[1] - fids[0])
        out[bc["name"]] = dict(per_block=gains, **t_interval(gains, level))
    return out


def load_cells(folder: Path, cells, metric_names, units=None):
    feats, metrics, unit, stratum = {}, {m: {} for m in metric_names}, None, None
    for c in cells:
        with np.load(folder / f"{c}.npz", allow_pickle=False) as z:
            feats[c] = z["inception"]
            for m in metric_names:
                metrics[m][c] = z[m].astype(np.float64)
            u = z["unit"].astype(np.int64)
            if unit is None:
                unit = u
                stratum = z["stratum"].astype(np.int64) if "stratum" in z.files else None
            elif not np.array_equal(u, unit):
                raise ValueError(f"cell {c} is not aligned with the other cells (unit order differs)")
    if units is not None:   # keep a contiguous range of units, e.g. an evaluation subset of the panel
        keep = (unit >= units[0]) & (unit < units[1])
        feats = {c: v[keep] for c, v in feats.items()}
        metrics = {m: {c: v[keep] for c, v in d.items()} for m, d in metrics.items()}
        unit = unit[keep] - units[0]
        stratum = None if stratum is None else stratum[units[0]:units[1]]
    k = int(np.bincount(unit).max())
    if not np.array_equal(unit, np.repeat(np.arange(len(unit) // k), k)):
        raise ValueError("rows of a unit must be contiguous with equal counts")
    strata = None if stratum is None else [np.flatnonzero(stratum == v) for v in np.unique(stratum)]
    return feats, metrics, k, strata


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--experiment", required=True, type=Path)
    ap.add_argument("--features", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--level", type=float, default=0.95)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--units", default=None, help="START:STOP, analyse only these units (e.g. an evaluation subset)")
    a = ap.parse_args()
    units = None if a.units is None else tuple(map(int, a.units.split(":")))
    exp = json.loads(a.experiment.read_text())
    spec = dict(tables=exp.get("tables", []), contrasts=exp.get("contrasts", []))
    cells = sorted({t[r] for t in spec["tables"] for r in "CVPU"} | {c for con in spec["contrasts"] for c in con.split("-")})
    ref = reference_from_npz(ROOT / exp["reference"])
    blocks = block_contrasts(a.features, exp.get("block_contrasts", []), ref, a.level)
    if not cells:
        res = dict(block_contrasts=blocks)
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(res, indent=1))
        print(json.dumps(blocks, indent=1))
        return
    feats, metrics, k, strata = load_cells(a.features, cells, exp.get("alignment", []), units)
    boot = exp.get("bootstrap", {})
    res = analyse(feats, metrics, k, strata, ref, spec, nboot=boot.get("nboot", 2000), seed=boot.get("seed", 2026101323),
                  alpha=1 - a.level, workers=a.workers, q_draws=boot.get("q_draws", 20000))
    res["block_contrasts"] = blocks
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=1))
    for name, v in blocks.items():
        print(name, "per-block t interval", [round(v["point"], 2), round(v["lo"], 2), round(v["hi"], 2)])
    for name, t in res["tables"].items():
        print(name, {n: [round(v["point"], 2), round(v["lo"], 2), round(v["hi"], 2)] for n, v in t["fid"].items() if n != "shares"})
    for con, v in res["contrasts"].items():
        f = v["fid"]
        print(con, [round(f["point"], 2), round(f["lo"], 2), round(f["hi"], 2)])


if __name__ == "__main__":
    main()
