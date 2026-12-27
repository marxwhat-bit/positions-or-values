#!/usr/bin/env python3
"""Compute paired contrasts, factorial tables and FID points for one experiment.

The default resampling plans are stored in each config. --level overrides their
confidence levels. The separate calibration analysis for MaskGIT uses
--profile calibration. For MMaDA use --profile selection on the 200 tuning
prompts and --profile expanded on the remaining 1,200 prompts.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(name, "1")

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from maskcommit.eval.fid import fid_rows, reference_from_npz  # noqa: E402
from maskcommit.stats.blocks import t_interval  # noqa: E402
from maskcommit.stats.paired import analyse  # noqa: E402


def point(x, ref):
    rm, rc, sr = ref
    x = x.astype(np.float64, copy=False)
    return fid_rows(x, x @ sr, (x * x).sum(1), np.arange(len(x)), float(np.trace(rc)), rm, len(x))


def block_contrasts(folder, spec, ref, level, expected, units=None):
    """Blocks use fresh seed streams on the same prompts. The interval is conditional on this panel."""
    out = {}
    for bc in spec:
        arm_fids = []
        if len(bc["pairs"]) < 2:
            raise ValueError("a Student-t interval needs at least two blocks")
        n_rows = None
        for pair in bc["pairs"]:
            x, _, k, _ = load_cells(folder, pair, [], units, expected)
            if n_rows is not None and n_rows != len(x[pair[0]]):
                raise ValueError("seed blocks must share the same panel size")
            n_rows = len(x[pair[0]])
            arm_fids.append([point(x[c], ref) for c in pair])
        a, b = np.array(arm_fids).T
        gains = (b - a).tolist()
        ci = t_interval(gains, 0.90)
        out[bc["name"]] = dict(per_block=gains, fid_by_block=arm_fids, n_rows=n_rows,
                               n_units=n_rows // k, images_per_unit=k, method="student_t",
                               mean_fid=[float(a.mean()), float(b.mean())], **t_interval(gains, level),
                               interval90=[ci["lo"], ci["hi"]], upper95=ci["hi"])
    return out


def load_cells(folder: Path, cells, metric_names, units=None, expected=None, class_size=None):
    feats, metrics = {}, {m: {} for m in metric_names}
    unit = stratum = names = None
    for c in cells:
        with np.load(folder / f"{c}.npz", allow_pickle=False) as z:
            u = z["unit"]
            s = z["stratum"] if "stratum" in z.files else None
            ids = z["names"] if "names" in z.files else None
            if u.ndim != 1 or u.dtype.kind not in "iu" or (u < 0).any() or (u >= len(u)).any():
                raise ValueError(f"invalid units for {c}")
            u = u.astype(np.int64, copy=False)
            if ids is not None and ids.shape != u.shape:
                raise ValueError(f"invalid image names for {c}")
            if class_size is not None and not np.array_equal(s, u // class_size):
                raise ValueError(f"invalid class labels for {c}")
            if unit is None:
                unit, stratum, names = u, s, ids
            elif any(not np.array_equal(a, b) for a, b in ((unit, u), (stratum, s), (names, ids))):
                raise ValueError(f"cell {c} is not aligned with the other cells")
            if expected is not None and not np.array_equal(unit, expected):
                raise ValueError(f"cell {c} has missing, extra or reordered units")
            feats[c] = z["inception"]
            if feats[c].ndim != 2 or len(feats[c]) != len(u) or not np.isfinite(feats[c]).all():
                raise ValueError(f"invalid features for {c}")
            for m in metric_names:
                metrics[m][c] = z[m].astype(np.float64)
                if metrics[m][c].shape != u.shape or not np.isfinite(metrics[m][c]).all():
                    raise ValueError(f"invalid {m} for {c}")
    if unit is None or unit.size == 0 or unit.ndim != 1:
        raise ValueError("no units")
    k = int(np.bincount(unit).max())
    n = len(unit) // k
    if not np.array_equal(unit, np.repeat(np.arange(n), k)):
        raise ValueError("rows of a unit must be contiguous with equal counts")
    if stratum is not None and stratum.shape != (n,):
        raise ValueError("one stratum per resampling unit is required")
    if units is not None:
        start, stop = units
        if not 0 <= start < stop <= n:
            raise ValueError(f"invalid unit range {start}:{stop} for {n} units")
        rows = slice(start * k, stop * k)
        feats = {c: v[rows] for c, v in feats.items()}
        metrics = {m: {c: v[rows] for c, v in d.items()} for m, d in metrics.items()}
        stratum = None if stratum is None else stratum[start:stop]
    strata = None if stratum is None else [np.flatnonzero(stratum == v) for v in np.unique(stratum)]
    return feats, metrics, k, strata


def panel_units(exp):
    if exp.get("model") == "maskgit":
        return np.arange(json.loads((ROOT / exp["panel"]).read_text())["layout"]["images"])
    if "panel" in exp:
        n = len(json.loads((ROOT / exp["panel"]).read_text())["rows"])
        return np.repeat(np.arange(n) // exp.get("rows_per_unit", 1), exp.get("images_per_row", 1))
    return None


def restrict_contrasts(plan, contrasts):
    """Keep the original resampling plan for each requested comparison."""
    remaining = set(contrasts)
    groups = []
    for group in plan.get("groups", [plan]):
        keep = [c for c in group.get("contrasts", []) if c in remaining]
        if keep:
            groups.append(dict(contrasts=keep, bootstrap=group.get("bootstrap", {})))
            remaining.difference_update(keep)
    blocks = [bc for bc in plan.get("block_contrasts", []) if bc["name"] in remaining]
    remaining.difference_update(bc["name"] for bc in blocks)
    if remaining:
        raise ValueError(f"unknown contrast(s) for this profile: {sorted(remaining)}")
    return dict(groups=groups, point_cells=[], block_contrasts=blocks)


def read_experiment(exp, folder, ref, profile="default", units=None, level=None, workers=4,
                    contrasts=None):
    profiles = exp.get("profiles", {})
    if profile == "default" and units is not None:
        for name, item in profiles.items():
            if list(units) == item.get("units"):
                profile = name
                break
    if profile != "default" and profile not in profiles:
        raise ValueError(f"unknown profile {profile}. Options: default, {', '.join(profiles)}")
    plan = profiles.get(profile, exp)
    if "block_names" in plan:
        by_name = {bc["name"]: bc for bc in exp["block_contrasts"]}
        plan = dict(plan, block_contrasts=[by_name[n] for n in plan["block_names"]])
    if "units" in plan:
        if units is not None and list(units) != plan["units"]:
            raise ValueError("profile and unit range disagree")
        units = tuple(plan["units"])
    if contrasts:
        plan = restrict_contrasts(plan, contrasts)
    expected = panel_units(exp)
    class_size = None
    if exp.get("model") == "maskgit":
        class_size = json.loads((ROOT / exp["panel"]).read_text())["layout"]["images_per_class"]
    metrics = exp.get("alignment", [])
    block_spec = plan.get("block_contrasts", [])
    blocks = block_contrasts(folder, block_spec, ref, 0.95 if level is None else level, expected, units)
    block_cells = {c for bc in block_spec for pair in bc["pairs"] for c in pair}
    result = dict(profile=profile, units=units, fid={}, alignment_means={m: {} for m in metrics},
                  tables={}, contrasts={}, block_contrasts=blocks, resampling=[])
    if blocks:
        first = next(iter(blocks.values()))
        for key in ("n_rows", "n_units", "images_per_unit"):
            result[key] = first[key]
    for group in plan.get("groups", [plan]):
        spec = dict(tables=group.get("tables", []), contrasts=group.get("contrasts", []))
        cells = sorted({t[r] for t in spec["tables"] for r in "CVPU"}
                       | {c for con in spec["contrasts"] for c in con.split("-")})
        if not cells:
            continue
        feats, scores, k, strata = load_cells(folder, cells, metrics, units, expected, class_size)
        if exp.get("model") == "maskgit" and strata is None:
            raise ValueError("MaskGIT requires class-stratified features")
        boot = dict(exp.get("bootstrap", {}), **group.get("bootstrap", {}))
        target = boot.pop("level", 0.95)
        clip_target = boot.pop("alignment_level", target)
        if level is not None:
            target = clip_target = level
        res = analyse(feats, scores, k, strata, ref, spec, workers=workers,
                      alpha=1-target, q_alpha=1-clip_target, **boot)
        for key in ("fid", "tables", "contrasts"):
            result[key].update(res.pop(key))
        for m, per_cell in res.pop("alignment_means").items():
            result["alignment_means"][m].update(per_cell)
        result["resampling"].append(dict(cells=cells, **res))
        del feats, scores
        for key in ("n_rows", "n_units", "images_per_unit"):
            result[key] = res[key]
    # A tuning arm need not appear in any contrast. Include its point values
    # without running thousands of unnecessary covariance decompositions.
    point_cells = plan.get("point_cells", exp.get("cells", {}) if profile == "default" else [])
    for c in sorted(set(point_cells) - set(result["fid"]) - block_cells):
        x, score, k, _ = load_cells(folder, [c], metrics, units, expected, class_size)
        result["fid"][c] = point(x[c], ref)
        for m in metrics:
            result["alignment_means"][m][c] = float(score[m][c].mean())
        result.update(n_rows=len(x[c]), n_units=len(x[c]) // k, images_per_unit=k)
    if "select_fid" in plan:
        def rank(c):
            spec = exp["cells"][c]
            return (round(result["fid"][c], 6), spec["s"], -spec["r"])
        # A reduced config can estimate a contrast without evaluating the full menu.
        result["selected"] = {arm: min(cells, key=rank) for arm, cells in plan["select_fid"].items()
                              if set(cells) <= result["fid"].keys()}
    if len(result["resampling"]) == 1:
        for key in ("level", "nboot", "seed"):
            result[key] = result["resampling"][0][key]
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--experiment", required=True, type=Path)
    ap.add_argument("--features", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--level", type=float, help="override confidence levels in the experiment")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--profile", default="default", help="analysis plan named in the config")
    ap.add_argument("--contrast", action="append", help="run only this configured A-B contrast (repeatable)")
    ap.add_argument("--units", help="START:STOP, contiguous range of resampling units")
    a = ap.parse_args()
    try:
        units = None if a.units is None else tuple(map(int, a.units.split(":")))
        if units is not None and len(units) != 2:
            raise ValueError
    except ValueError:
        ap.error("units must be START:STOP")
    if a.level is not None and not 0 < a.level < 1:
        ap.error("level must be between 0 and 1")
    exp = json.loads(a.experiment.read_text())
    ref = reference_from_npz(ROOT / exp["reference"])
    res = read_experiment(exp, a.features, ref, a.profile, units, a.level, a.workers, a.contrast)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=1, allow_nan=False) + "\n")
    print(a.out, "profile", res["profile"], "units", res.get("n_units"))
    for name, v in res["block_contrasts"].items():
        print(name, "per-block t interval", [round(v["point"], 2), round(v["lo"], 2), round(v["hi"], 2)])
    for name, t in res["tables"].items():
        print(name, {n: [round(v["point"], 2), round(v["lo"], 2), round(v["hi"], 2)] for n, v in t["fid"].items() if n != "shares"})
    for con, v in res["contrasts"].items():
        f = v["fid"]
        print(con, [round(f["point"], 2), round(f["lo"], 2), round(f["hi"], 2)], "level", f["level"])


if __name__ == "__main__":
    main()
