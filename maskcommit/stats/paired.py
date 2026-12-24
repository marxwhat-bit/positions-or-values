"""Paired bootstrap contrasts between generation cells evaluated on the same units.

A *unit* is what is resampled: a prompt (all images of the prompt together) for
text-to-image models, or a (class, replicate) pair for class-conditional MaskGIT, resampled
within classes (``strata``). Every cell in a draw uses the same resampled units, so contrasts
are paired.

Conventions (as in the paper):
* gain of X over Y = FID(Y) - FID(X); positive favours X;
* FID intervals are basic bootstrap intervals; alignment (CLIP) intervals are percentile
  intervals of the mean per-unit difference;
* a one-sided 95% upper limit is the upper end of the two-sided 90% interval;
* draw b uses ``numpy.random.default_rng([seed, b])``.

Factorial tables use the roles C (ranked positions, their candidate values), V (random
positions, finite-gate values), P (ranked positions, proposal values) and U (random
positions, proposal values):
  pos_at_law = gain(C over V), pos_at_prop = gain(P over U), val_at_rand = gain(V over U),
  val_at_rank = gain(C over P), total = gain(C over U), interaction = pos_at_law - pos_at_prop.
"""
from __future__ import annotations

from multiprocessing import Pool

import numpy as np

from ..eval.fid import fid_gram, fid_rows

ROLES = ("C", "V", "P", "U")
CONTRASTS = {"pos_at_law": ("C", "V"), "pos_at_prop": ("P", "U"), "val_at_rand": ("V", "U"),
             "val_at_rank": ("C", "P"), "total": ("C", "U")}
_W: dict = {}


def draw_units(b, seed, n_units, strata):
    rng = np.random.default_rng([seed, b])
    if strata is None:
        return rng.integers(0, n_units, size=n_units)
    out = np.empty(n_units, dtype=np.int64)
    pos = 0
    for members in strata:
        out[pos:pos + len(members)] = members[rng.integers(0, len(members), size=len(members))]
        pos += len(members)
    return out


def expand(units, k):
    return (units[:, None] * k + np.arange(k)[None, :]).ravel()


def basic(point, draws, alpha):
    lo_q, hi_q = np.percentile(draws, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return dict(point=float(point), lo=float(2 * point - hi_q), hi=float(2 * point - lo_q), level=1 - alpha)


def pct(point, draws, alpha):
    lo, hi = np.percentile(draws, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return dict(point=float(point), lo=float(lo), hi=float(hi), level=1 - alpha)


def _init(state):
    _W.update(state)


def _one(b):
    units = draw_units(b, _W["seed"], _W["n_units"], _W["strata"])
    rows = expand(units, _W["k"])
    return b, {c: fid_rows(_W["X"][c], _W["XS"][c], _W["sq"][c], rows, _W["tr"], _W["rm"], _W["n_rows"])
               for c in _W["X"]}


def analyse(feats, metrics, k, strata, ref, spec, nboot=2000, seed=2026101323, alpha=0.05, workers=1,
            q_draws=20000):
    """feats: {cell: (rows, 2048)}; metrics: {name: {cell: (rows,)}}; k: images per unit;
    ref: (mean, cov, cov_sqrt); spec: {"tables": [{"name", "C", "V", "P", "U"}], "contrasts": ["A-B", ...]}."""
    rm, rc, sr = ref
    tr = float(np.trace(rc))
    cells = sorted({t[r] for t in spec.get("tables", []) for r in ROLES}
                   | {c for con in spec.get("contrasts", []) for c in con.split("-")})
    for c in cells:
        if c not in feats:
            raise KeyError("cell missing: " + c)
    n_rows = len(feats[cells[0]])
    n_units = n_rows // k
    if n_units * k != n_rows or any(len(feats[c]) != n_rows for c in cells):
        raise ValueError("row count mismatch")
    X = {c: feats[c].astype(np.float64) for c in cells}
    XS = {c: X[c] @ sr for c in cells}
    sq = {c: (X[c] * X[c]).sum(1) for c in cells}
    allrows = np.arange(n_rows)
    point = {c: fid_rows(X[c], XS[c], sq[c], allrows, tr, rm, n_rows) for c in cells}
    rows0 = expand(draw_units(0, seed, n_units, strata), k)
    for c in cells:   # the two FID forms must agree
        d = max(abs(fid_gram(X[c], XS[c], allrows, tr, rm) - point[c]),
                abs(fid_gram(X[c], XS[c], rows0, tr, rm) - fid_rows(X[c], XS[c], sq[c], rows0, tr, rm, n_rows)))
        if d >= 1e-3:
            raise AssertionError("covariance form differs from Gram form: " + c)
    state = dict(X=X, XS=XS, sq=sq, tr=tr, rm=rm, n_rows=n_rows, n_units=n_units, k=k, strata=strata, seed=seed)
    draws = {c: np.empty(nboot) for c in cells}
    _init(state)    # set before forking so that workers inherit the arrays
    if workers > 1:
        with Pool(workers) as pool:
            for b, vals in pool.imap_unordered(_one, range(nboot), chunksize=4):
                for c in cells:
                    draws[c][b] = vals[c]
    else:
        for b in range(nboot):
            _, vals = _one(b)
            for c in cells:
                draws[c][b] = vals[c]
    unit_means = {m: {c: metrics[m][c].reshape(n_units, k).mean(1) for c in cells} for m in metrics}

    def align(m, a, b_, extra=None):
        d = unit_means[m][a] - unit_means[m][b_] if extra is None else extra
        means = np.empty(q_draws)
        chunk = 1000
        for j in range(0, q_draws, chunk):
            us = [draw_units(j + i, seed + 1, n_units, strata) for i in range(min(chunk, q_draws - j))]
            means[j:j + len(us)] = d[np.stack(us)].mean(1)
        return pct(float(d.mean()), means, alpha)

    tables = {}
    for t in spec.get("tables", []):
        role = {r: t[r] for r in ROLES}
        gain = {n: (point[role[y]] - point[role[x]], draws[role[y]] - draws[role[x]]) for n, (x, y) in CONTRASTS.items()}
        fid = {n: dict(arms=[role[x], role[y]], **basic(*gain[n], alpha)) for n, (x, y) in CONTRASTS.items()}
        fid["interaction"] = basic(gain["pos_at_law"][0] - gain["pos_at_prop"][0],
                                   gain["pos_at_law"][1] - gain["pos_at_prop"][1], alpha)
        if t.get("shares"):
            tot = fid["total"]
            fid["shares"] = None if not (tot["lo"] > 0 or tot["hi"] < 0) else {
                "value_first": pct(gain["val_at_rand"][0] / gain["total"][0], gain["val_at_rand"][1] / gain["total"][1], alpha),
                "position_first": pct(gain["val_at_rank"][0] / gain["total"][0], gain["val_at_rank"][1] / gain["total"][1], alpha)}
        al = {}
        for m in metrics:
            um = {r: unit_means[m][role[r]] for r in ROLES}
            al[m] = {n: dict(arms=[role[x], role[y]], **align(m, role[x], role[y])) for n, (x, y) in CONTRASTS.items()}
            al[m]["interaction"] = align(m, None, None, extra=um["C"] - um["V"] - um["P"] + um["U"])
        tables[t["name"]] = dict(roles=role, fid=fid, alignment=al, fid_points={r: point[role[r]] for r in ROLES})
    contrasts = {}
    for con in spec.get("contrasts", []):
        a, b_ = con.split("-")
        contrasts[con] = dict(arms=[a, b_], fid=basic(point[b_] - point[a], draws[b_] - draws[a], alpha),
                              alignment={m: align(m, a, b_) for m in metrics})
    return dict(fid=point, n_rows=int(n_rows), n_units=int(n_units), images_per_unit=int(k), tables=tables,
                contrasts=contrasts, level=1 - alpha, nboot=nboot, seed=seed,
                alignment_means={m: {c: float(metrics[m][c].mean()) for c in cells} for m in metrics})
