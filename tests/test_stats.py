"""CPU checks of the FID forms and the paired bootstrap analysis."""
import sys
from pathlib import Path

import numpy as np
from scipy import linalg as la

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from maskcommit.eval.fid import fid_full, fid_gram, fid_weighted  # noqa: E402
from maskcommit.stats.paired import analyse, draw_units, expand  # noqa: E402


def _ref(rng, d=16):
    ref = rng.normal(size=(3000, d))
    rm, rc = ref.mean(0), np.cov(ref, rowvar=False)
    w, v = la.eigh(rc)
    return rm, rc, (v * np.sqrt(w)) @ v.T


def test_weighted_equals_materialized():
    rng = np.random.default_rng(7)
    rm, rc, sr = _ref(rng)
    x = rng.normal(size=(300, 16)) + 0.3
    rows = rng.integers(0, 300, size=300)
    w = np.bincount(rows, minlength=300).astype(float)
    a = fid_weighted(x, x @ sr, (x * x).sum(1), w, float(np.trace(rc)), rm)
    assert abs(a - fid_full(x[rows], rm, rc, sr)) < 1e-8


def test_covariance_branch_equals_gram():
    rng = np.random.default_rng(8)
    rm, rc, sr = _ref(rng)
    big = rng.normal(size=(2600, 16)) + 0.2
    w = np.bincount(rng.integers(0, 2600, size=2600), minlength=2600).astype(float)
    rows = np.repeat(np.arange(2600), w.astype(int))
    a = fid_weighted(big, big @ sr, (big * big).sum(1), w, float(np.trace(rc)), rm)
    assert abs(a - fid_gram(big, big @ sr, rows, float(np.trace(rc)), rm)) < 1e-6


def test_units_and_strata():
    s = [np.arange(0, 5), np.arange(5, 12), np.arange(12, 20)]
    u = draw_units(3, 1, 20, s)
    assert all(np.isin(u[a:b], m).all() for (a, b), m in zip([(0, 5), (5, 12), (12, 20)], s))
    assert expand(np.array([2, 0]), 2).tolist() == [4, 5, 0, 1]


def test_factorial_identities():
    rng = np.random.default_rng(9)
    ref = _ref(rng)
    n, k = 120, 2
    base = rng.normal(size=(n * k, 16))
    feats = dict(U=base + 1.0, V=base + 0.2, P=base + 0.9, C=base + 0.15)
    metrics = dict(clip={c: rng.normal(size=n * k) * 0.01 + o for c, o in [("U", .30), ("V", .30), ("P", .31), ("C", .31)]})
    spec = dict(tables=[dict(name="t", C="C", V="V", P="P", U="U", shares=True)], contrasts=["C-U"])
    r = analyse(feats, metrics, k, None, ref, spec, nboot=200, seed=11, q_draws=2000)
    f = r["tables"]["t"]["fid"]
    assert abs(f["total"]["point"] - f["pos_at_law"]["point"] - f["val_at_rand"]["point"]) < 1e-9
    assert abs(f["interaction"]["point"] - (f["val_at_rank"]["point"] - f["val_at_rand"]["point"])) < 1e-9
    assert f["val_at_rand"]["point"] > 0 and f["total"]["point"] > 0
    assert abs(r["contrasts"]["C-U"]["fid"]["point"] - f["total"]["point"]) < 1e-12
