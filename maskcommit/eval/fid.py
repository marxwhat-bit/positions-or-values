"""Frechet distances against a fixed reference, in float64.

Three equivalent forms are used:
* ``fid_full``: the usual formula with the reference covariance square root precomputed;
* ``fid_gram``: for sets with fewer rows than feature dimensions, the eigenvalues of the
  centred Gram matrix after the reference square root (avoids a 2048x2048 square root);
* ``fid_weighted``: the FID of a multiset in which row i appears w[i] times, used by the
  bootstrap so that resamples need not be materialised.
"""
from __future__ import annotations

import numpy as np
from scipy import linalg as la


def reference_from_npz(path):
    """Reference moments and covariance square root. Accepts ``feats`` (N x 2048) or ``mu``/``sigma``."""
    with np.load(path, allow_pickle=False) as z:
        if "feats" in z.files:
            f = z["feats"].astype(np.float64)
            rm, rc = f.mean(0), np.cov(f, rowvar=False)
        else:
            rm, rc = z["mu"].astype(np.float64), z["sigma"].astype(np.float64)
    w, v = la.eigh((rc + rc.T) * 0.5)
    return rm, rc, (v * np.sqrt(np.maximum(w, 0))) @ v.T


def fid_full(x, rm, rc, sr):
    mean = x.mean(0)
    cov = np.cov(x, rowvar=False)
    middle = sr @ cov @ sr
    eig = la.eigvalsh((middle + middle.T) * 0.5)
    return float((mean - rm) @ (mean - rm) + np.trace(cov) + np.trace(rc) - 2 * np.sqrt(np.maximum(eig, 0)).sum())


def fid_gram(Y, YS, idx, trace_cr, mr):
    """Y: features, YS = Y @ sqrt(reference covariance), idx: the rows of the (re)sample."""
    X = Y[idx]
    mu = X.mean(0)
    Xc = X - mu
    Z = YS[idx]
    Z = Z - Z.mean(0)
    n = len(idx)
    ev = np.linalg.eigvalsh(Z @ Z.T / (n - 1))
    ev = np.where(ev > 1e-12 * max(float(ev.max()), 1e-300), ev, 0.0)
    return float(((mu - mr) ** 2).sum() + float((Xc * Xc).sum() / (n - 1)) + trace_cr - 2 * np.sqrt(np.maximum(ev, 0)).sum())


def fid_weighted(X, XS, sq, w, tr_ref, rm):
    """FID of the multiset that holds row i w[i] times. sq: squared row norms of X."""
    n = float(w.sum())
    mu = (w @ X) / n
    tr_cov = (float(w @ sq) - n * float(mu @ mu)) / (n - 1)
    mz = (w @ XS) / n
    m = (XS * w[:, None]).T @ XS
    v = (m - n * np.outer(mz, mz)) / (n - 1)
    ev = la.eigvalsh((v + v.T) * 0.5, check_finite=False, driver="evr")
    ev = np.where(ev > 1e-12 * max(float(ev.max()), 1e-300), ev, 0.0)
    return float(((mu - rm) ** 2).sum() + tr_cov + tr_ref - 2 * np.sqrt(np.maximum(ev, 0)).sum())


def fid_rows(X, XS, sq, rows, tr_ref, rm, n_rows):
    """FID of the rows ``rows`` (with repetition); Gram form when they fit, weighted form otherwise."""
    if len(rows) <= X.shape[1]:
        return fid_gram(X, XS, rows, tr_ref, rm)
    return fid_weighted(X, XS, sq, np.bincount(rows, minlength=n_rows).astype(np.float64), tr_ref, rm)
