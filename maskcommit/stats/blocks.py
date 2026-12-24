"""Interval over independent evaluation blocks (Student t), and the TOST equivalence test.

The aMUSEd calibrated comparison is evaluated on eight independent blocks of 4,000 images;
its interval is a Student-t interval over the per-block FID gains (7 degrees of freedom).
"""
from __future__ import annotations

import numpy as np
from scipy import stats


def t_interval(gains, level=0.95):
    g = np.asarray(gains, dtype=np.float64)
    n = len(g)
    m, se = g.mean(), g.std(ddof=1) / np.sqrt(n)
    q = stats.t.ppf(0.5 + level / 2, n - 1)
    return dict(point=float(m), lo=float(m - q * se), hi=float(m + q * se), level=level, df=n - 1)


def tost(lo90, hi90, margin=1.0):
    """Equivalence within +-margin at the 5% level: the two-sided 90% interval lies inside (-margin, margin)."""
    return dict(margin=margin, equivalent=bool(-margin < lo90 and hi90 < margin), interval90=[lo90, hi90])
