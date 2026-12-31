"""VaR, expected shortfall and the Kupiec coverage test.

All functions take P&L (or returns) where NEGATIVE numbers are losses, and report
VaR / ES as POSITIVE loss numbers.
"""
from __future__ import annotations

import numpy as np
from scipy import stats


def var_es_historical(pnl, alpha: float = 0.99):
    x = np.sort(np.asarray(pnl, float))
    k = int(np.floor((1 - alpha) * len(x)))
    k = max(k, 1)
    var = -x[k - 1]
    es = -x[:k].mean()
    return float(var), float(es)


def var_es_normal(pnl, alpha: float = 0.99):
    x = np.asarray(pnl, float)
    mu, sd = x.mean(), x.std(ddof=1)
    z = stats.norm.ppf(1 - alpha)
    var = -(mu + sd * z)
    es = -(mu - sd * stats.norm.pdf(z) / (1 - alpha))
    return float(var), float(es)


def kupiec_pof(n_obs: int, n_exceptions: int, alpha: float = 0.99):
    """Kupiec proportion-of-failures likelihood-ratio test. Returns (LR, p-value)."""
    p = 1 - alpha
    x, n = n_exceptions, n_obs
    if x == 0:
        lr = -2 * n * np.log(1 - p)
    elif x == n:
        lr = -2 * n * np.log(p)
    else:
        ll0 = (n - x) * np.log(1 - p) + x * np.log(p)
        ll1 = (n - x) * np.log(1 - x / n) + x * np.log(x / n)
        lr = -2 * (ll0 - ll1)
    return float(lr), float(1 - stats.chi2.cdf(lr, df=1))
