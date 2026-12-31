"""Yield-curve object and parametric (Nelson-Siegel / Svensson) fitting.

Convention used everywhere in this package
------------------------------------------
* A curve is a set of nodes (tenor in years, zero rate) with LINEAR interpolation
  of the zero rate between nodes and FLAT extrapolation outside the node range.
* Zero rates are CONTINUOUSLY compounded, decimals (0.04 = 4%).
  discount factor  DF(t) = exp(-z(t) * t).
* The Bank of England publishes spot rates in percent. Whether they are quoted
  continuously compounded is an assumption of this project (see docs/assumptions.md);
  `Curve.from_quotes(..., compounding="annual")` lets you test the alternative.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Curve:
    tenors: np.ndarray  # years, strictly increasing
    zero: np.ndarray    # continuously compounded zero rates, decimals

    def __post_init__(self):
        t = np.asarray(self.tenors, dtype=float)
        z = np.asarray(self.zero, dtype=float)
        if t.ndim != 1 or t.shape != z.shape:
            raise ValueError("tenors and zero must be 1-D arrays of equal length")
        if np.any(np.diff(t) <= 0):
            raise ValueError("tenors must be strictly increasing")
        object.__setattr__(self, "tenors", t)
        object.__setattr__(self, "zero", z)

    # ---- construction -------------------------------------------------
    @classmethod
    def flat(cls, rate: float, tenors=None) -> "Curve":
        t = np.arange(0.5, 40.5, 0.5) if tenors is None else np.asarray(tenors, float)
        return cls(t, np.full_like(t, rate))

    @classmethod
    def from_quotes(cls, tenors, rates, percent=True, compounding="continuous") -> "Curve":
        r = np.asarray(rates, float) / (100.0 if percent else 1.0)
        if compounding == "annual":
            r = np.log1p(r)
        elif compounding != "continuous":
            raise ValueError("compounding must be 'continuous' or 'annual'")
        return cls(np.asarray(tenors, float), r)

    # ---- evaluation ----------------------------------------------------
    def zero_rate(self, t):
        return np.interp(np.asarray(t, float), self.tenors, self.zero)

    def discount(self, t):
        t = np.asarray(t, float)
        return np.exp(-self.zero_rate(t) * t)

    def forward(self, t1: float, t2: float) -> float:
        """Continuously compounded forward rate between t1 and t2."""
        if t2 <= t1:
            raise ValueError("t2 must exceed t1")
        return float((self.zero_rate(t2) * t2 - self.zero_rate(t1) * t1) / (t2 - t1))

    # ---- transformation ------------------------------------------------
    def shifted(self, shift) -> "Curve":
        """Return a new curve with `shift` (scalar or array over nodes, decimals) added to zero rates."""
        return Curve(self.tenors, self.zero + np.asarray(shift, float))


# --------------------------------------------------------------------------
# Nelson-Siegel (1987) and Svensson (1994)
# --------------------------------------------------------------------------
def _loadings(t, tau):
    x = np.asarray(t, float) / tau
    f1 = (1.0 - np.exp(-x)) / x       # slope loading
    f2 = f1 - np.exp(-x)              # curvature loading
    return f1, f2


def nelson_siegel(t, b0, b1, b2, tau):
    f1, f2 = _loadings(t, tau)
    return b0 + b1 * f1 + b2 * f2


def svensson(t, b0, b1, b2, b3, tau1, tau2):
    f1, f2 = _loadings(t, tau1)
    _, g2 = _loadings(t, tau2)
    return b0 + b1 * f1 + b2 * f2 + b3 * g2


def fit_nelson_siegel(tenors, zero, tau_grid=None) -> dict:
    """Fit NS by grid search over tau; for each tau the betas are linear (OLS).

    This 'variable projection' approach is robust: it avoids the unstable local
    minima that plague naive non-linear least squares on this model.
    """
    t = np.asarray(tenors, float)
    y = np.asarray(zero, float)
    grid = np.linspace(0.25, 12.0, 200) if tau_grid is None else np.asarray(tau_grid, float)
    best = None
    for tau in grid:
        f1, f2 = _loadings(t, tau)
        X = np.column_stack([np.ones_like(t), f1, f2])
        beta, *_ = np.linalg.lstsq(X, y, rcond=None)
        sse = float(np.sum((y - X @ beta) ** 2))
        if best is None or sse < best[0]:
            best = (sse, beta, tau)
    sse, beta, tau = best
    return {"b0": beta[0], "b1": beta[1], "b2": beta[2], "tau": tau,
            "rmse": float(np.sqrt(sse / len(t)))}


def fit_svensson(tenors, zero, tau1_grid=None, tau2_grid=None) -> dict:
    """Fit Svensson by grid search over (tau1, tau2) with OLS betas; tau2 > tau1."""
    t = np.asarray(tenors, float)
    y = np.asarray(zero, float)
    g1 = np.linspace(0.25, 8.0, 40) if tau1_grid is None else np.asarray(tau1_grid, float)
    g2 = np.linspace(0.5, 20.0, 40) if tau2_grid is None else np.asarray(tau2_grid, float)
    best = None
    for tau1 in g1:
        f1, f2 = _loadings(t, tau1)
        for tau2 in g2:
            if tau2 <= tau1:
                continue
            _, h2 = _loadings(t, tau2)
            X = np.column_stack([np.ones_like(t), f1, f2, h2])
            beta, *_ = np.linalg.lstsq(X, y, rcond=None)
            sse = float(np.sum((y - X @ beta) ** 2))
            if best is None or sse < best[0]:
                best = (sse, beta, tau1, tau2)
    sse, beta, tau1, tau2 = best
    return {"b0": beta[0], "b1": beta[1], "b2": beta[2], "b3": beta[3],
            "tau1": tau1, "tau2": tau2, "rmse": float(np.sqrt(sse / len(t)))}
