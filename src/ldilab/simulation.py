"""Monte Carlo tools: a Vasicek short-rate model (with a closed-form check) and a
historical block-bootstrap of whole-curve changes (used for LDI stress runs)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


# --------------------------------------------------------------------------
# Vasicek: dr = kappa (theta - r) dt + sigma dW
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class Vasicek:
    kappa: float
    theta: float
    sigma: float
    r0: float

    def zcb_price(self, T: float) -> float:
        """Closed-form price of a zero-coupon bond paying 1 at T."""
        k, th, s = self.kappa, self.theta, self.sigma
        B = (1 - np.exp(-k * T)) / k
        lnA = (th - s ** 2 / (2 * k ** 2)) * (B - T) - s ** 2 * B ** 2 / (4 * k)
        return float(np.exp(lnA - B * self.r0))

    def simulate(self, T: float, steps: int, n: int, rng: np.random.Generator,
                 antithetic: bool = True) -> np.ndarray:
        """Exact-transition simulation; returns array (steps+1, n) of short rates."""
        dt = T / steps
        k, th, s = self.kappa, self.theta, self.sigma
        decay = np.exp(-k * dt)
        sd = s * np.sqrt((1 - np.exp(-2 * k * dt)) / (2 * k))
        half = n // 2 if antithetic else n
        r = np.empty((steps + 1, n))
        r[0] = self.r0
        for i in range(steps):
            z = rng.standard_normal(half)
            if antithetic:
                z = np.concatenate([z, -z])
                if len(z) < n:  # odd n
                    z = np.append(z, rng.standard_normal())
            r[i + 1] = th + (r[i] - th) * decay + sd * z
        return r

    def mc_zcb_price(self, T: float, steps: int, n: int, rng: np.random.Generator):
        """Monte Carlo price E[exp(-int r dt)] (trapezoid integral); returns (price, std error)."""
        r = self.simulate(T, steps, n, rng)
        dt = T / steps
        integral = dt * (r[:-1] + r[1:]).sum(axis=0) / 2
        disc = np.exp(-integral)
        return float(disc.mean()), float(disc.std(ddof=1) / np.sqrt(len(disc)))


# --------------------------------------------------------------------------
# Historical curve-change bootstrap and PCA
# --------------------------------------------------------------------------
def block_bootstrap_paths(changes: np.ndarray, horizon: int, n: int, block: int,
                          rng: np.random.Generator, scale: float = 1.0) -> np.ndarray:
    """Resample daily curve changes in contiguous blocks.

    changes : (days, nodes) historical daily changes in zero rates (decimals)
    returns : (horizon, n, nodes) daily changes for n simulated paths

    Blocks keep short-run momentum/volatility clustering that i.i.d. resampling
    destroys; `scale` multiplies all shocks (e.g. 1.5 for a 'stressed vol' run).
    """
    days = changes.shape[0]
    if block > days:
        raise ValueError("block longer than history")
    n_blocks = int(np.ceil(horizon / block))
    starts = rng.integers(0, days - block + 1, size=(n, n_blocks))
    out = np.empty((horizon, n, changes.shape[1]))
    for j in range(n_blocks):
        lo, hi = j * block, min((j + 1) * block, horizon)
        for off in range(hi - lo):
            out[lo + off] = changes[starts[:, j] + off]
    return out * scale


def pca(changes: np.ndarray, n_components: int = 3):
    """PCA of curve changes. Returns (explained_variance_ratio, loadings[n_components, nodes])."""
    x = changes - changes.mean(axis=0)
    cov = np.cov(x, rowvar=False)
    vals, vecs = np.linalg.eigh(cov)
    order = np.argsort(vals)[::-1]
    vals, vecs = vals[order], vecs[:, order]
    return vals[:n_components] / vals.sum(), vecs[:, :n_components].T
