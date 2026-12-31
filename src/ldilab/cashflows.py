"""Present value, duration, convexity and key-rate sensitivities of a cash-flow stream.

Everything is bump-and-reprice on a `Curve`, so the same code works for any cash
flows (bond, pension liability, hedge) and any curve shape.

Sign convention: DV01 and key-rate DV01 are quoted as the FALL in present value
for a +1bp rise in rates, so a long bond has a positive DV01.
"""
from __future__ import annotations

import numpy as np

from .curves import Curve

ONE_BP = 1e-4


def pv(curve: Curve, times, amounts) -> float:
    t = np.asarray(times, float)
    a = np.asarray(amounts, float)
    return float(np.sum(a * curve.discount(t)))


def macaulay_duration(curve: Curve, times, amounts) -> float:
    """PV-weighted average time of the cash flows (Macaulay duration)."""
    t = np.asarray(times, float)
    a = np.asarray(amounts, float)
    w = a * curve.discount(t)
    return float(np.sum(t * w) / np.sum(w))


def effective_duration(curve: Curve, times, amounts, bump: float = ONE_BP) -> float:
    """-(1/PV) dPV/dy for a parallel shift of the zero curve (central difference)."""
    p0 = pv(curve, times, amounts)
    up = pv(curve.shifted(bump), times, amounts)
    dn = pv(curve.shifted(-bump), times, amounts)
    return float(-(up - dn) / (2 * bump * p0))


def convexity(curve: Curve, times, amounts, bump: float = ONE_BP) -> float:
    """(1/PV) d2PV/dy2 for a parallel shift (central second difference)."""
    p0 = pv(curve, times, amounts)
    up = pv(curve.shifted(bump), times, amounts)
    dn = pv(curve.shifted(-bump), times, amounts)
    return float((up + dn - 2 * p0) / (bump ** 2 * p0))


def dv01(curve: Curve, times, amounts) -> float:
    """Fall in PV for a +1bp parallel rise in zero rates."""
    up = pv(curve.shifted(ONE_BP), times, amounts)
    dn = pv(curve.shifted(-ONE_BP), times, amounts)
    return float(-(up - dn) / 2)


def key_rate_weights(node_tenors, keys) -> np.ndarray:
    """Triangular (piecewise-linear) bump profiles, one row per key tenor.

    Row k equals 1 at keys[k], falls linearly to 0 at the neighbouring keys and is
    flat beyond the first/last key. The rows sum to 1 at every tenor, so bumping all
    key rates by 1bp is identical to a 1bp parallel shift.
    """
    nodes = np.asarray(node_tenors, float)
    keys = np.asarray(keys, float)
    W = np.empty((len(keys), len(nodes)))
    for k in range(len(keys)):
        e = np.zeros(len(keys))
        e[k] = 1.0
        W[k] = np.interp(nodes, keys, e)
    return W


def key_rate_dv01(curve: Curve, times, amounts, keys) -> np.ndarray:
    """Per-bucket DV01: fall in PV for a +1bp bump of that key rate (triangular bump)."""
    W = key_rate_weights(curve.tenors, keys)
    out = np.empty(len(W))
    for k, w in enumerate(W):
        up = pv(curve.shifted(ONE_BP * w), times, amounts)
        dn = pv(curve.shifted(-ONE_BP * w), times, amounts)
        out[k] = -(up - dn) / 2
    return out
