"""Stylised defined-benefit pension scheme with a leveraged LDI hedge.

What it models
--------------
* Liabilities: expected pension payments from a few cohorts (Gompertz survival),
  split into a FIXED-nominal part and an INFLATION-LINKED part (valued on the real curve).
* Hedge: a portfolio of zero-coupon gilts and index-linked gilts at key tenors, sized
  so that the bucket-by-bucket DV01 equals `hedge_ratio` x the liabilities' DV01.
* Leverage: the hedge is held in a repo-funded 'LDI fund'. Fund NAV = hedge MV - repo debt.
* Collateral waterfall (daily): when NAV falls so that leverage = MV/NAV breaches a
  trigger, the fund calls for cash to restore the target leverage. The scheme pays from
  (1) its cash buffer, then (2) by selling growth assets (haircut, optional settlement
  delay). Whatever cannot be paid is cured by the fund FORCE-SELLING gilts, which cuts the
  hedge. Optional price-impact feedback turns forced sales into higher yields (doom loop).
* Optional haircut step-up: the lender's required cushion rises with recent volatility, so
  calls can grow even when yields stop moving (leave `haircut_vol_ref=None` to switch off).

Everything is vectorised over paths, so a single historical replay (n=1) and a
10,000-path Monte Carlo use identical code.

This is a teaching/portfolio model, not a calibrated representation of any real scheme
or fund. See docs/assumptions.md.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from .cashflows import ONE_BP, key_rate_weights

# ----------------------------------------------------------------------------
# Liabilities
# ----------------------------------------------------------------------------


@dataclass(frozen=True)
class Cohort:
    age: float          # current age
    members: float
    pension_pa: float   # annual pension per member, today's money
    retire_age: float   # payments start when member reaches this age (== age if already retired)


def gompertz_survival(age, t, a: float = 1.8e-5, g: float = 0.10):
    """P(alive at age+t | alive at age) for hazard mu(x) = a exp(g x).

    S = exp(-(a/g) e^{g age} (e^{g t} - 1)). Parameters give mu(65)~1.2%, mu(85)~8.9%,
    i.e. roughly realistic but NOT a mortality table (use CMI tables in real work).
    """
    age = np.asarray(age, float)
    t = np.asarray(t, float)
    return np.exp(-(a / g) * np.exp(g * age) * (np.exp(g * t) - 1.0))


@dataclass(frozen=True)
class Liabilities:
    times: np.ndarray    # payment times in years (year-end)
    nominal: np.ndarray  # fixed-money payments
    real: np.ndarray     # inflation-linked payments in today's money

    def scaled(self, k: float) -> "Liabilities":
        return Liabilities(self.times, self.nominal * k, self.real * k)


DEFAULT_COHORTS = (
    Cohort(age=72, members=6000, pension_pa=9000, retire_age=72),
    Cohort(age=65, members=4000, pension_pa=8000, retire_age=65),
    Cohort(age=50, members=7000, pension_pa=5000, retire_age=65),
)


def build_liabilities(cohorts=DEFAULT_COHORTS, horizon: int = 60, real_share: float = 0.7) -> Liabilities:
    t = np.arange(1, horizon + 1, dtype=float)
    total = np.zeros_like(t)
    for c in cohorts:
        paying = (c.age + t) >= c.retire_age
        total += c.members * c.pension_pa * gompertz_survival(c.age, t) * paying
    return Liabilities(t, total * (1 - real_share), total * real_share)


# ----------------------------------------------------------------------------
# Scheme: valuation + hedge design
# ----------------------------------------------------------------------------


def _interp_matrix(nodes, times):
    nodes = np.asarray(nodes, float)
    W = np.empty((len(times), len(nodes)))
    for j in range(len(nodes)):
        e = np.zeros(len(nodes))
        e[j] = 1.0
        W[:, j] = np.interp(times, nodes, e)
    return W


@dataclass(frozen=True)
class Hedge:
    keys_nom: np.ndarray
    face_nom: np.ndarray    # face amount of zero-coupon gilt maturing at each key
    keys_real: np.ndarray
    face_real: np.ndarray   # face amount (today's money) of zero-coupon linker at each key


class Scheme:
    def __init__(self, liab: Liabilities, nom_tenors, real_tenors, keys_nom, keys_real):
        self.liab = liab
        self.nom_tenors = np.asarray(nom_tenors, float)
        self.real_tenors = np.asarray(real_tenors, float)
        self.keys_nom = np.asarray(keys_nom, float)
        self.keys_real = np.asarray(keys_real, float)
        self.Wn = _interp_matrix(self.nom_tenors, liab.times)
        self.Wr = _interp_matrix(self.real_tenors, liab.times)
        self.idx_n = np.array([int(np.argmin(np.abs(self.nom_tenors - k))) for k in self.keys_nom])
        self.idx_r = np.array([int(np.argmin(np.abs(self.real_tenors - k))) for k in self.keys_real])
        if not np.allclose(self.nom_tenors[self.idx_n], self.keys_nom):
            raise ValueError("nominal key tenors must be curve nodes")
        if not np.allclose(self.real_tenors[self.idx_r], self.keys_real):
            raise ValueError("real key tenors must be curve nodes")

    # -- valuation (zn: (n, Nn), zr: (n, Nr), shift: scalar or (n,)) --
    def liab_value(self, zn, zr, shift=0.0):
        shift = np.broadcast_to(np.asarray(shift, float), (zn.shape[0],))[:, None]
        t = self.liab.times
        dn = np.exp(-(zn @ self.Wn.T + shift) * t)
        dr = np.exp(-(zr @ self.Wr.T + shift) * t)
        return dn @ self.liab.nominal + dr @ self.liab.real

    def hedge_value(self, h: Hedge, zn, zr, shift=0.0):
        shift = np.broadcast_to(np.asarray(shift, float), (zn.shape[0],))[:, None]
        vn = np.exp(-(zn[:, self.idx_n] + shift) * h.keys_nom) @ h.face_nom
        vr = np.exp(-(zr[:, self.idx_r] + shift) * h.keys_real) @ h.face_real
        return vn + vr

    def hedge_dv01(self, h: Hedge, zn, zr):
        """Fall in hedge value per +1bp parallel rise (analytic: sum F DF T)."""
        dn = np.exp(-zn[:, self.idx_n] * h.keys_nom) * h.keys_nom @ h.face_nom
        dr = np.exp(-zr[:, self.idx_r] * h.keys_real) * h.keys_real @ h.face_real
        return (dn + dr) * ONE_BP

    # -- key-rate DV01 of the liabilities, nominal and real separately --
    def liab_key_dv01(self, zn0, zr0):
        zn0, zr0 = zn0.reshape(1, -1), zr0.reshape(1, -1)
        Wn = key_rate_weights(self.nom_tenors, self.keys_nom)
        Wr = key_rate_weights(self.real_tenors, self.keys_real)
        dn = np.array([-(self.liab_value(zn0 + ONE_BP * w, zr0)[0]
                         - self.liab_value(zn0 - ONE_BP * w, zr0)[0]) / 2 for w in Wn])
        dr = np.array([-(self.liab_value(zn0, zr0 + ONE_BP * w)[0]
                         - self.liab_value(zn0, zr0 - ONE_BP * w)[0]) / 2 for w in Wr])
        return dn, dr

    def design_hedge(self, zn0, zr0, hedge_ratio: float = 1.0) -> Hedge:
        """Zero-coupon hedge whose bucket DV01s equal hedge_ratio x liability bucket DV01s."""
        zn0, zr0 = np.asarray(zn0, float).ravel(), np.asarray(zr0, float).ravel()
        dn, dr = self.liab_key_dv01(zn0, zr0)
        dfn = np.exp(-zn0[self.idx_n] * self.keys_nom)
        dfr = np.exp(-zr0[self.idx_r] * self.keys_real)
        face_n = hedge_ratio * dn / (self.keys_nom * dfn * ONE_BP)
        face_r = hedge_ratio * dr / (self.keys_real * dfr * ONE_BP)
        return Hedge(self.keys_nom, face_n, self.keys_real, face_r)

    @classmethod
    def calibrated(cls, liab_raw, nom_tenors, real_tenors, zn0, zr0, target_value,
                   keys_nom=(2, 5, 10, 15, 20, 25, 30, 40),
                   keys_real=(5, 10, 15, 20, 25, 30, 40)):
        """Scale the liability cash flows so their present value equals target_value."""
        tmp = cls(liab_raw, nom_tenors, real_tenors, keys_nom, keys_real)
        v = tmp.liab_value(np.asarray(zn0, float).reshape(1, -1),
                           np.asarray(zr0, float).reshape(1, -1))[0]
        return cls(liab_raw.scaled(target_value / v), nom_tenors, real_tenors, keys_nom, keys_real)


# ----------------------------------------------------------------------------
# Collateral waterfall simulation
# ----------------------------------------------------------------------------


@dataclass(frozen=True)
class LDIParams:
    funding_ratio0: float = 1.00      # assets / liabilities at t=0
    hedge_ratio: float = 1.00         # hedge DV01 / liability DV01, per bucket
    lev_target: float = 3.0           # hedge MV / fund NAV at inception and after recaps
    lev_trigger: float = 5.0          # recap call when leverage exceeds this
    lev_release: float = 2.0          # cash released to the scheme when leverage falls below this
    buffer_bp: float = 150.0          # scheme's cash buffer, expressed as bp of yield rise it can fund
    growth_haircut: float = 0.02      # loss on selling growth assets under stress
    growth_settle_days: int = 0       # days before growth-asset sale proceeds arrive
    impact_bp_per_bn: float = 0.0     # yield rise (bp) per GBP bn of forced gilt sales (feedback)
    impact_decay: float = 0.8         # daily decay of the cumulative price-impact shift
    # Haircut step-up (lender raises the cushion it demands when markets get volatile).
    # None = off (cushion fixed). Otherwise the cushion is multiplied by
    #   m_t = clip(vol_t / haircut_vol_ref, 1, haircut_max_mult),
    # where vol_t is an EWMA of the hedge's daily return (calm-market level = haircut_vol_ref).
    haircut_vol_ref: float | None = None
    haircut_max_mult: float = 2.0
    haircut_vol_lambda: float = 0.8   # EWMA memory (0.8 ~ 5 trading days)


def initial_state(scheme: Scheme, zn0, zr0, p: LDIParams):
    zn0 = np.asarray(zn0, float).reshape(1, -1)
    zr0 = np.asarray(zr0, float).reshape(1, -1)
    L0 = scheme.liab_value(zn0, zr0)[0]
    hedge = scheme.design_hedge(zn0[0], zr0[0], p.hedge_ratio)
    H0 = scheme.hedge_value(hedge, zn0, zr0)[0]
    nav0 = H0 / p.lev_target
    c0 = p.buffer_bp * scheme.hedge_dv01(hedge, zn0, zr0)[0]
    a0 = p.funding_ratio0 * L0
    g0 = a0 - nav0 - c0
    return dict(L0=L0, hedge=hedge, H0=H0, nav0=nav0, c0=c0, a0=a0, g0=g0)


def simulate_ldi(scheme: Scheme, zn: np.ndarray, zr: np.ndarray, p: LDIParams,
                 growth_returns: np.ndarray | None = None) -> dict:
    """Run the daily waterfall.

    zn : (T+1, n, Nn) nominal zero rates (decimals); zr : (T+1, n, Nr) real zero rates.
    growth_returns : optional (T+1, n) daily returns on growth assets (default 0).
    Returns dict of (T+1, n) arrays.
    """
    T1, n, _ = zn.shape
    st = initial_state(scheme, zn[0, 0], zr[0, 0], p)
    if st["g0"] < -1e-6:
        raise ValueError(f"Buffer + fund equity exceed total assets (growth assets = {st['g0']:.0f})")
    hedge = st["hedge"]
    d = int(p.growth_settle_days)
    hc = p.growth_haircut

    NAV = np.full(n, st["nav0"])
    D = np.full(n, st["H0"] - st["nav0"])
    C = np.full(n, st["c0"])
    G = np.full(n, max(st["g0"], 0.0))
    s = np.ones(n) if st["H0"] > 0 else np.zeros(n)   # no hedge -> no fund to wipe out
    shift = np.zeros(n)
    pend = np.zeros((n, max(d, 1)))
    gr = np.zeros((T1, n)) if growth_returns is None else growth_returns

    keys = ["L", "A", "FR", "H", "NAV", "lev", "C", "G", "call", "paid_cash", "paid_growth",
            "forced", "s", "wiped", "shift_bp", "hc_mult", "cushion"]
    rec = {k: np.zeros((T1, n)) for k in keys}

    def record(t, L, H, call, pc, pg, forced, wiped, m):
        A = G + C + np.maximum(NAV, 0) + (pend.sum(axis=1) if d > 0 else 0)
        rec["L"][t], rec["A"][t], rec["FR"][t] = L, A, A / L
        rec["H"][t], rec["NAV"][t] = H, NAV
        rec["lev"][t] = np.where(NAV > 0, H / np.maximum(NAV, 1e-12), np.nan)
        rec["C"][t], rec["G"][t] = C, G
        rec["call"][t], rec["paid_cash"][t], rec["paid_growth"][t] = call, pc, pg
        rec["forced"][t], rec["s"][t], rec["wiped"][t] = forced, s, wiped
        rec["shift_bp"][t] = shift / ONE_BP
        rec["hc_mult"][t] = m
        rec["cushion"][t] = m / p.lev_trigger        # equity the lender demands, as a share of gilt MV

    L0 = scheme.liab_value(zn[0], zr[0])
    Hu_prev = scheme.hedge_value(hedge, zn[0], zr[0])
    stepup = p.haircut_vol_ref is not None
    vol = np.full(n, p.haircut_vol_ref if stepup else 0.0)
    m = np.ones(n)
    record(0, L0, s * Hu_prev, 0 * L0, 0 * L0, 0 * L0, 0 * L0, 0 * L0, m)

    wiped_flag = np.zeros(n)
    for t in range(1, T1):
        if d > 0:                                   # growth-sale proceeds arriving today
            C = C + pend[:, 0]
            pend[:, :-1] = pend[:, 1:]
            pend[:, -1] = 0.0
        G = G * (1.0 + gr[t])

        L = scheme.liab_value(zn[t], zr[t], shift)
        Hu = scheme.hedge_value(hedge, zn[t], zr[t], shift)
        H = s * Hu
        NAV = H - D

        # lender's cushion: scales with recent volatility if haircut step-up is on
        if stepup:
            safe = np.where(Hu_prev > 0, Hu_prev, 1.0)
            ret = np.where(Hu_prev > 0, Hu / safe - 1.0, 0.0)
            vol = np.sqrt(p.haircut_vol_lambda * vol ** 2 + (1 - p.haircut_vol_lambda) * ret ** 2)
            m = np.clip(vol / p.haircut_vol_ref, 1.0, p.haircut_max_mult)
        Hu_prev = Hu
        trig, targ, relv = p.lev_trigger / m, p.lev_target / m, p.lev_release / m

        # (a) fund wiped out: NAV <= 0 -> positions closed, scheme loses its equity
        wipe = (s > 0) & (NAV <= 0)
        forced = np.where(wipe, H, 0.0)
        s = np.where(wipe, 0.0, s)
        wiped_flag = np.maximum(wiped_flag, wipe.astype(float))
        H = np.where(wipe, 0.0, H)
        D = np.where(wipe, 0.0, D)
        NAV = np.where(wipe, 0.0, NAV)

        # (b) recapitalisation call
        lev = np.where(NAV > 0, H / np.maximum(NAV, 1e-12), 0.0)
        call_mask = (s > 0) & (lev > trig)
        need = np.where(call_mask, H / targ - NAV, 0.0)
        pay_c = np.minimum(need, C)
        C = C - pay_c
        rem = need - pay_c
        gross = np.minimum(rem / (1 - hc), G)       # growth assets sold (face value)
        G = G - gross
        proceeds = gross * (1 - hc)
        if d == 0:
            pay_g = proceeds
        else:
            pay_g = np.zeros(n)
            pend[:, d - 1] += proceeds              # cash arrives d days later
        paid = pay_c + pay_g
        NAV = NAV + paid
        D = D - paid                                # recap cash repays repo

        # (c) still breached -> fund force-sells gilts back to target leverage
        lev2 = np.where(NAV > 0, H / np.maximum(NAV, 1e-12), 0.0)
        force = (s > 0) & (lev2 > trig)
        H_new = np.where(force, NAV * targ, H)
        X = H - H_new
        s = np.where(force & (H > 0), s * H_new / np.where(H > 0, H, 1.0), s)
        D = D - X
        H = H_new
        forced = forced + X

        # (d) release excess cash when leverage has fallen a long way
        lev3 = np.where(NAV > 0, H / np.maximum(NAV, 1e-12), np.inf)
        rel = (s > 0) & (NAV > 0) & (lev3 < relv)
        excess = np.where(rel, NAV - H / targ, 0.0)
        C = C + excess
        D = D + excess
        NAV = NAV - excess

        # (e) price-impact feedback into next day's curves
        shift = p.impact_decay * shift + p.impact_bp_per_bn * ONE_BP * forced / 1e9

        record(t, L, H, need, pay_c, pay_g, forced, wiped_flag.copy(), m)

    rec["initial"] = st
    return rec


def survived(rec: dict) -> np.ndarray:
    """True for paths where no gilts were force-sold and the fund was never wiped out."""
    return (rec["forced"].sum(axis=0) <= 1e-6) & (rec["wiped"][-1] == 0)


def min_buffer_bp(scheme: Scheme, zn, zr, p: LDIParams, hi: float | None = None, tol: float = 1.0):
    """Smallest cash buffer (bp of yield rise) that avoids any forced gilt sale along zn/zr.

    Bisection; survival is monotone in the buffer because extra cash only ever pays calls.
    Returns np.inf if even the largest affordable buffer is not enough.
    """
    st = initial_state(scheme, zn[0, 0], zr[0, 0], replace(p, buffer_bp=0.0))
    dv01 = scheme.hedge_dv01(st["hedge"], zn[0, 0].reshape(1, -1), zr[0, 0].reshape(1, -1))[0]
    cap = (st["a0"] - st["nav0"]) / dv01 * 0.999    # growth assets must stay >= 0
    hi = cap if hi is None else min(hi, cap)

    def ok(b):
        return bool(survived(simulate_ldi(scheme, zn, zr, replace(p, buffer_bp=b)))[0])

    if not ok(hi):
        return np.inf
    lo = 0.0
    if ok(lo):
        return 0.0
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        lo, hi = (lo, mid) if ok(mid) else (mid, hi)
    return hi


# ----------------------------------------------------------------------------
# Monte Carlo path generation from historical curve changes
# ----------------------------------------------------------------------------


def make_paths(zn0, zr0, changes, horizon, n, block, rng, scale: float = 1.0):
    """Bootstrap n curve paths of `horizon` days. changes: (days, Nn+Nr) daily zero-rate changes."""
    from .simulation import block_bootstrap_paths

    Nn = len(zn0)
    d = block_bootstrap_paths(changes, horizon, n, block, rng, scale)   # (H, n, N)
    cum = np.concatenate([np.zeros((1, n, d.shape[2])), np.cumsum(d, axis=0)], axis=0)
    zn = np.asarray(zn0)[None, None, :] + cum[:, :, :Nn]
    zr = np.asarray(zr0)[None, None, :] + cum[:, :, Nn:]
    return zn, zr
