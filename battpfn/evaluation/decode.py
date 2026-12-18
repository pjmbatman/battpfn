"""Decoding of the predictive distribution and proper scores.

The network gives, for every SOH level s the query has not reached, the distribution of y = log(T_s / h). From
P(SOH(t) <= s) = P(T_s <= t) the SOH quantiles at any future EFC t follow; the EOL is T_0.80.
"""
import numpy as np
import torch

from ..tokens import LV
from ..model import NL


def eol(efc, soh, thr=0.8):
    """EFC at which the SOH record first reaches thr (linear between the bracketing cycles); NaN if never."""
    ok = np.isfinite(soh); efc, soh = efc[ok], soh[ok]
    i = np.where(soh <= thr)[0]
    if len(i) == 0:
        return np.nan
    i = i[0]
    if i == 0:
        return efc[0]
    return float(np.interp(thr, [soh[i], soh[i - 1]], [efc[i], efc[i - 1]]))


def soh_quantile(P, levels, anchor, alpha):
    """P[k] = P(SOH <= levels[k]) for levels decreasing; returns s with P(SOH <= s) = alpha (linear between levels)."""
    s_prev, p_prev = anchor, 1.0
    for s, p in zip(levels, P):
        if s >= anchor:
            continue
        if p < alpha:
            return s_prev + (s - s_prev) * (p_prev - alpha) / max(p_prev - p, 1e-9)
        s_prev, p_prev = s, p
    return levels[-1] - 0.005


def crossing_cdf_grid(model, lg, h, seen, n=384):
    """Processed crossing-time CDFs on a dense EFC grid: F[g, l] = P(T_l <= t_g) with observed levels set to 1 and the
    same monotone-in-level fix as the evaluation (np.minimum.accumulate). t_g = h * exp(y_g), y_g in (0, top border]."""
    top = float(model.borders[-1])
    y = np.concatenate([np.geomspace(1e-5, 1e-1, n // 4, endpoint=False), np.linspace(0.1, top, n - n // 4)])
    yt = torch.as_tensor(y, device=lg.device, dtype=torch.float32)
    F = model.cdf(lg[None, :, :].expand(len(y), -1, -1), yt[:, None].expand(-1, NL)).cpu().numpy()
    F[:, seen] = 1.0
    F = np.minimum.accumulate(F, axis=1)
    F = np.maximum.accumulate(F, axis=0)                       # guard: non-decreasing in t
    return h * np.exp(y), F


def soh_quantiles(Pk, efc_k, h, anchor, tgrid, Fgrid, alphas, levels=None):
    """SOH quantiles at future EFCs efc_k (K,) from Pk[k, l] = P(SOH(t_k) <= levels[l]).
    Below the first level s1 < anchor: identical to soh_quantile (linear between levels).
    Between the anchor and s1 (the first band): instead of spreading P(SOH > s1) uniformly over [s1, anchor] (which
    puts the median half a band below the anchor even when no fade is expected), the path from the anchor at h to s1 at
    the crossing time T1 is taken as linear in EFC, so P(SOH(t) <= s) = F1(h + (t - h)(anchor - s1)/(anchor - s)) and
    the alpha-quantile is  s = anchor - (anchor - s1)(t - h)/(T1_alpha - h)  with T1_alpha the alpha-quantile of T1.
    Mass that never crosses s1 sits at the anchor. The predictive distribution is supported on SOH <= anchor.
    Returns (K, len(alphas))."""
    levels = LV if levels is None else levels
    out = np.array([[soh_quantile(p, levels, anchor, a) for a in alphas] for p in Pk])
    below = np.where(levels < anchor)[0]
    if not len(below):
        return out
    i1 = below[0]; s1 = levels[i1]; g = anchor - s1
    F1 = Fgrid[:, i1]
    for j, a in enumerate(alphas):
        m = Pk[:, i1] < a
        if not m.any():
            continue
        if a > F1[-1]:
            out[m, j] = anchor
            continue
        k0 = int(np.searchsorted(F1, a, side="left"))           # first grid index with F1 >= a
        if k0 == 0:
            Ta = tgrid[0]
        else:
            f0, f1 = F1[k0 - 1], F1[k0]
            Ta = tgrid[k0 - 1] + (tgrid[k0] - tgrid[k0 - 1]) * (a - f0) / max(f1 - f0, 1e-12)
        s = anchor - g * (efc_k[m] - h) / max(Ta - h, 1e-9)
        out[m, j] = np.clip(s, s1, anchor)
    return out


# Censoring-aware EOL scores. The model's EOL predictive is a bar distribution of y = log(T80 / h): density
# uniform inside each bin, so F(y) is piecewise linear between the bin borders (PFN.cdf), 0 below the first border and 1
# above the last. The integrals below are exact for that F.
def _sq_int(z, F, lo, hi, upper):
    """Integral over [lo, hi] of F(y)^2 (upper False) or (1 - F(y))^2 (upper True); F linear between the knots z, constant
    outside (np.interp clamps). Exact: on a segment where F goes linearly from a to b, int F^2 = len (a^2 + ab + b^2) / 3."""
    if not hi > lo: return 0.0
    zz = np.unique(np.r_[z[(z > lo) & (z < hi)], lo, hi])
    G = np.interp(zz, z, F); G = 1.0 - G if upper else G
    a, b = G[:-1], G[1:]
    return float(np.sum(np.diff(zz) * (a * a + a * b + b * b)) / 3.0)


def _bar_cdf_knots(borders, p):
    p = np.clip(np.asarray(p, float), 0, None); F = np.r_[0.0, np.cumsum(p)]
    return np.asarray(borders, float), F / F[-1]


def crps_bar(borders, p, y):
    """CRPS(F, y) = int (F(z) - 1{y <= z})^2 dz = int_{-inf}^{y} F^2 + int_{y}^{inf} (1 - F)^2 (Gneiting & Raftery 2007, eq. 20)."""
    z, F = _bar_cdf_knots(borders, p)
    return _sq_int(z, F, min(z[0], y), y, False) + _sq_int(z, F, y, max(z[-1], y), True)


def crps_bar_cens(borders, p, c):
    """CRPS of a right-censored observation (only Y > c is known): int_{-inf}^{c} F(z)^2 dz, i.e. the CRPS integrand restricted to
    the region the observation determines (1{Y <= z} = 0 for every z <= c). Equal to the threshold-weighted CRPS with weight
    w(z) = 1{z <= c} (Gneiting & Ranjan 2011, JBES 29:411) and to the censored part of the Survival-CRPS (Avati et al. 2020,
    UAI, 'Countdown regression'). Labelled rows get the full CRPS (crps_bar)."""
    z, F = _bar_cdf_knots(borders, p)
    return _sq_int(z, F, min(z[0], c), c, False)
