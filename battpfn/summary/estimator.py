"""Design-balanced estimates with a two-stage cluster bootstrap.

Every score is first averaged over the episodes of a query cell, then over the query cells of a design, then over the
designs (design-balanced mean), so that designs with many cells do not dominate. The 95 % confidence interval comes from
a two-stage cluster bootstrap: designs are resampled, then query cells within each resampled design (2,000 resamples).
The random generator is reseeded for every estimate, so each number is reproducible on its own.
"""
import numpy as np
import pandas as pd

B_BOOT = 2000


def _finite(df, col):
    return df[np.isfinite(df[col].astype(float))]


def boot(df, col, B=B_BOOT, seed=0):
    """Design-balanced mean of col with its two-stage cluster bootstrap 95 % CI."""
    d = _finite(df, col)
    if not len(d): return dict(est=np.nan, lo=np.nan, hi=np.nan, nG=0, nC=0)
    rng = np.random.default_rng(seed)
    per = [x.groupby("q")[col].mean().values for _, x in d.groupby("group")]
    est = float(np.mean([p.mean() for p in per]))
    M = np.stack([p[rng.integers(0, len(p), (B, len(p)))].mean(1) for p in per])      # (designs, B)
    gi = rng.integers(0, len(per), (B, len(per)))
    bs = M[gi, np.arange(B)[:, None]].mean(1)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return dict(est=est, lo=float(lo), hi=float(hi), nG=len(per), nC=int(sum(len(p) for p in per)))


def boot_draws(df, col, B=B_BOOT, seed=0):
    """As boot, returning the estimate and the B bootstrap draws (used to pool use cases)."""
    d = _finite(df, col)
    if not len(d): return np.nan, None
    rng = np.random.default_rng(seed)
    per = [x.groupby("q")[col].mean().values for _, x in d.groupby("group")]
    M = np.stack([p[rng.integers(0, len(p), (B, len(p)))].mean(1) for p in per])
    gi = rng.integers(0, len(per), (B, len(per)))
    return float(np.mean([p.mean() for p in per])), M[gi, np.arange(B)[:, None]].mean(1)


def gb_mean(d, col):
    """Design-balanced mean without CI."""
    d = _finite(d, col)
    if not len(d): return np.nan
    return float(d.groupby(["group", "q"])[col].mean().groupby(level=0).mean().mean())


def _wmedian_sorted(v, W):
    """Weighted median of sorted values v for each weight row of W: mean of the lower and upper weighted median."""
    c = np.cumsum(np.atleast_2d(W), 1); half = 0.5 * c[:, -1:]; tol = 1e-9 * c[:, -1:]
    return 0.5 * (v[np.argmax(c >= half - tol, 1)] + v[np.argmax(c > half + tol, 1)])


def boot_median_draws(df, col, B=B_BOOT, seed=0):
    """Design-balanced median of col: weighted median with row weight 1 / (designs x query cells of the design x episodes
    of the cell), and B draws of the same two-stage cluster bootstrap. B = 0: estimate only."""
    d = _finite(df, col)
    if not len(d): return np.nan, None
    v = d[col].values.astype(float); o = np.argsort(v, kind="mergesort"); v = v[o]
    g = d.group.values[o]; cq = np.array([f"{a}\x00{b}" for a, b in zip(g, d.q.values[o])])
    gk, gi = np.unique(g, return_inverse=True); ck, ci = np.unique(cq, return_inverse=True)
    nG, nCell = len(gk), len(ck)
    nR = np.bincount(ci, minlength=nCell).astype(float)
    cg = np.zeros(nCell, int); cg[ci] = gi
    nC = np.bincount(cg, minlength=nG).astype(float)
    est = float(_wmedian_sorted(v, 1.0 / (nG * nC[gi] * nR[ci]))[0])
    if not B: return est, None
    rng = np.random.default_rng(seed); ar = np.arange(B)[:, None]
    CC = np.zeros((B, nCell))
    for j in range(nG):
        cells = np.where(cg == j)[0]
        np.add.at(CC, (ar, cells[rng.integers(0, len(cells), (B, len(cells)))]), 1.0)
    GC = np.zeros((B, nG)); np.add.at(GC, (ar, rng.integers(0, nG, (B, nG))), 1.0)
    W = GC[:, gi] * CC[:, ci] / (nG * nC[gi] * nR[ci])
    return est, _wmedian_sorted(v, W)


def gb_median(d, col):
    return boot_median_draws(d, col, 0)[0]


def panel_rows(df, use_case, ks):
    """Episodes of one panel: query cells with at least max(ks) eligible reference cells, scored at every k in ks; the
    k = 0 episode of a (query, prediction start) is kept once and only where k > 0 episodes exist. key = episode id."""
    d = df[(df.case == use_case) & (df.kmax >= max(ks)) & df.k.isin(ks)]
    k0 = d[d.k == 0].drop_duplicates(["q", "jh"])
    pos = d[d.k > 0]
    if len(pos):
        qj = set(zip(pos.q, pos.jh)); k0 = k0[[t in qj for t in zip(k0.q, k0.jh)]]
    d = pd.concat([k0, pos], ignore_index=True)
    d["key"] = [f"{q}|{jh}" if k == 0 else f"{q}|{r}|{jh}" for q, r, jh, k in zip(d.q, d.rep, d.jh, d.k)]
    return d


def add_derived(d):
    """Per-episode derived scores: share pessimistic, gain over k = 0 (same query and start), absolute log EOL error and
    the censoring-aware EOL scores.

    An episode is 'labelled' if the record reaches SOH 0.8 after h, 'censored' if it ends above SOH 0.8 at c > h:
      crps_eol_ca    labelled: exact CRPS of log(EOL / h); censored: int_{-inf}^{log(c/h)} F(z)^2 dz
      eol_cov_cens   censored: P(q10 <= EOL <= q90 | EOL > c) under the model's own F
      eol_cov_ca     labelled: the coverage indicator; censored: eol_cov_cens
    """
    d = d.copy()
    d["pess"] = (d.bias < 0).astype(float)
    k0 = d[d.k == 0].set_index(["q", "jh"]).pfn_mae
    d["gain"] = [k0.get((q, jh), np.nan) - m if k > 0 else np.nan for q, jh, m, k in zip(d.q, d.jh, d.pfn_mae, d.k)]
    if "eol_lerr" in d: d["eol_alerr"] = d.eol_lerr.abs()
    if {"eol_Fc", "crps_eol_x", "crps_eol_cens"} <= set(d.columns):
        cens = d.eol_Fc.notna().values; Fc = d.eol_Fc.clip(0, 1).values; lab = d.eol_cov80.notna().values
        with np.errstate(divide="ignore", invalid="ignore"):
            ec = np.where(Fc >= 0.9, 0.0, np.clip(0.9 - np.maximum(Fc, 0.1), 0, None) / (1 - Fc))
        d["eol_cov_cens"] = np.where(cens, ec, np.nan)
        d["eol_cov_ca"] = np.where(lab, d.eol_cov80.values, d.eol_cov_cens.values)
        d["crps_eol_ca"] = np.where(d.crps_eol_x.notna().values, d.crps_eol_x.values, d.crps_eol_cens.values)
        d["eol_cens_share"] = np.where(lab | cens, cens.astype(float), np.nan)
        d["eol_cens_beyond_q90"] = np.where(cens, (Fc >= 0.9).astype(float), np.nan)
    return d
