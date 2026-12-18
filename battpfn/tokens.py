"""Cell-level representation: one row per cell, tokens = [static], [3 early-cycle snapshots], [20 SOH-level crossings], [now].

Level token s: T_s = first EFC at which the irreversible degradation envelope (running minimum of SOH) reaches s, with the
cycle-summary feature vector of the stored cycle at that crossing. The same code runs on virtual and real cells.
"""
import warnings
import numpy as np

LV = np.round(np.arange(0.99, 0.795, -0.01), 2)          # 20 SOH levels, 0.99 ... 0.80
TIMES = np.array([20.0, 40.0, 80.0])                      # EFC of the early-cycle snapshot tokens
# Per-cycle feature vector: 16 scalar descriptors + the Legendre coefficients P_0..P_7 of the discharge and charge curve
# changes dQ(v*) = Q_n(v*) - Q_ref(v*) on the normalised voltage grid v* in [0, 1] (c_n = (2n+1) mean_v dQ(v) P_n(2v - 1);
# NaN if fewer than 40 valid grid points).
N_LEG = 8
NF = 16 + 2 * N_LEG                                       # 32 cycle features
NS = 21                                                   # static vector

FEAT_NAMES = ["soh", "EE", "dVd", "dVc", "t_cv", "log_ir_ratio", "relax1", "relax2", "dT_max",
              "dQ_mean", "dQ_logvar", "dQ_min", "pk1_shift", "pk1_logh", "pk2_shift", "pk2_logh"] + \
             [f"qd_L{n}" for n in range(N_LEG)] + [f"qc_L{n}" for n in range(N_LEG)]


def _legendre_coefs(dQ):
    """(J, 64) curve differences -> (J, N_LEG) Legendre coefficients over v* in [0, 1] (NaN-aware)."""
    from numpy.polynomial import legendre as _L
    x = 2 * np.linspace(0.02, 0.98, dQ.shape[1]) - 1
    Pn = np.stack([_L.legval(x, np.eye(N_LEG)[n]) for n in range(N_LEG)])          # (N_LEG, G)
    fin = np.isfinite(dQ); cnt = fin.sum(1)
    with np.errstate(all="ignore"):
        c = (np.where(fin, dQ, 0.0) @ Pn.T) / np.maximum(cnt, 1)[:, None] * (2 * np.arange(N_LEG) + 1)[None]
    c[cnt < 40] = np.nan
    return c.astype(np.float32)


def crossings(efc, soh):
    """First-passage EFC of the running-min envelope at each level (nan if not reached); end EFC."""
    ok = np.isfinite(soh) & np.isfinite(efc)
    e, s = efc[ok], np.minimum.accumulate(soh[ok])
    T = np.full(len(LV), np.nan)
    if len(e) < 2:
        return T, (e[-1] if len(e) else np.nan)
    for i, l in enumerate(LV):
        j = np.searchsorted(-s, -l)                       # first index with s <= l (s non-increasing)
        if j >= len(s):
            break
        T[i] = e[0] if j == 0 else e[j - 1] + (e[j] - e[j - 1]) * (s[j - 1] - l) / max(s[j - 1] - s[j], 1e-9)
    return T, e[-1]


def _dqdv(Q):
    """|dQ/dv*| on the v* grid (Q is discharge capacity vs v*, decreasing in v*), lightly smoothed."""
    d = -np.gradient(Q)
    k = np.array([0.25, 0.5, 0.25])
    return np.convolve(np.nan_to_num(d), k, mode="same")


def _peaks(d):
    i = [j for j in range(1, len(d) - 1) if d[j] >= d[j - 1] and d[j] >= d[j + 1] and d[j] > 0.0]
    i = sorted(sorted(i, key=lambda j: -d[j])[:2])
    while len(i) < 2:
        i.append(i[-1] if i else len(d) // 2)
    return i


def cycle_features(cyc, dVw):
    """(J, NF) features for every stored cycle; reference = first cycle with a valid Q(v*) curve."""
    soh = np.asarray(cyc["soh"], float); J = len(soh)
    Qv = np.asarray(cyc["Qdis_v"][:], float) if not isinstance(cyc["Qdis_v"], np.ndarray) else cyc["Qdis_v"].astype(float)
    good = np.where(np.isfinite(Qv).sum(1) > 40)[0]
    j0 = int(good[0]) if len(good) else 0
    g = lambda k: np.asarray(cyc[k], float) if k in cyc else np.full(J, np.nan)
    Vd, Vc, ir = g("Vd_mean"), g("Vc_mean"), g("ir30")
    ref = lambda a: a[j0] if np.isfinite(a[j0]) else np.nanmedian(a[:5]) if np.isfinite(a[:5]).any() else np.nan
    F = np.full((J, NF), np.nan, np.float32)
    F[:, 0] = soh; F[:, 1] = g("EE")
    F[:, 2] = (Vd - ref(Vd)) / dVw; F[:, 3] = (Vc - ref(Vc)) / dVw
    F[:, 4] = g("t_cv_frac")
    ir0 = ref(ir)
    with np.errstate(all="ignore"):
        F[:, 5] = np.where((ir > 0) & (ir0 > 0), np.log(ir / ir0), np.nan)
    F[:, 6], F[:, 7], F[:, 8] = g("relax1"), g("relax2"), g("dT_max")
    if len(good):
        Q0 = Qv[j0]; d0 = _dqdv(Q0); p0 = _peaks(d0)
        dQ = Qv - Q0[None]
        cnt = np.isfinite(dQ).sum(1); ok = cnt >= 20
        with np.errstate(all="ignore"), warnings.catch_warnings():       # rows without a curve give NaN
            warnings.simplefilter("ignore", RuntimeWarning)
            F[:, 9] = np.where(ok, np.nanmean(dQ, 1), np.nan)
            F[:, 10] = np.where(ok, np.log10(np.nanvar(dQ, 1) + 1e-10), np.nan)
            F[:, 11] = np.where(ok, np.nanmin(np.where(np.isfinite(dQ), dQ, np.inf), 1), np.nan)
        D = -np.gradient(np.nan_to_num(Qv), axis=1)
        D = np.concatenate([D[:, :1], 0.25 * D[:, :-2] + 0.5 * D[:, 1:-1] + 0.25 * D[:, 2:], D[:, -1:]], 1)
        for k, p in enumerate(p0):
            lo, hi = max(0, p - 5), min(D.shape[1], p + 6)
            jj = lo + np.argmax(D[:, lo:hi], 1)
            F[:, 12 + 2 * k] = np.where(ok, (jj - p) / D.shape[1], np.nan)
            F[:, 13 + 2 * k] = np.where(ok, np.log(np.maximum(D[np.arange(J), jj], 1e-6) / max(d0[p], 1e-6)), np.nan)
    for k0, key in ((16, "Qdis_v"), (16 + N_LEG, "Qch_v")):
        if key not in cyc: continue
        Q = cyc[key]; Q = np.asarray(Q[:], float) if not isinstance(Q, np.ndarray) else Q.astype(float)
        ok = np.where(np.isfinite(Q).sum(1) > 40)[0]
        if not len(ok): continue
        F[:, k0:k0 + N_LEG] = _legendre_coefs(Q - Q[ok[0]][None])
    return F, j0


def static_vector(cyc, meta, F, j0):
    Qv = cyc["Qdis_v"]; Q0 = np.asarray(Qv[j0], float)
    d0 = _dqdv(Q0); p0 = _peaks(d0)
    tot = np.nanmax(Q0) if np.isfinite(Q0).any() else np.nan
    vg = np.linspace(0.02, 0.98, len(Q0)); okq = np.isfinite(Q0)
    frac = [float(np.interp(v, vg[okq], Q0[okq]) / tot) if okq.sum() > 10 and np.isfinite(tot) and tot > 0 and vg[okq].min() <= v else np.nan
            for v in (0.25, 0.5, 0.75)]
    g = lambda k: float(np.asarray(cyc[k], float)[j0]) if k in cyc else np.nan
    ir = g("ir30")
    v = [meta["V_min"], meta["V_max"], np.log(max(meta["c_ch"], 1e-3)), np.log(max(meta["c_dis"], 1e-3)), meta.get("dod", 1.0),
         1000.0 / meta["T_amb_K"], g("Vd_mean"), g("Vc_mean"), g("EE"), np.log(ir) if ir > 0 else np.nan, g("relax1"), g("relax2"),
         g("t_cv_frac"), g("dT_max"), p0[0] / len(d0), p0[1] / len(d0), np.log(max(d0[p0[0]], 1e-6)), np.log(max(d0[p0[1]], 1e-6)), *frac]
    return np.array(v, np.float32)


def cell_table(cell):
    """Everything the sampler / evaluator needs for one cell."""
    cyc, meta = cell["cyc"], cell["meta"]
    dVw = meta["V_max"] - meta["V_min"]
    F, j0 = cycle_features(cyc, dVw)
    efc_f = np.asarray(cyc["efc"], float)                         # feature grid
    efc_d = np.asarray(cyc.get("efc_all", cyc["efc"]), float)     # dense label grid (real) or same (synthetic)
    soh_d = np.asarray(cyc.get("soh_all", cyc["soh"]), float)
    T, end = crossings(efc_d, soh_d)
    okf = np.isfinite(efc_f) & np.isfinite(F[:, 0])
    def feat_at(e):
        idx = np.where(okf & (efc_f <= e * 1.0001))[0]
        return F[idx[-1]] if len(idx) else np.full(NF, np.nan, np.float32)
    def feat_after(e):                                            # stored cycle at/after a crossing (nearest in log)
        idx = np.where(okf)[0]
        if not len(idx):
            return np.full(NF, np.nan, np.float32)
        k = idx[np.argmin(np.abs(np.log1p(efc_f[idx]) - np.log1p(e)))]
        return F[k]
    FL = np.stack([feat_after(t) if np.isfinite(t) else np.full(NF, np.nan, np.float32) for t in T])
    FT = np.stack([feat_at(e) if e <= end else np.full(NF, np.nan, np.float32) for e in TIMES])
    return dict(T=T.astype(np.float32), end=np.float32(end), FL=FL.astype(np.float32), FT=FT.astype(np.float32),
                FC=F[okf].astype(np.float32), efc_c=efc_f[okf].astype(np.float32),
                S=static_vector(cyc, meta, F, j0), group=meta["group"], family=meta.get("family", ""))
