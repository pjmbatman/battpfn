"""Real-cell records: loading, physical-plausibility cleaning (QC) and prediction starts.

Physical-plausibility rules (the same for every dataset; applied when qc=True, as in every evaluation of the paper):
  Feature cycles (F1-F4): a cycle's summary features and Q(V) curves are treated as missing if its charge or discharge
    is absent or zero (<= 1 % of Q_ref), its discharge capacity exceeds Q_ref by more than 10 %, its coulombic efficiency
    lies outside 0.80-1.05, its energy efficiency is above 1, or its mean discharge voltage is not below the mean charge
    voltage. The capacity label of the cycle is kept.
  Label (L1-L4): capacities <= 1 % or > 110 % of Q_ref are missing (L1, L2); isolated spikes that deviate from a rolling
    median of 21 cycles by more than 0.03 are removed (L3); a capacity recovery larger than known reversible recovery
    (an upward jump > 0.10 after 5 EFC to SOH >= 0.80) truncates the lifetime record at the dip that precedes it (L4).
  Cell: a cell is removed only if no early observation window or lifetime label remains after cleaning.
"""
import glob, json
import numpy as np

H_EFC = [5, 10, 20, 40, 80, 160, 320, 640, 1280, 2560]     # candidate observation windows used by the QC cell rule (EFC)
SCALARS = ["Qd", "EE", "Vd_mean", "Vc_mean", "t_cv_frac", "dT_max", "ir30", "relax1", "relax2"]
QC_EPS, QC_QMAX, QC_CE = 0.01, 1.10, (0.80, 1.05)
QC_JUMP, QC_JUMP_EFC, QC_NWIN = 0.10, 5.0, 3
QC_EXCLUDED = {}                                    # cell name -> reason (cells removed by the QC cell rule)
QC_STATS = {"cells": 0, "feat_cycles": 0, "feat_bad": 0, "excluded": 0}


def qc_feature_ok(z, qref):
    """F1-F4 on the stored feature cycles, from the raw stored values."""
    Qd, Qc, EE, Vd, Vc = (np.asarray(z[k], np.float64) for k in ("Qd", "Qc", "EE", "Vd_mean", "Vc_mean"))
    with np.errstate(invalid="ignore", divide="ignore"):
        ce = EE * Vc / Vd
        return (np.isfinite(Qd) & np.isfinite(Qc) & (Qd > QC_EPS * qref) & (Qc > QC_EPS * qref) & ~(Qd > QC_QMAX * qref)
                & np.isfinite(ce) & (ce >= QC_CE[0]) & (ce <= QC_CE[1])
                & np.isfinite(EE) & (EE <= 1.0) & np.isfinite(Vd) & np.isfinite(Vc) & (Vd < Vc))


def clean_soh(s, win=21, tol=0.03):
    """Drop isolated spikes of the capacity label (check-up cycles, logging glitches, end-of-test artefacts) that deviate
    from the rolling median of the win values centred on each cycle by more than tol."""
    s = np.asarray(s, np.float64).copy()
    n = len(s)
    if n < 5:
        return s
    h = win // 2
    pad = np.concatenate([np.full(h, np.nan), s, np.full(h, np.nan)])
    from numpy.lib.stride_tricks import sliding_window_view
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        med = np.nanmedian(sliding_window_view(pad, win), axis=1)
    bad = np.abs(s - med) > tol
    s[bad] = np.nan
    return s


def qc_label(Q, qref, efc_all):
    """L1, L2 before the spike filter (L3); L4 after it."""
    s = np.asarray(Q, np.float64) / qref
    with np.errstate(invalid="ignore"):
        s = np.where(np.isfinite(s) & (s > QC_EPS) & ~(s > QC_QMAX), s, np.nan)
    s = clean_soh(s)
    f = np.where(np.isfinite(s) & (efc_all >= QC_JUMP_EFC))[0]
    if len(f) > 1:
        v = s[f]
        hit = np.where((np.diff(v) > QC_JUMP) & (v[1:] >= 0.80))[0]
        if len(hit):
            t = hit[0] + 1
            s = s.copy(); s[f[np.where(v[:t] < v[t] - QC_JUMP)[0][0]]:] = np.nan
    return s


class _Curve:
    """Row view into a (B, J, G) float16 array, returned as float64 / qref on access (saves memory)."""
    __slots__ = ("a", "i", "s")

    def __init__(self, a, i, qref):
        self.a, self.i, self.s = a, i, 1.0 / qref

    def __getitem__(self, j):
        return self.a[self.i, j].astype(np.float64) * self.s


def real_cells(root, datasets, full_dod_only=True, meta_fixes=None, qc=True):
    """Load the processed real cells root/<dataset>/*.npz (scripts/01_prepare_real_cells.py).
    meta_fixes: {cell name: {meta key: corrected value}} applied to the stored meta before the DoD filter.
    qc: apply the physical-plausibility rules of the module docstring (True for every evaluation)."""
    cells = []
    for ds in datasets:
        for f in sorted(glob.glob(f"{root}/{ds}/*.npz")):
            z = np.load(f); meta = json.loads(str(z["meta"]))
            if meta_fixes and meta.get("name") in meta_fixes:
                meta.update(meta_fixes[meta["name"]])
            if full_dod_only and meta["dod"] < 0.999:
                continue
            qref = meta["q_ref"]
            Q = z["Qd_all"]
            efc_all = np.concatenate([[0.0], np.nancumsum(Q)[:-1]]) / qref
            sel = z["sel"]
            if qc:
                ok = qc_feature_ok(z, qref)
                soh_base = clean_soh(Q / qref)              # label before QC: defines the candidate windows
                soh_all = qc_label(Q, qref, efc_all)
            else:
                soh_all = clean_soh(Q / qref)
            cyc = {"efc": efc_all[sel], "soh": soh_all[sel], "efc_all": efc_all, "soh_all": soh_all}
            for k in SCALARS:
                cyc[k] = z[k].astype(np.float64)
            cyc["Qd"] = soh_all[sel]
            cyc["Qdis_v"] = z["Qdis_v"].astype(np.float64) / qref
            cyc["Qch_v"] = z["Qch_v"].astype(np.float64) / qref
            e = slice(1, 8)
            if qc:
                for k in SCALARS:
                    if k != "Qd": cyc[k][~ok] = np.nan     # cyc["Qd"] is the (cleaned) label: kept
                cyc["Qdis_v"][~ok] = np.nan; cyc["Qch_v"][~ok] = np.nan
                cyc["qc_ok"] = ok; cyc["soh_base"] = soh_base[sel]
                iv = np.where(ok)[0]; iv = iv[iv >= 1][:7]
                if len(iv): e = iv                          # c_ch / c_dis from valid cycles only
                QC_STATS["cells"] += 1; QC_STATS["feat_cycles"] += len(ok); QC_STATS["feat_bad"] += int((~ok).sum())
            m = dict(V_min=meta["V_min"], V_max=meta["V_max"], T_amb_K=meta["T_amb_C"] + 273.15,
                     c_ch=float(np.nanmedian(z["c_ch_eff"][e])), c_dis=float(np.nanmedian(z["c_dis_eff"][e])),
                     group=f"{ds}|{meta['family']}", family=meta["family"], dataset=ds, name=meta["name"], dod=meta["dod"])
            if qc:
                hb = horizons({"cyc": {"efc": cyc["efc"], "soh": cyc["soh_base"]}})
                if len(hb) and not len(horizons({"cyc": {"efc": cyc["efc"], "soh": cyc["soh"], "qc_ok": ok,
                                                           "soh_base": cyc["soh_base"]}})):
                    QC_EXCLUDED[meta["name"]] = "QC: no evaluable window/label"; QC_STATS["excluded"] += 1
                    continue
            cells.append(dict(cyc=cyc, meta=m))
    return cells


def horizons(cell, soh_min=0.85, max_n=6):
    """Candidate observation windows of a cell (indices into the stored cycles), used by the QC cell rule.
    With QC fields: candidates from the label before QC, then the window (W) and label (Y) rules."""
    efc, soh = cell["cyc"]["efc"], cell["cyc"]["soh"]
    ok = cell["cyc"].get("qc_ok")
    if ok is not None:
        base = cell["cyc"]["soh_base"]
        cand, seen = [], set()
        for e in H_EFC:
            j = np.where(efc >= e)[0]
            if len(j) == 0:
                break
            j = int(j[0])
            if not np.isfinite(base[j]):
                continue
            if base[j] < soh_min or j >= len(efc) - 2:
                break
            if j not in seen:
                seen.add(j); cand.append((e, j))
        cand = sorted(cand, key=lambda x: x[1])[:max_n]
        vj = np.where(ok)[0]; hs = []
        for e, j in cand:
            win = vj[efc[vj] <= efc[j] * 1.0001]
            if (len(win) and efc[win[0]] <= e and len(win) >= QC_NWIN and np.any(efc[win] >= e / 2)
                    and np.sum(np.isfinite(soh[j + 1:])) >= 2):
                hs.append(j)
        return hs
    hs = []
    for e in H_EFC:
        j = np.where(efc >= e)[0]
        if len(j) == 0:
            break
        j = int(j[0])
        if not np.isfinite(soh[j]):
            continue
        if soh[j] < soh_min or j >= len(efc) - 2:
            break
        hs.append(j)
    return sorted(set(hs))[:max_n]


def horizons_hset(cell, hset, soh_min=0.85, reasons=None):
    """Fixed prediction starts. For each h in hset (EFC, increasing): the record up to h = the stored cycles with
    EFC <= h (x 1.0001); j = the last such cycle. Accepted iff a cycle with EFC <= h exists, SOH(j) >= soh_min (the scan
    stops at the first h below soh_min), the record continues after h (j < n - 2) and, with QC, the window up to j holds
    >= 3 valid cycles, its first valid cycle is <= h, one valid cycle is >= h / 2, and >= 2 finite labels follow j.
    Two h with the same j keep the first only. Returns [(h, j)]; reasons (dict, optional) collects the drop reason per h."""
    efc, soh = np.asarray(cell["cyc"]["efc"], float), cell["cyc"]["soh"]
    ok = cell["cyc"].get("qc_ok")
    lab = cell["cyc"]["soh_base"] if ok is not None else soh
    vj = np.where(ok)[0] if ok is not None else None
    out, seen, stop = [], set(), None
    for e in sorted(float(x) for x in hset):
        def drop(r):
            if reasons is not None: reasons[e] = r
        if stop is not None:
            drop(stop); continue
        idx = np.where(efc <= e * 1.0001)[0]
        if not len(idx):
            drop("starts_after"); continue
        j = int(idx[-1])
        if not np.isfinite(lab[j]):
            drop("nan"); continue
        if lab[j] < soh_min:
            stop = "soh"; drop("soh"); continue
        if j >= len(efc) - 2:
            stop = "short"; drop("short"); continue
        if vj is not None:
            win = vj[efc[vj] <= efc[j] * 1.0001]
            if not (len(win) and efc[win[0]] <= e and len(win) >= QC_NWIN and np.any(efc[win] >= e / 2)
                    and np.sum(np.isfinite(soh[j + 1:])) >= 2):
                drop("window"); continue
        if j in seen:
            drop("same_cycle"); continue
        seen.add(j); out.append((e, j))
    return out
