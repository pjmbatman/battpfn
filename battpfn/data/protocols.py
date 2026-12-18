"""Cycling protocol of each real cell, extracted from its raw current and voltage.

Per early cycle (index 1..8): charge block -> up to 3 CC stages (C-rate, charged capacity at the switch) + CV hold at the
observed top voltage until the observed cut-off current; rests after charge and after discharge; discharge CC stages and
the observed bottom voltage. The protocol of a cell is the most common one among its early cycles (check-up cycles differ).
The result is written to data/real/protocols.json by scripts/01_prepare_real_cells.py.
"""
import collections, glob, json, os, tempfile, zipfile
import numpy as np

from ..safe_pickle import load

THR = 0.02     # |I| / Qnom below this = rest


def runs(mask):
    """[start, end) index pairs of True runs."""
    d = np.diff(np.concatenate([[0], mask.astype(int), [0]]))
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))


def longest(mask, t, gap_h=2 / 60, other=None):
    """longest run of mask; runs separated by a gap < gap_h are merged unless the gap contains `other` (opposite current)."""
    rs = runs(mask)
    if not rs: return None
    merged = [list(rs[0])]
    for a, b in rs[1:]:
        e0 = merged[-1][1]
        if t[a] - t[e0 - 1] < gap_h and (other is None or not other[e0:a].any()): merged[-1][1] = b
        else: merged.append([a, b])
    return max(merged, key=lambda r: t[r[1] - 1] - t[r[0]])


def merge_pieces(pieces):
    """[current, dq, q_end] pieces -> merge near-equal neighbours, then the closest adjacent pairs, to at most 3 stages."""
    pieces = [list(x) for x in pieces]
    i = 0
    while i < len(pieces) - 1:
        if abs(pieces[i][0] - pieces[i + 1][0]) < 0.05 * max(pieces[i][0], pieces[i + 1][0]):
            a_, b_ = pieces[i], pieces[i + 1]; w = a_[1] + b_[1]
            pieces[i] = [(a_[0] * a_[1] + b_[0] * b_[1]) / w, w, b_[2]]; del pieces[i + 1]
        else: i += 1
    while len(pieces) > 3:
        j_ = int(np.argmin([abs(pieces[k][0] - pieces[k + 1][0]) for k in range(len(pieces) - 1)]))
        a_, b_ = pieces[j_], pieces[j_ + 1]; w = a_[1] + b_[1]
        pieces[j_] = [(a_[0] * a_[1] + b_[0] * b_[1]) / w, w, b_[2]]; del pieces[j_ + 1]
    return pieces


def cycle_protocol(t, I, V):
    ch, dis = longest(I > THR, t, 20 / 60, I < -THR), longest(I < -THR, t, 2 / 60, I > THR)
    if ch is None or dis is None: return None
    a, b = ch; tc, Ic, Vc = t[a:b], I[a:b], V[a:b]
    V_top = float(np.max(Vc))
    dt = np.diff(tc, append=tc[-1]); qc = np.cumsum(Ic * dt)
    # CC pieces = constant-current runs while the voltage is below the CV level (anywhere in the charge, also after an
    # intermediate CV hold); a stage ends where its current steps down. Stage end = cumulative charge at that point.
    below = Vc < V_top - 0.006
    pieces = []
    for ra, rb in runs(below):
        seg0 = ra
        for k in range(ra + 1, rb + 1):
            if k == rb or abs(Ic[k] - np.median(Ic[seg0:k])) > 0.06 * max(np.max(Ic), 1e-6):
                dq = float(np.sum(Ic[seg0:k] * dt[seg0:k]))
                if dq > 0.01 and (tc[k - 1] - tc[seg0]) > 0.5 / 60:
                    pieces.append([float(np.median(Ic[seg0:k])), dq, float(qc[k - 1])])
                seg0 = k
    if not pieces:
        pieces = [[float(np.median(Ic)), float(qc[-1]), float(qc[-1])]]
    pieces = merge_pieces(pieces)
    cc_I = [x[0] for x in pieces]
    c_ch = cc_I + [cc_I[-1]] * (3 - len(cc_I))
    e_ch = ([x[2] for x in pieces[:-1]] + [9.0] * 3)[:3]
    last_cc_end = int(np.where(below)[0][-1]) + 1 if below.any() else 0
    k_cv = min(last_cc_end, len(tc) - 1)
    cv_h = float(tc[-1] - tc[k_cv]) if k_cv < len(tc) - 1 else 0.0
    c_cut = float(np.min(Ic[k_cv:])) if cv_h > 1 / 60 else 99.0
    a2, b2 = dis
    Id = -I[a2:b2]; Vd = V[a2:b2]; td = t[a2:b2]
    V_bot = float(np.min(Vd))
    # discharge CC stages (same rule as the charge): constant-current pieces above the cut-off voltage
    ddt = np.diff(td, append=td[-1]); qd = np.cumsum(Id * ddt)
    dp = []
    for ra, rb in runs(Vd > V_bot + 0.006):
        seg0 = ra
        for k in range(ra + 1, rb + 1):
            if k == rb or abs(Id[k] - np.median(Id[seg0:k])) > 0.06 * max(np.max(Id), 1e-6):
                dq = float(np.sum(Id[seg0:k] * ddt[seg0:k]))
                if dq > 0.01 and (td[k - 1] - td[seg0]) > 0.5 / 60:
                    dp.append([float(np.median(Id[seg0:k])), dq, float(qd[k - 1])])
                seg0 = k
    if not dp:
        dp = [[float(np.median(Id[Id > 0.5 * np.max(Id)])), float(qd[-1]), float(qd[-1])]]
    dp = merge_pieces(dp)
    c_dst = [x[0] for x in dp]; c_dis = c_dst[-1]
    e_dis = ([x[2] for x in dp[:-1]] + [9.0] * 3)[:3]
    c_dst = (c_dst[:-1] + [c_dis] * (4 - len(c_dst)))[:3] if len(c_dst) < 3 else c_dst
    # CV hold at the bottom voltage (current decays at V_bot): duration and cut-off current
    above_d = Vd > V_bot + 0.006
    k_d = int(np.where(above_d)[0][-1]) + 1 if above_d.any() else 0
    cvd_h = float(td[-1] - td[k_d]) if k_d < len(td) - 1 else 0.0
    c_cut_d = float(np.min(Id[k_d:])) if (cvd_h > 1 / 60 and np.min(Id[k_d:]) < 0.7 * c_dis) else 99.0
    # rests (zero current) right after charge and right after discharge (cyclic within the record)
    rest = np.abs(I) <= THR
    def rest_after(end):
        r = 0.0; k = end
        while k < len(t) - 1 and rest[k]: r += t[k + 1] - t[k]; k += 1
        if k >= len(t) - 1:                   # wrap to the start of the record
            k = 0
            while k < len(t) - 1 and rest[k]: r += t[k + 1] - t[k]; k += 1
        return float(r)
    return dict(stepdown=1.0, kind="multistep" if len(cc_I) > 1 else "cccv", c_ch=[round(x, 3) for x in c_ch], e_ch=[round(x, 3) for x in e_ch],
                c_cut=round(c_cut, 3), c_dis=round(c_dis, 3), c_cut_d=round(c_cut_d, 3), cvd_h=round(cvd_h, 3), c_dis_st=[round(x, 3) for x in c_dst], e_dis=[round(x, 3) for x in e_dis], t_rest1=round(rest_after(b), 4), t_rest2=round(rest_after(b2), 4),
                V_max=round(V_top, 3), V_min=round(V_bot, 3), cv_h=round(cv_h, 3))


def _extract_one(args):
    zpath, member, name = args
    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as td:
        with zipfile.ZipFile(zpath) as z:
            p = z.extract(member, td)
        try:
            d = load(p)
        except Exception:
            return name, None
    Q = float(d["nominal_capacity_in_Ah"])
    cyc = [c for c in d["cycle_data"] if c.get("voltage_in_V") is not None and len(c["voltage_in_V"]) > 5]
    protos = []
    for c in cyc[1:9]:
        t = np.asarray(c["time_in_s"], float); t = (t - t[0]) / 3600
        try:
            pr = cycle_protocol(t, np.asarray(c["current_in_A"], float) / Q, np.asarray(c["voltage_in_V"], float))
        except Exception:
            pr = None
        if pr: protos.append(pr)
    if not protos: return name, None
    # same aggregation as tools/extract_protocol.py:one()
    key = lambda pr: (tuple(round(x, 1) for x in pr["c_dis_st"]), round(pr["c_dis"], 1), tuple(round(x, 1) for x in pr["c_ch"]))
    mode = collections.Counter(key(p) for p in protos).most_common(1)[0][0]
    sel = [p for p in protos if key(p) == mode]
    out = dict(sel[len(sel) // 2]); out["n_cycles_used"] = len(sel)
    for k in ("c_cut", "c_cut_d", "V_max", "V_min"):
        out[k] = float(np.median([p[k] for p in sel]))
    for k in ("t_rest1", "t_rest2"):
        v = np.array([p[k] for p in protos]); pos = v[v > 0]
        out[k] = float(np.median(pos)) if len(pos) >= max(1, 0.25 * len(v)) else 0.0
    T = [np.nanmedian(np.asarray(c["temperature_in_C"], float)) for c in cyc[1:9]
         if c.get("temperature_in_C") is not None and len(c["temperature_in_C"]) > 5]
    out["T_cell_med"] = float(np.nanmedian(T)) if len(T) and np.isfinite(T).any() else None
    out["meta_protocol"] = dict(charge=d.get("charge_protocol"), discharge=d.get("discharge_protocol"))
    return name, out


def extract_protocols(raw_dir, real_dir, datasets, out_path, nproc=8):
    """Extract the protocol of every processed cell real_dir/<ds>/*.npz from raw_dir/<ds>.zip; resumable (out_path)."""
    from multiprocessing import Pool
    jobs = []
    for ds in datasets:
        zp = os.path.join(raw_dir, f"{ds}.zip")
        if not os.path.exists(zp):
            print(f"  {ds}: {zp} not found, skipped"); continue
        with zipfile.ZipFile(zp) as z:
            members = {os.path.basename(m)[:-4]: m for m in z.namelist() if m.endswith(".pkl")}
        for f in sorted(glob.glob(os.path.join(real_dir, ds, "*.npz"))):
            n = os.path.basename(f)[:-4]
            if n in members: jobs.append((zp, members[n], n))
    res = json.load(open(out_path)) if os.path.exists(out_path) else {}
    jobs = [j for j in jobs if j[2] not in res]
    print("protocol jobs", len(jobs), flush=True)
    with Pool(nproc) as pool:
        for k, (name, pr) in enumerate(pool.imap_unordered(_extract_one, jobs)):
            res[name] = pr
            if k % 50 == 0:
                print(f"  {k}/{len(jobs)} {name}", flush=True)
                json.dump(res, open(out_path, "w"), indent=0)
    json.dump(res, open(out_path, "w"), indent=0)
    print("protocols:", sum(v is not None for v in res.values()), "/", len(res))
    return res
