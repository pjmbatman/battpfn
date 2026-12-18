"""Data of Fig 6 (uncertainty and information): recompute the record-derived numbers of figures/fig6/data.json.

  inputs  <records>/eval/battpfn_s0/{manufacturing,formation,current,temperature}.json   (evaluation records, BattPFN seed 0)
          <records>/figures/fig6/data.json                     (shipped data file of the figure)
  output  --check: comparison with the shipped file; --out D: D/data.json with the recomputed values

Recomputed from the evaluation records (BattPFN, seed 0; SOH scored against the irreversible degradation envelope):
  b  the h x k grid (h = 10, 100 EFC; k = 0, 2, 4): EOL 80 % range (exponential of the design-balanced mean of
     log(q90 / q10)), SOH 80 % width, SOH 80 % coverage and log-EOL CRPS with 95 % CIs and per-use-case estimates, and the
     counts of episodes, query cells and designs. The four use cases (manufacturing variation, formation change, current
     profile change, temperature change) have equal weight: mean of the four design-balanced estimates, CI from the mean of
     their bootstrap draws (two-stage cluster bootstrap, B = 2,000, seed 0). Rows per use case: query cells with a set of
     four reference cells (panel rows k <= 4); one fixed set of query cells and reference draws with episodes at both
     starts, so that a cell changes only through h and k. k = 1 (manufacturing variation and formation change only, not
     pooled): the per-use-case EOL range and log-EOL CRPS.
  c  reliability at h = 10 EFC, k = 2 on the same rows: observed coverage of the central EOL intervals at the nominal levels
     0.1 ... 0.9 (from the 19 stored log-EOL quantiles of each episode), the SOH coverage at the nominal level 0.8 (the
     records' 80 % coverage) and the counts of episodes and query cells.
  a  the percentile of the example cell's SOH error and EOL error among the manufacturing-variation episodes with the same
     k and a query SOH at h in the same band (k = 0, 1, 2, 4), and the k = 0 scores of the example, which are evaluation
     episodes themselves.
Stays as shipped (model runs on the example cell, not evaluation records): the SOH bands and EOL densities of panel a, the
scores of its k > 0 episodes (its own reference order) and the k = 8 percentiles (k-extension records); the SOH coverage of
panel c at nominal levels other than 0.8 (19-quantile SOH replays of the k = 2 episodes).
Rounding: the figure's data file holds estimates, CIs and scores rounded to 5 decimals and percentiles to 1 decimal.
"""
import json, sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import datacheck                                                           # noqa: E402
from battpfn.summary.estimator import boot_draws, panel_rows               # noqa: E402

CASES = ("manufacturing", "formation", "current", "temperature")
WITH_K1 = ("manufacturing", "formation")                                   # use cases with a k = 1 reference set
HN, KS, K_REL, H_REL = (10, 100), (0, 2, 4), 2, 10
COLS = ("eol_w80", "width80", "cov80", "crps_eol", "eol_cov80", "crps_soh")
NOMINAL = tuple(round(0.1 * i, 1) for i in range(1, 10))
QI = {p: (int(round((1 - p) / 2 / 0.05)) - 1, int(round((1 + p) / 2 / 0.05)) - 1) for p in NOMINAL}   # eol_lq19 indices
BINS = [{"id": ">0.98", "lo": 0.98, "hi": None}, {"id": "0.96–0.98", "lo": 0.96, "hi": 0.98},
        {"id": "0.93–0.96", "lo": 0.93, "hi": 0.96}, {"id": "0.90–0.93", "lo": 0.90, "hi": 0.93},
        {"id": "0.85–0.90", "lo": 0.85, "hi": 0.90}]
ENV = ("pfn_mae", "cov80", "bias", "crps_soh")


def load(records, uc):
    """Panel rows (k <= 4) of one use case, SOH scores against the envelope label."""
    d = pd.DataFrame(json.loads((records / "eval" / "battpfn_s0" / f"{uc}.json").read_text())["rec"])
    d = d[d.case == uc].copy()
    d["h"] = d.h.astype(float)
    for c in ENV: d[c] = d["env_" + c]
    for c in ("eol_w80", "eol_cov80", "width80", "crps_eol", "true_eol", "eol_ape"): d[c] = pd.to_numeric(d[c], errors="coerce")
    d = panel_rows(d, uc, (0, 1, 2, 4) if uc in WITH_K1 else (0, 2, 4))
    d["hn"] = [int(round(h)) for h in d.h]
    return d


def fixed_set(a, uc):
    """Query cells whose k = 0 episodes cover both starts, and their (query, draw) sequences at k = 2 that do."""
    full = lambda x, unit: {u for u, s in x.groupby(unit).hn if set(s) >= set(HN)}
    q0 = full(a[a.k == 0], "q"); qr2 = {u for u in full(a[a.k == 2], ["q", "rep"]) if u[0] in q0}
    qs = q0 & {q for q, _ in qr2}; qr = {u for u in qr2 if u[0] in qs}
    for k in ((1, 4) if uc in WITH_K1 else (4,)):
        cov = full(a[a.k == k], ["q", "rep"]); assert qr <= cov, ("a reference sequence misses a start", uc, k)
    return qs, qr


def pooled(xs, col):
    r = [boot_draws(x, col) for x in xs]
    bs = np.mean([dr for _, dr in r], 0)
    out = dict(est=float(np.mean([e for e, _ in r])), lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)),
               per_case=[float(e) for e, _ in r])
    if col == "eol_w80":                                                   # range = exp(mean log range)
        out = {k: (np.exp(v) if k != "per_case" else [float(np.exp(x)) for x in v]) for k, v in out.items()}
    return out


def put_present(fd, panel, path, value, digits=None):
    """Put the parts of value that the shipped file holds (it keeps only what the page draws)."""
    try:
        old = fd.get(*path)
    except (KeyError, IndexError, TypeError):
        return
    if isinstance(value, dict):
        for k, v in value.items():
            if isinstance(old, dict) and k in old: put_present(fd, panel, path + (k,), v, digits)
    else:
        fd.put(panel, path, value, digits=digits)


def compute(records, fd):
    AV = {uc: load(records, uc) for uc in CASES}
    FIX = {uc: fixed_set(AV[uc], uc) for uc in CASES}
    # ------------------------------------------------------------------ b: h x k grid
    for hn in HN:
        for k in KS + (1,):
            xs = []
            for uc in CASES:
                a = AV[uc]
                if k not in set(a.k): xs.append(None); continue
                x = a[(a.k == k) & (a.hn == hn) & a.q.isin(FIX[uc][0])]
                if k > 0: x = x[[(q, r) in FIX[uc][1] for q, r in zip(x.q, x.rep)]]
                xs.append(x)
            key = f"{hn}|{k}"
            if k == 1:
                for uc, x in zip(CASES, xs):
                    if x is None: continue
                    for col in ("eol_w80", "crps_eol", "eol_cov80"):
                        e = boot_draws(x, col)[0]
                        put_present(fd, "b grid k = 1 (per use case)", ("b", "grid", key, "per_case_k1", uc, col),
                                    float(np.exp(e)) if col == "eol_w80" else e, digits=5)
                continue
            g = {col: pooled(xs, col) for col in COLS}
            g.update(n_rows=int(sum(len(x) for x in xs)), n_rows_eol=int(sum(x.eol_cov80.notna().sum() for x in xs)),
                     n_cells=int(sum(x.q.nunique() for x in xs)), n_designs=int(sum(x.group.nunique() for x in xs)),
                     n_eol_cells=int(sum(x[x.eol_cov80.notna()].q.nunique() for x in xs)),
                     per_case_counts={uc: dict(designs=int(x.group.nunique()), cells=int(x.q.nunique()), rows=int(len(x)),
                                               eol_cells=int(x[x.eol_cov80.notna()].q.nunique())) for uc, x in zip(CASES, xs)})
            put_present(fd, "b grid (pooled estimates, CIs)", ("b", "grid", key), {c: g[c] for c in COLS}, digits=5)
            put_present(fd, "b grid (counts)", ("b", "grid", key), {c: v for c, v in g.items() if c not in COLS})
    # ------------------------------------------------------------------ c: reliability at h = 10, k = 2
    R = pd.concat([AV[uc][(AV[uc].k == K_REL) & (AV[uc].hn == H_REL)].dropna(axis=1, how="all") for uc in CASES], ignore_index=True)
    assert not R.duplicated(["case", "group", "q", "rep", "jh"]).any()

    def boot_case(x, col):
        ests, draws = zip(*[boot_draws(x[x.case == uc], col) for uc in CASES])
        bs = np.mean(draws, 0)
        return dict(cov=float(np.mean(ests)), lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)),
                    per_case=[float(v) for v in ests])

    put_present(fd, "c counts", ("c", "check", "n"), int(len(R)))
    for i, r in enumerate(fd.get("c", "rel_soh")):                         # SOH: rows and cells at every level, 0.8 from the records
        put_present(fd, "c SOH reliability (counts)", ("c", "rel_soh", i), dict(n_rows=int(len(R)), n_cells=int(R.q.nunique()),
                                                                                    n_groups=int(R[["case", "group"]].drop_duplicates().shape[0])))
        if abs(r["nominal"] - 0.8) < 1e-9:
            put_present(fd, "c SOH reliability at 0.8", ("c", "rel_soh", i), boot_case(R, "cov80"), digits=5)
    x = R.copy(); lab = x.eol_cov80.notna().values
    lt = np.log(x.true_eol.astype(float).values / x.h.astype(float).values)
    for p in NOMINAL:
        a_, b_ = QI[p]
        x[f"v{p}"] = [float(q[a_] <= t <= q[b_]) if ok else np.nan for q, t, ok in zip(x.eol_lq19.values, lt, lab)]
    assert np.nanmax(np.abs(x["v0.8"].values - x.eol_cov80.astype(float).values)) == 0
    for i, r in enumerate(fd.get("c", "rel_eol")):
        p = round(r["nominal"], 1); y = x[x[f"v{p}"].notna()]
        put_present(fd, "c EOL reliability", ("c", "rel_eol", i), boot_case(x, f"v{p}"), digits=5)
        put_present(fd, "c EOL reliability (counts)", ("c", "rel_eol", i),
                    dict(n_rows=int(len(y)), n_cells=int(y.q.nunique()), n_groups=int(y[["case", "group"]].drop_duplicates().shape[0])))
    # ------------------------------------------------------------------ a: percentiles and k = 0 scores of the example
    sel = AV["manufacturing"]                                              # manufacturing-variation panel rows (k <= 4)
    q = fd.get("example", "query", "name")
    in_bin = lambda a, b: (a >= b["lo"]) & (a < b["hi"]) if b["hi"] is not None else (a >= b["lo"])
    rk = lambda v, a: None if v is None else round(float((np.asarray(a, float) < v).mean() * 100), 1)
    for i, e in enumerate(fd.get("example", "grid")):
        k, m = e["k"], dict(e["metrics"])
        if k == 0:                                                         # k = 0 episodes are evaluation episodes
            hit = sel[(sel.q == q) & (sel.k == 0) & (np.abs(sel.h - e["h"]) < 1e-9)]
            assert len(hit) == 1, (q, e["h"], len(hit))
            h0 = hit.iloc[0]
            m = dict(pfn_mae=h0.pfn_mae, width80=h0.width80, cov80=h0.cov80, eol_ape=h0.eol_ape)
            put_present(fd, "a example k = 0 scores", ("example", "grid", i, "metrics"), m, digits=5)
        if k not in (0, 1, 2, 4):
            continue                                                       # k = 8: k-extension records (shipped)
        b = next(b for b in BINS if in_bin(np.array([e["anchor"]]), b)[0])
        pool = sel[sel.k == k]; pool = pool[in_bin(pool.anchor, b)]
        put_present(fd, "a example percentiles (counts)", ("example", "grid", i, "pct"),
                    dict(n_mae=int(len(pool)), n_eol=int(pool.eol_ape.notna().sum())))
        for key, col in (("mae", "pfn_mae"), ("eol_ape", "eol_ape")):
            a = pool[col].dropna().values.astype(float)
            if k == 0:                                                     # the record's own score: exact rank
                fd.put("a example percentiles, k = 0", ("example", "grid", i, "pct", key), rk(m[col], a))
            else:
                # k > 0: the example's own scores are shipped rounded to 5 decimals, so an evaluation episode within half a
                # unit of that rounding can rank on either side: tolerance = the share of such episodes plus the 0.05 of the
                # percentile's own rounding to 0.1 (no tolerance if there is no such episode)
                tie = int((np.abs(a - m[col]) <= 5e-6).sum())
                fd.put("a example percentiles, k = 1, 2, 4", ("example", "grid", i, "pct", key), rk(m[col], a),
                       tol=100.0 * tie / len(a) + 0.05 + 1e-9 if tie else None)


if __name__ == "__main__":
    datacheck.main("fig6", compute, __doc__)
