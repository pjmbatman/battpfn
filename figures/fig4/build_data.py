"""Data of Fig 4 (lifetime assessment within a cell design): what reference cells add in each use case.

  inputs  <records>/eval/battpfn_s0/{manufacturing,formation,current,temperature}.json   (evaluation records, BattPFN seed 0)
          <records>/summary/main_h10/summary.json                                      (scripts/06_summarise_tables.py)
          <records>/figures/fig4/data.json                                             (shipped data file of the figure)
  output  --check: comparison with the shipped file; --out D: D/data.json

Columns (prediction start h = 10 EFC; SOH CRPS against the irreversible degradation envelope of the measured SOH):
  a manufacturing variation  k = 0 -> 1, query cells with at least two eligible reference cells (panel k <= 2)
  b formation change         k = 0 -> 1, every query cell of the four ordered formation pairs (per query cell and per pair)
  c current profile change   k = 0 -> 2, query cells with a bracketing pair of reference cells
  d temperature change       k = 0 -> 2, query cells with a bracketing pair of reference cells

Recomputed from the records (bottom row and the example's scores):
  designs   per design (b: per formation pair): query cells, episodes, CRPS at k = 0 and k, gain (episode -> query-cell mean
            -> design mean; the k = 0 episode of a query and start once, only where a k > 0 episode exists)
  cells     b: the same per query cell
  overall   design-balanced CRPS at k = 0 and k and the paired gain, each with its 95 % CI (two-stage cluster bootstrap,
            battpfn.summary.estimator.boot); a: CRPS at k = 0 and 1 and the counts read from the summary panel
            'manufacturing|k<=2' (the same estimator on the same episodes); designs and query cells
  example   the scores of the example episode (coverage, width, CRPS at k = 0 and k, gain), its position among the column's
            k > 0 episodes (percentiles of gain and CRPS, number of episodes), the start as a share of the measured EOL, the
            protocol factors that differ (current / temperature) and, for the formation change, the cells of the pair
Kept as shipped: the example episodes' predictive bands and measured trajectories (model re-runs on these cells), the
protocols, labels and cell counts of the designs (cell registry), the pair temperatures, the axis ranges.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(Path(__file__).resolve().parents[1] / "common")]
import datacheck                                                            # noqa: E402
from battpfn.summary.estimator import boot                                  # noqa: E402

H = 10.0
MCOL = "crps_soh"
ENV = ("pfn_mae", "bias", "cov80", "crps_soh")                             # SOH scores against the envelope label
# use case -> (k of the comparison, panel: minimum number of eligible reference cells, or None = every k rows)
COLUMNS = {"manufacturing": (1, 2), "formation": (1, 1), "current": (2, None), "temperature": (2, None)}
DESIGN_NAME = {"MICH-2.36Ah-BLform": "UMich 2.36 Ah, baseline formation", "MICH-2.36Ah-MCform": "UMich 2.36 Ah, fast formation"}
R7 = 7                     # CRPS values of the bottom row are stored rounded to 7 decimals (the figure's build)


def load(records, uc):
    import json
    df = pd.DataFrame(json.loads((records / "eval" / "battpfn_s0" / f"{uc}.json").read_text())["rec"])
    df = df[(df.case == uc) & (df.h == H)].reset_index(drop=True)
    for m in ENV:
        df[m] = df["env_" + m]
    return df


def panel(df, k, kmin):
    """(k = 0 episodes once per query and start where a k episode exists, k episodes with gain = CRPS(k = 0) - CRPS(k))."""
    d = df if kmin is None else df[df.kmax >= kmin]
    xk = d[d.k == k].copy()
    k0 = d[(d.k == 0) & d.q.isin(set(xk.q))].drop_duplicates(["q", "jh"])
    keep = set(zip(xk.q, xk.jh)); k0 = k0[[t in keep for t in zip(k0.q, k0.jh)]]
    g0 = k0.set_index(["q", "jh"])[MCOL]
    xk["m0"] = [g0.get(t, np.nan) for t in zip(xk.q, xk.jh)]
    xk["gain"] = xk.m0 - xk[MCOL]
    return k0, xk


def ci(b):
    return {t: b[t] for t in ("est", "lo", "hi")}


def compute(records, fd):
    import json
    S = json.loads((records / "summary" / "main_h10" / "summary.json").read_text())["panels"]
    for ci_, c in enumerate(fd.get("cases")):
        uc = c["id"]; K, kmin = COLUMNS[uc]
        df = load(records, uc)
        k0, xk = panel(df, K, kmin)
        P = f"{uc} "
        # ---------------------------------------------------------------- designs (b: formation pairs)
        des = {}
        for g, x in xk.groupby("group"):
            z = k0[k0.group == g]
            c0, ck = z.groupby("q")[MCOL].mean().mean(), x.groupby("q")[MCOL].mean().mean()
            r0 = x.iloc[0]
            if uc == "formation":
                lab = dict(lab=r0.lab, design=f"{DESIGN_NAME[r0.base_design]} → {DESIGN_NAME[r0.variant_design]}", family=r0.family,
                           n_base=int(r0.n_base))
            else:
                lab = dict(zip(("lab", "design", "family"), g.split("|")))
            des[g] = dict(group=g, **lab, n_q=int(x.q.nunique()), n_rows=int(len(x)), crps_k0=c0, crps_k=ck, gain=c0 - ck)
        if uc == "formation":       # pairs ordered by temperature of the protocol class (shipped), baseline -> fast first
            T = {d["group"]: d["T_C"] for d in c["designs"]}
            order = sorted(des, key=lambda g: (T[g], des[g]["group"].split(">")[0] != "MICH-2.36Ah-BLform", g))
        else:                       # designs ordered by the rounded CRPS at k = 0
            order = sorted(des, key=lambda g: (round(des[g]["crps_k0"], R7), g))
        assert len(order) == len(c["designs"]), (uc, len(order), len(c["designs"]))
        for i, g in enumerate(order):
            d = des[g]
            fd.put(P + "designs: ids and counts", ("cases", ci_, "designs", i),
                   {k: d[k] for k in d if k not in ("crps_k0", "crps_k", "gain")})
            fd.put(P + "designs: CRPS k = 0, k and gain", ("cases", ci_, "designs", i),
                   {k: d[k] for k in ("crps_k0", "crps_k", "gain")}, digits=R7)
        # ---------------------------------------------------------------- cells (b)
        if "cells" in c:
            c0c, ckc = k0.groupby(["group", "q"])[MCOL].mean(), xk.groupby(["group", "q"])[MCOL].mean()
            nrc = xk.groupby(["group", "q"]).size()
            rows = []
            for g in order:
                cc = [dict(group=g, q=q, crps_k0=c0c[(g, q)], crps_k=ckc[(g, q)], gain=c0c[(g, q)] - ckc[(g, q)],
                           n_rows=int(nrc[(g, q)])) for q in sorted(ckc[g].index)]
                rows += sorted(cc, key=lambda x: (round(x["crps_k0"], R7), x["q"]))
            assert len(rows) == len(c["cells"])
            for i, x in enumerate(rows):
                fd.put(P + "cells: ids and counts", ("cases", ci_, "cells", i), dict(group=x["group"], q=x["q"], n_rows=x["n_rows"]))
                fd.put(P + "cells: CRPS k = 0, k and gain", ("cases", ci_, "cells", i),
                       {k: x[k] for k in ("crps_k0", "crps_k", "gain")}, digits=R7)
        # ---------------------------------------------------------------- overall
        if uc == "manufacturing":   # CRPS at k = 0 and 1 and the counts: the summary panel (same estimator, same episodes)
            sk = S["manufacturing|k<=2"]["methods"]["battpfn"]
            assert abs(np.mean([d["crps_k0"] for d in des.values()]) - sk["0"]["crps_soh"]["est"]) < 1e-12
            o0, ok, ng, nc = ci(sk["0"]["crps_soh"]), ci(sk[str(K)]["crps_soh"]), sk["0"]["n_groups"], sk["0"]["n_cells"]
        else:
            o0, ok, ng, nc = ci(boot(k0, MCOL)), ci(boot(xk, MCOL)), int(xk.group.nunique()), int(xk.q.nunique())
        fd.put(P + "overall: CRPS and gain with 95 % CI", ("cases", ci_, "overall"),
               dict(crps_k0=o0, crps_k=ok, gain=ci(boot(xk, "gain"))), digits=R7)
        fd.put(P + "overall: counts", ("cases", ci_, "overall"), dict(n_groups=ng, n_cells=nc))
        # ---------------------------------------------------------------- example episode
        e = c["example"]
        rows = xk[(xk.q == e["q"]) & (xk.rep == e["rep"]) & np.array([list(v) == e["ctx"] for v in xk.ctx])]
        assert len(rows) == 1, (uc, len(rows))
        row = rows.iloc[0]; r0 = k0[(k0.q == row.q) & (k0.jh == row.jh)].iloc[0]
        teol = row.true_eol if row.true_eol is not None and np.isfinite(row.true_eol) else None
        gain = float(r0[MCOL] - row[MCOL])
        pct = lambda col, v: float(100 * np.mean(xk[col].values <= v))
        ex = dict(group=row.group, h=float(row.h), h_frac_eol=float(row.h / teol) if teol else None, anchor=float(row.anchor),
                  cov80_k0=float(r0.cov80), cov80_k=float(row.cov80), width80_k0=float(r0.width80), width80_k=float(row.width80),
                  crps_k0=float(r0[MCOL]), crps_k=float(row[MCOL]), gain=gain, gain_pct=pct("gain", gain),
                  crps_pct=pct(MCOL, float(row[MCOL])), n_episodes=int(len(xk)))
        if uc == "formation":
            ex.update(design_cells=int(row.n_var), n_base=int(row.n_base))
        else:
            ex.update(factors=list(row.factors))
        fd.put(P + "example: scores and percentiles", ("cases", ci_, "example"), ex)


if __name__ == "__main__":
    datacheck.main("fig4", compute, __doc__)
