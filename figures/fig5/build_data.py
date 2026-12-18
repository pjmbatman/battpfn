"""Data of Fig 5 (generalisation across chemistries): recompute the record-derived numbers of the figure's data file.

  inputs  <records>/figures/fig5/data.json               the shipped data file (or --data)
          <records>/analysis/chemistry_h10.json          predictions of python -m battpfn.analysis.chemistry (optional)
  output  --check: match counts against the shipped file; --out D: D/data.json with the recomputed values

Fig 5 is drawn from one prediction run, not from the evaluation records of the four use cases: every cell with a
measured EOL of the designs with at least three cells, predicted from h = 10 EFC with k = 0, 1, 2, 4 reference cells of
its own design and protocol (battpfn.analysis.chemistry). SOH scores are taken against the irreversible degradation
envelope of the measured SOH (env_* fields).

With analysis/chemistry_h10.json, every number of the file is recomputed from it:
  parity          panel b: per query cell the measured EOL, the predicted EOL quantiles (10/50/90 %) and the SOH CRPS and
                  SOH coverage at each k
  parity_stats    caption of panel b, per k: cells, designs, mean relative EOL error (over cells and design-balanced),
                  share with error > 50 % and within 20 %, coverage of the 80 % EOL interval, cells per chemistry
  examples        panel a: example cell, its references, measured trajectory, predicted SOH bands and EOL interval at each
                  k, and how typical it is (percentile of its SOH CRPS and EOL error among the query cells at the same k)
  meta            cells without a valid prediction start at h (not shown)
Without it, only the aggregates are recomputed from the shipped per-cell rows of panel b (a consistency check of the
file): parity_stats (except the two design-level numbers, which need the design of each cell) and the typicality
percentiles of the examples. What stays as shipped: labels, the order of the chemistries, the design flags of panel a.
"""
import collections, json, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "figures" / "common"))
import datacheck                                                             # noqa: E402

KS = (0, 1, 2, 4)
ENV = ("pfn_mae", "cov80", "bias", "crps_soh")
INST_NAME = {"BatteryLife-Na": "BatteryLife", "IowaState": "Iowa State"}     # institution as in the data table of the paper
r4 = lambda v, d=4: None if v is None or not np.isfinite(v) else round(float(v), d)
pct = lambda v, arr: round(100.0 * float(np.mean(np.asarray(arr) <= v)), 1)


def stats(rows, k, order, group=None):
    """Caption numbers of panel b at k (rows: dicts with eol and t80 = predicted EOL 10/50/90 %; group: design of a row)."""
    Qk = [r for r in rows if r.get(f"k{k}")]
    t80 = lambda r: r[f"k{k}"]["t80"]
    a = np.array([abs(t80(r)[1] - r["eol"]) / r["eol"] for r in Qk])
    cov = np.array([t80(r)[0] <= r["eol"] <= t80(r)[2] for r in Qk])
    out = dict(n=len(Qk), mean_ape=r4(np.mean(a)), gt50=r4(np.mean(a > 0.5)), within20=r4(np.mean(a <= 0.2)),
               cov80=r4(np.mean(cov)), n_by_chem={c: sum(r["chem"] == c for r in Qk) for c in order})
    if group is not None:
        g = collections.defaultdict(list)
        for r, v in zip(Qk, a): g[group(r)].append(v)
        out.update(n_designs=len(g), mean_ape_design=r4(np.mean([np.mean(v) for v in g.values()])))
    return out


def from_predictions(J, fd):
    """Every number of the file from analysis/chemistry_h10.json."""
    order = fd.get("meta", "order")
    for q in J["queries"]:                                    # SOH scores against the envelope label
        for p in q.get("pred", {}).values():
            for m in ENV:
                p[m] = p["env_" + m]
    Q = [q for q in J["queries"] if "pred" in q]
    key = lambda k: f"full|{k}"
    QK = {k: [q for q in Q if key(k) in q["pred"]] for k in KS}
    ape = lambda q, k: abs(q["pred"][key(k)]["t80"][1] - q["eol"]) / q["eol"]

    fd.put("meta: cells without a start at h", ("meta", "n_not_shown_h100"),
           sum(1 for q in J["queries"] if str(q.get("skip", "")).startswith("no start")))
    fd.put("meta: prediction start", ("meta", "h_start"), J["meta"]["h"])

    shipped = fd.get("parity")
    assert [r["cell"] for r in shipped] == [q["cell"] for q in Q], "parity rows: cells or order differ"
    for i, q in enumerate(Q):
        fd.put("b: parity rows (cell, EOL)", ("parity", i),
               dict(chem=q["chem"], dataset=q["dataset"], cell=q["cell"], eol=q["eol"], h=q["h"], example=q["example"]))
        for k in KS:
            if key(k) not in q["pred"]: continue
            p = q["pred"][key(k)]
            fd.put("b: parity rows (predicted EOL 10/50/90 %)", ("parity", i, f"k{k}", "t80"), p["t80"])
            fd.put("b: parity rows (SOH CRPS, coverage)", ("parity", i, f"k{k}"),
                   dict(crps=r4(p["crps_soh"], 6), cov80=r4(p["cov80"], 3)))     # rounded as in the figure's build
        assert {k for k in KS if key(k) in q["pred"]} == {k for k in KS if f"k{k}" in shipped[i]}, f"k of {q['cell']} differ"

    groups = {q["cell"]: q["group"] for q in Q}
    for j, s in enumerate(fd.get("parity_stats")):
        rows = [dict(chem=q["chem"], cell=q["cell"], eol=q["eol"], **{f"k{k}": dict(t80=q["pred"][key(k)]["t80"])
                for k in KS if key(k) in q["pred"]}) for q in Q]
        fd.put("b: caption statistics", ("parity_stats", j), dict(k=s["k"], **stats(rows, s["k"], order, lambda r: groups[r["cell"]])))

    ex = {q["cell"]: q for q in Q if q["example"]}
    temps = J["meta"].get("temperatures", {})
    for i, e in enumerate(fd.get("examples")):
        q = ex[e["cell"]]
        fd.put("a: example cells", ("examples", i),
               dict(chem=q["chem"], dataset=q["dataset"], design=q["design"], cell=q["cell"], n_design=q["n_design"], h=q["h"],
                    eol=q["eol"], refs=q["refs"], true=q["true"], inst=INST_NAME.get(q["lab"], q["lab"]), T=temps.get(q["cell"])))
        for k in KS:
            if f"k{k}" not in e: continue
            p = q["pred"][key(k)]
            fd.put("a: example bands and EOL interval", ("examples", i, f"k{k}"),
                   dict(**{b: p["band"][b] for b in ("t", "q10", "q50", "q90")}, crps=r4(p["crps_soh"], 6),
                        cov80=r4(p["cov80"], 3), t80=p["t80"]))
            same = [x for x in QK[k] if x["chem"] == q["chem"]]
            fd.put("a: typicality percentiles", ("examples", i, "pct", f"k{k}"),
                   dict(crps_all=pct(p["crps_soh"], [x["pred"][key(k)]["crps_soh"] for x in QK[k]]),
                        crps_chem=pct(p["crps_soh"], [x["pred"][key(k)]["crps_soh"] for x in same]),
                        ape_all=pct(ape(q, k), [ape(x, k) for x in QK[k]]), n_all=len(QK[k]), n_chem=len(same)))


def from_shipped_rows(fd):
    """Aggregates of the file recomputed from its own per-cell rows of panel b (no prediction file in the records)."""
    order, rows = fd.get("meta", "order"), fd.get("parity")
    for j, s in enumerate(fd.get("parity_stats")):
        fd.put("b: caption statistics (from the shipped rows)", ("parity_stats", j), dict(k=s["k"], **stats(rows, s["k"], order)))
    by_cell = {r["cell"]: r for r in rows}
    for i, e in enumerate(fd.get("examples")):
        r0 = by_cell[e["cell"]]
        for kk in e["pct"]:
            Qk = [r for r in rows if r.get(kk)]; same = [r for r in Qk if r["chem"] == e["chem"]]
            ape = lambda r: abs(r[kk]["t80"][1] - r["eol"]) / r["eol"]
            # SOH CRPS of the shipped rows is rounded to 6 decimals (the build ranked the unrounded values; no tie here)
            fd.put("a: typicality percentiles (from the shipped rows)", ("examples", i, "pct", kk),
                   dict(crps_all=pct(r0[kk]["crps"], [r[kk]["crps"] for r in Qk]),
                        crps_chem=pct(r0[kk]["crps"], [r[kk]["crps"] for r in same]),
                        ape_all=pct(ape(r0), [ape(r) for r in Qk]), n_all=len(Qk), n_chem=len(same)))


def compute(records: Path, fd):
    p = records / "analysis" / "chemistry_h10.json"
    if p.exists():
        from_predictions(json.loads(p.read_text()), fd)
    else:
        print(f"fig5: {p} not found: recomputing the aggregates from the shipped per-cell rows only")
        from_shipped_rows(fd)


if __name__ == "__main__":
    datacheck.main("fig5", compute, __doc__)
