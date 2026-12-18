"""Data of Fig 7 (role of the physics-informed prior): BattPFN against the General PFN, the same network trained on a
generic prior of random functions with the same budget.

  inputs  <records>/summary/main_h10/summary.json            (scripts/06_summarise_tables.py, h = 10 EFC, seed 0)
          <records>/eval/{battpfn,general_pfn}_s0/current.json   (evaluation records of the example episode)
          <records>/figures/fig7/data.json                   (shipped data file: prior samples, example trajectories)
  output  <out>/data.json, or with --check a comparison with the shipped file

Recomputed from the records:
  c        (c_pool4) the four use cases manufacturing variation, formation change, current profile change and temperature
           change pooled with equal weight at k = 0, 2, 4: SOH CRPS, log-EOL CRPS and the 80 % lifetime range
           EOL90/EOL10 (exp of the design-balanced mean of ln EOL90/EOL10; 'log' = that mean) with 95 % CIs, per use
           case values, counts, and the paired difference BattPFN - General PFN on identical episodes;
  ESI      (c_per_case) the same per use case and k (k = 0, 1, 2, 4 for manufacturing variation and formation change,
           k = 0, 2, 4 for the bracketing reference sets of the current and temperature changes);
  a        scores of the example episode (query cell, prediction start, reference cells): SOH MAE, SOH coverage, SOH CRPS,
           log-EOL CRPS and the predicted EOL 10 / 50 / 90 % quantiles, from its evaluation record rows.
Kept as shipped: panel a trajectories (model runs on the example cells), panel b prior samples and real cells.

Estimator (battpfn.summary): design-balanced mean (episode -> query cell -> design), two-stage cluster bootstrap 95 % CI
(B = 2,000); pooled = mean of the four use-case estimates, CI from their bootstrap draws averaged draw by draw. SOH scores
against the irreversible degradation envelope of the measured SOH.

    python figures/fig7/build_data.py --records data/records --check
"""
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import datacheck                                                            # noqa: E402
import numpy as np                                                          # noqa: E402

H = 10
MODELS = {"BattPFN": "battpfn", "General PFN": "general_pfn"}              # display name -> record / summary id
USE_CASES = ("manufacturing", "formation", "current", "temperature")
METRICS = ("crps_soh", "eol_w80", "crps_eol")                               # eol_w80 = ln EOL90/EOL10 per episode


def e3(e):
    return {t: e[t] for t in ("est", "lo", "hi")}


def fig_value(metric, e):
    """Figure form of a summary entry: the lifetime range is drawn as EOL90/EOL10 (exp of the mean log range)."""
    if metric == "eol_w80":
        return dict({t: float(np.exp(e[t])) for t in ("est", "lo", "hi")}, log=e3(e))
    return e3(e)


def compute(records: Path, fd: datacheck.FigureData):
    S = json.loads((records / "summary" / f"main_h{H}" / "summary.json").read_text())["panels"]
    P = {uc: S[f"{uc}|k<=4"] for uc in USE_CASES}
    pool = S["pooled|k<=4"]

    # ---- c: four use cases pooled
    c = fd.get("c_pool4")
    for m, sid in MODELS.items():
        for i, row in enumerate(c["series"][m]):
            k = str(row["k"]); base = ("c_pool4", "series", m, i)
            for met in METRICS:
                fd.put("c: pooled scores", base + (met,), fig_value(met, pool["methods"][sid][k][met]))
                for uc in row["per_case"]:
                    fd.put("c: pooled scores, per use case", base + ("per_case", uc, met),
                           fig_value(met, P[uc]["methods"][sid][k][met]))
            # counts: sums over the four use cases (BattPFN rows; every method is scored on the same episodes)
            for key, skey in (("n_designs", "n_groups"), ("n_cells", "n_cells"), ("n_rows", "n_rows")):
                fd.put("c: counts", base + (key,), sum(P[uc]["methods"][sid][k][skey] for uc in USE_CASES))
            if m == "BattPFN":
                pr = pool["paired_vs_battpfn"]["general_pfn"][k]
                fd.put("c: paired BattPFN - General PFN", base + ("paired",),
                       {"crps_soh": e3(pr["d_crps_soh"]), "crps_eol": e3(pr["d_crps_eol"])})

    # ---- ESI: per use case (not drawn)
    for ci, case in enumerate(fd.get("c_per_case", "cases")):
        uc = case["id"]; pan = P[uc]
        assert case["ks"] == pan["ks"], (uc, case["ks"], pan["ks"])
        for ri, row in enumerate(case["rows"]):
            k = str(row["k"]); base = ("c_per_case", "cases", ci, "rows", ri)
            b = pan["methods"]["battpfn"][k]
            fd.put("ESI per use case: counts", base + ("n_designs",), b["n_groups"])
            fd.put("ESI per use case: counts", base + ("n_cells",), b["n_cells"])
            fd.put("ESI per use case: counts", base + ("n_rows",), b["n_rows"])
            for m, sid in MODELS.items():
                for met in METRICS:
                    fd.put("ESI per use case: scores", base + (m, met), fig_value(met, pan["methods"][sid][k][met]))
            pr = pan["paired_vs_battpfn"]["general_pfn"][k]
            fd.put("ESI per use case: paired", base + ("paired",),
                   {"crps_soh": e3(pr["d_crps_soh"]), "crps_eol": e3(pr["d_crps_eol"])})

    # ---- a: scores of the example episode from its record rows (prediction start h, reference draw 0)
    ex = fd.get("examples", "a")
    rec = {sid: json.loads((records / "eval" / f"{sid}_s0" / f"{ex['case']}.json").read_text())["rec"] for sid in MODELS.values()}
    for i, run in enumerate(ex["runs"]):
        rows = [r for r in rec[MODELS[run["base"]]] if r["q"] == ex["q"] and float(r["h"]) == ex["h"] and r["k"] == run["k"]
                and r["rep"] == 0 and r["case"] == ex["case"]]
        assert len(rows) == 1, (run["base"], run["k"], len(rows))
        r = rows[0]; base = ("examples", "a", "runs", i)
        fd.put("a: example episode, references", base + ("ctx",), r["ctx"])
        # the figure build rounded the scores to 5 decimals and the EOL quantiles to 2 (EFC)
        fd.put("a: example episode, scores", base + ("env_mae",), r["env_pfn_mae"], digits=5)
        fd.put("a: example episode, scores", base + ("env_cov80",), r["env_cov80"], digits=5)
        fd.put("a: example episode, scores", base + ("crps_soh",), r["env_crps_soh"], digits=5)
        fd.put("a: example episode, scores", base + ("crps_eol",), r["crps_eol"], digits=5)
        lq = r["eol_lq19"]                                   # ln(EOL / h) at the 5 %, 10 %, ..., 95 % levels
        fd.put("a: example episode, EOL quantiles", base + ("eol_q",), [r["h"] * math.exp(lq[j]) for j in (1, 9, 17)], digits=2)
    r0 = rows[0]
    fd.put("a: example episode, cell", ("examples", "a", "eol"), r0["true_eol"])
    fd.put("a: example episode, cell", ("examples", "a", "group"), r0["group"])
    fd.put("a: example episode, cell", ("examples", "a", "family"), r0["family"])
    fd.put("a: example episode, cell", ("examples", "a", "lab"), r0["lab"])


if __name__ == "__main__":
    datacheck.main("fig7", compute, __doc__)
