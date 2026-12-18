"""Data of Fig 8 (in-context inference versus fine-tuning) and of ESI Figs. S3 and S6 (the same page, ?uc=<use case> and
?page=instab): recompute every number that comes from the evaluation records.

  inputs  <records>/summary/main_h10/summary.json          (scripts/06_summarise_tables.py; BattPFN, General PFN, foundation
                                                            model, seed 0, prediction start h = 10 EFC)
          <records>/analysis/identifiability_h10.json      (python -m battpfn.analysis.identifiability)
          <records>/eval/{battpfn,foundation_model}_s0/{manufacturing,current}.json   (the two example episodes of a)
          <records>/figures/fig8/data.json                 (shipped data file)
  output  <out>/data.json, or --check

Recomputed (h = 10 EFC):
  a     scores of the two example episodes (manufacturing variation, k = 1; current profile change, bracketing references,
        k = 2), both models: SOH CRPS, log-EOL CRPS, coverage of the 80 % SOH band, measured EOL and the 10 / 50 / 90 %
        quantiles of the predicted EOL, read from the evaluation record of the same episode (query, references, start);
  b     accuracy over all evaluation data (four use cases, equal weight) at k = 0, 2, 4, BattPFN and foundation model:
        SOH CRPS and log-EOL CRPS with 95 % CI, the per-use-case estimates and the paired difference BattPFN - foundation
        model with its CI (summary panel pooled|k<=4; per use case the panels <use case>|k<=4);
  c     information response by reference configuration (query only, one other condition, one-sided, bracketing, same
        condition), every model, for all evaluation data (pooled rows) and for the current profile and temperature changes
        (ESI Fig. S3): 80 % lifetime range EOL90/EOL10 with CI, share of measured lifetimes with standardised error zeta > 1
        and > 2, coverage of the 80 % lifetime interval, numbers of cells, designs and episodes;
  d     cost of a forecast: the log-EOL CRPS of b (the timings are measurements and stay as shipped);
  ESI Fig. S6  instability: shift of the predicted median lifetime when the reference cells are replaced by other cells of
        the same condition (every model and use case, pooled) or the foundation model is fine-tuned with another seed, the
        claimed half-width and their ratio psi, with CIs, numbers of tasks and designs.
Stays as shipped: predicted trajectories and bands of the examples (model runs), timings, labels and layout fields.
The figure's data file holds the example scores rounded to 5 decimals and the EOL quantiles to 2 (manufacturing) or 3 (current) decimals;
the EOL quantiles are compared within 0.01 EFC because the records keep them as log-quantiles at 5 decimals (relative
error <= 5e-6, i.e. <= 0.003 EFC at 500 EFC, plus the rounding of the shipped value).
"""
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import datacheck                                                            # noqa: E402

H = 10.0
MODEL = {"BattPFN": "battpfn", "General PFN": "general_pfn", "Foundation model": "foundation_model",
         "Foundation model, fine-tuned": "foundation_model"}
CLS = ("query_only", "one_other", "one_sided", "bracketing", "same_condition")   # reference classes of panel c
KIND = {"swap": "reference_swap", "seed": "finetune_seed"}
QI = {0.1: 1, 0.5: 9, 0.9: 17}                         # positions of the 10 / 50 / 90 % quantiles among the 19 stored ones


def panel_a(records, fd):
    """Example episodes: the record row with the same query, references and prediction start."""
    for i, ex in enumerate(fd.get("a2")):
        refs = ex.get("refs") or [ex["ref"]]
        for j, run in enumerate(ex["runs"]):
            m = MODEL[run["base"]]
            rec = json.loads((records / "eval" / f"{m}_s0" / f"{ex['case']}.json").read_text())["rec"]
            rows = [r for r in rec if r["q"] == ex["q"] and r["k"] == run["k"] and float(r["h"]) == ex["h"] and list(r["ctx"]) == refs]
            assert len(rows) == 1, (ex["case"], m, len(rows))
            r = rows[0]; p = ("a2", i, "runs", j)
            fd.put("a examples", p + ("soh_crps",), r["env_crps_soh"], digits=5)
            fd.put("a examples", p + ("eol_crps",), r["crps_eol"], digits=5)
            fd.put("a examples", p + ("env_cov80",), r["env_cov80"], digits=5)
            fd.put("a examples", p + ("eol_q",), [ex["h"] * math.exp(r["eol_lq19"][QI[q]]) for q in (0.1, 0.5, 0.9)], tol=0.01)
            fd.put("a examples", ("a2", i, "eol"), r["true_eol"])


def panel_b(S, fd):
    """Pooled accuracy (summary panel pooled|k<=4) with the per-use-case estimates and the paired differences."""
    P = S["panels"]["pooled|k<=4"]
    for i, row in enumerate(fd.get("pool4")):
        m, k, met = MODEL[row["method"]], str(row["k"]), row["metric"]
        e = P["methods"][m][k][met]
        for f in ("est", "lo", "hi"):
            fd.put("b pooled accuracy", ("pool4", i, f), e[f])
        d = P["paired_vs_battpfn"]["foundation_model"][k]["d_" + met]
        fd.put("b pooled accuracy", ("pool4", i, "diff"), {f: d[f] for f in ("est", "lo", "hi")})
        fd.put("b pooled accuracy", ("pool4", i, "per_case"),
               {uc: S["panels"][f"{uc}|k<=4"]["methods"][m][k][met]["est"] for uc in row["per_case"]})


def panel_c(I, fd):
    """Information response per reference configuration: per use case and pooled (identifiability analysis)."""
    PU, PO = I["per_use_case"], {(r["model"], r["cls"]): r for r in I["pooled"]}
    for i, row in enumerate(fd.get("ident_info")):
        m, cls, p = MODEL[row["method"]], row["cls"], ("ident_info", i)
        if row["case"] == "pooled":
            x = PO[(m, cls)]
            assert x["cases"] == row["cases"], (m, cls, x["cases"])
            fd.put("c pooled", p + ("width",), x["range"]); fd.put("c pooled", p + ("width_lo",), x["range_lo"])
            fd.put("c pooled", p + ("width_hi",), x["range_hi"])
            cl = {c: PU[f"{m}|{c}"]["classes"][cls] for c in x["cases"]}
            fd.put("c pooled", p + ("z1",), dict({f: x["zeta_gt_1"][f] for f in ("est", "lo", "hi")}, nq=x["n_eol_cells"],
                                                  nd=sum(v["z1"]["nd"] for v in cl.values())))
            fd.put("c pooled", p + ("z2",), {f: x["zeta_gt_2"][f] for f in ("est", "lo", "hi")})
            fd.put("c pooled", p + ("cov",), dict({f: x["eol_cov80"][f] for f in ("est", "lo", "hi")}, nq=x["n_eol_cells"]))
            for f in ("n_cells", "n_designs", "n_rows"):
                fd.put("c pooled", p + (f,), x[f])
            fd.put("c pooled", p + ("per_case",),
                   {c: dict(z1={f: v["z1"][f] for f in ("est", "lo", "hi")}, z2={f: v["z2"][f] for f in ("est", "lo", "hi")},
                            nq=v["eol_w80"]["nq"], nd=v["eol_w80"]["nd"]) for c, v in cl.items()})
        else:
            x = PU[f"{m}|{row['case']}"]["classes"][cls]; w = x["eol_w80"]; pn = f"c {row['case']} (ESI Fig. S3)"
            fd.put(pn, p + ("width",), math.exp(w["est"])); fd.put(pn, p + ("width_lo",), math.exp(w["lo"]))
            fd.put(pn, p + ("width_hi",), math.exp(w["hi"]))
            for key, col in (("z1", "z1"), ("z2", "z2"), ("cov", "eol_cov80")):
                fd.put(pn, p + (key,), {f: x[col][f] for f in ("est", "lo", "hi", "nq", "nd")})
            fd.put(pn, p + ("n_cells",), w["nq"]); fd.put(pn, p + ("n_designs",), w["nd"]); fd.put(pn, p + ("n_rows",), w["nr"])


def panel_d(fd):
    """Cost of a forecast: its y values are the log-EOL CRPS rows of b (checked there); nothing else is record-derived."""


def instability(I, fd):
    """ESI Fig. S6: reference swap and fine-tuning seed (identifiability analysis, instability rows)."""
    rows = {(r["kind"], r["case"], r["model"], r.get("k")): r for r in I["instability"]}
    for i, row in enumerate(fd.get("ident_instab2")):
        x = rows[(KIND[row["kind"]], row["case"], MODEL[row["method"]], row.get("k"))]
        for f in ("s", "hw", "r"):
            fd.put("instability (ESI Fig. S6)", ("ident_instab2", i, f), {g: x[f][g] for g in ("est", "lo", "hi")})
        for f in ("tasks", "designs", "cases"):
            fd.put("instability (ESI Fig. S6)", ("ident_instab2", i, f), x[f])


def compute(records, fd):
    S = json.loads((records / "summary" / "main_h10" / "summary.json").read_text())
    I = json.loads((records / "analysis" / "identifiability_h10.json").read_text())
    assert S["meta"]["h_filter"] == H and I["h"] == H and fd.get("meta", "fig_h") == H
    panel_a(records, fd)
    panel_b(S, fd)
    panel_c(I, fd)
    panel_d(fd)
    instability(I, fd)


if __name__ == "__main__":
    datacheck.main("fig8", compute, __doc__)
