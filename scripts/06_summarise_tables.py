#!/usr/bin/env python
"""Summaries and paper tables from the evaluation records.

  python scripts/06_summarise_tables.py                       # released records (data/records)
  python scripts/06_summarise_tables.py --records outputs/records   # records made with scripts/05_evaluate.py
  python scripts/06_summarise_tables.py --runs main_h10       # one summary only

Summaries (<out>/summary/<run>/summary.json; design-balanced estimates, two-stage cluster bootstrap 95 % CI, B = 2,000;
every model on identical episodes and scored with its full predictive distribution):
  main_h10    BattPFN, General PFN and real-data foundation model, seed 0, prediction start h = 10 EFC, SOH scored
              against the irreversible degradation envelope (Table 4, Figs 4, 7 and 8)
  main_h100   as main_h10 at h = 100 EFC (ESI Table S5)
  seeds_h10   BattPFN and General PFN, training seeds 0-2 (ESI Table S5)
Tables (<out>/tables/):
  main_results.md, main_results_rows.tex   Table 4 (h = 10 EFC)
  extended_results.md                      ESI Table S5: every model with 95 % CIs and paired differences, h = 10 and 100
  changed_settings.md                      BattPFN under a changed SOH label, training seed and prediction start
"""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from battpfn import paths
from battpfn.summary.build import load_runs, build_summary
from battpfn.summary import tables as T

ALL3 = ("battpfn", "general_pfn", "foundation_model")
RUNS = {  # name: (methods, seeds, prediction start, SOH label)
    "main_h10": (ALL3, (0,), 10.0, "env"),
    "main_h100": (ALL3, (0,), 100.0, "env"),
    "seeds_h10": (("battpfn", "general_pfn"), (0, 1, 2), 10.0, "env"),
}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--records", default=str(paths.RECORDS), help="folder with eval/<model>_s<seed>/<use case>.json")
    ap.add_argument("--out", default=str(paths.OUTPUTS))
    ap.add_argument("--runs", default=",".join(RUNS), help="comma-separated subset of " + ", ".join(RUNS))
    ap.add_argument("--B", type=int, default=2000, help="bootstrap resamples")
    a = ap.parse_args()
    S = {}
    for name in a.runs.split(","):
        methods, seeds, h, label = RUNS[name]
        t0 = time.time(); print(f"== {name}", flush=True)
        runs = load_runs(os.path.join(a.records, "eval"), methods, seeds, h=h, soh_label=label)
        if not runs: sys.exit(f"no records found in {a.records}/eval")
        S[name] = build_summary(runs, B=a.B, soh_label=label, h=h)
        d = os.path.join(a.out, "summary", name); os.makedirs(d, exist_ok=True)
        json.dump(S[name], open(os.path.join(d, "summary.json"), "w"), indent=1, default=float)
        print(f"   wrote {d}/summary.json ({time.time() - t0:.0f}s)", flush=True)
    td = os.path.join(a.out, "tables"); os.makedirs(td, exist_ok=True)
    w = lambda f, s: (open(os.path.join(td, f), "w").write(s), print(f"   wrote {td}/{f}"))
    if "main_h10" in S:
        w("main_results.md", "# Main results at h = 10 EFC (Table 4)\n\nBattPFN and the real-data foundation model (FM; "
          "k = 0 pretrained, k > 0 fine-tuned on the reference cells), both scored with their full predictive distribution. "
          "Coverage = 80 % interval coverage (nominal 0.80); EOL range = EOL90 / EOL10 (mean on the log scale). "
          "Design-balanced means; the last block weights the four use cases equally.\n\n" + T.main_table(S["main_h10"]))
        w("main_results_rows.tex", T.main_table(S["main_h10"], latex=True))
    ext = [T.extended_table(S[n], t) for n, t in (("main_h10", "h = 10 EFC"), ("main_h100", "h = 100 EFC")) if n in S]
    if ext:
        w("extended_results.md", "# Extended results (ESI Table S5)\n\nDesign-balanced means with 95 % confidence intervals "
          "(two-stage cluster bootstrap); paired differences BattPFN - model on the same episodes.\n\n" + "\n".join(ext))
    sb = {lab: S[n] for lab, n in (("Main", "main_h10"), ("Seeds 0, 1, 2", "seeds_h10"),
                                   ("h = 100 EFC", "main_h100")) if n in S}
    if len(sb) > 1:
        w("changed_settings.md", "# BattPFN under a changed setting (training seed, prediction start)\n\n"
          + T.table_settings(sb))


if __name__ == "__main__":
    main()
