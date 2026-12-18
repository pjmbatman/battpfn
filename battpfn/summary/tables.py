"""Paper tables from the summaries: main results by use case and number of reference cells (BattPFN and the real-data
foundation model, both scored with their full predictive distribution), the extended results with 95 % confidence
intervals and paired differences (all three models, h = 10 and 100 EFC), and BattPFN under a changed setting."""
import numpy as np

NAMES = {"manufacturing": "Manufacturing variation", "formation": "Formation change", "current": "Current profile change",
         "temperature": "Temperature change", "pooled": "All (use cases weighted equally)"}
TABLE_CASES = ("manufacturing", "formation", "current", "temperature", "pooled")
KS = {"manufacturing": (0, 1, 2, 4), "formation": (0, 1, 2, 4), "current": (0, 2, 4), "temperature": (0, 2, 4),
      "pooled": (0, 2, 4)}
MODELS = {"battpfn": "BattPFN", "general_pfn": "General PFN", "foundation_model": "Foundation model"}
# (column, header, digits); eol_w80 is the mean log range, shown as the range EOL90 / EOL10
MAIN_COLS = [("crps_soh", "SOH CRPS", 4), ("cov80", "SOH cov.", 2), ("crps_eol", "log-EOL CRPS", 3),
             ("eol_cov80", "EOL cov.", 2), ("eol_w80", "EOL range", None)]
FM_COLS = [("crps_soh", "SOH CRPS", 4), ("crps_eol", "log-EOL CRPS", 3), ("eol_cov80", "EOL cov.", 2),
           ("eol_w80", "EOL range", None)]
EXT_COLS = [("crps_soh", "SOH CRPS", 4), ("cov80", "SOH cov.", 2), ("crps_eol", "log-EOL CRPS", 3),
            ("eol_cov80", "EOL cov.", 2), ("eol_w80", "EOL range", None)]


def _range(x):
    return f"{x:.1f}x" if x < 100 else f"{x:,.0f}x"


def fmt(b, col, d, ci=False, sign=False):
    if b is None or not np.isfinite(b.get("est", np.nan)): return "–"
    if col == "eol_w80":
        v = [np.exp(b[f]) for f in ("est", "lo", "hi")]
        return _range(v[0]) + (f" [{_range(v[1])}, {_range(v[2])}]" if ci else "")
    f = f"{{:{'+' if sign else ''}.{d}f}}"
    return f.format(b["est"]) + (f" [{f.format(b['lo'])}, {f.format(b['hi'])}]" if ci else "")


def _key(uc):
    return "pooled|k<=4" if uc == "pooled" else f"{uc}|k<=4"


def main_table(S, latex=False):
    """Main results table (paper Table 4): per use case and k, BattPFN and the foundation model (k = 0 pretrained, k > 0
    fine-tuned on the reference cells), both with their full predictive distribution."""
    hdr = ["Use case (cells, designs; with EOL)", "k"] + [f"BattPFN {h}" for _, h, _ in MAIN_COLS] + \
          [f"FM {h}" for _, h, _ in FM_COLS]
    out = [] if latex else ["| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
    tot = [0, 0, 0]
    for uc in TABLE_CASES:
        if _key(uc) not in S["panels"]: continue
        P = S["panels"][_key(uc)]
        if uc == "pooled":
            c, g, e = tot
        else:
            b0 = P["methods"]["battpfn"][0]
            c, g, e = b0["n_cells"], b0["n_groups"], b0["n_eol_cells"]
            tot = [tot[0] + c, tot[1] + g, tot[2] + e]
        label = f"{NAMES[uc]} ({c}, {g}; {e})"
        for i, k in enumerate(KS[uc]):
            rb = P["methods"]["battpfn"][k]; rf = P["methods"].get("foundation_model", {}).get(k, {})
            cells = [fmt(rb.get(c_), c_, d) for c_, _, d in MAIN_COLS] + [fmt(rf.get(c_), c_, d) for c_, _, d in FM_COLS]
            if latex:
                out.append(f"{label if i == 0 else ''} & {k} & " + " & ".join(x.replace("x", r"$\times$") for x in cells) + r" \\")
            else:
                out.append(f"| {label if i == 0 else ''} | {k} | " + " | ".join(cells) + " |")
        if latex: out.append(r"\addlinespace")
    return "\n".join(out[:-1] if latex else out) + "\n"


def extended_table(S, title):
    """Extended results (ESI Table S5 content) of one summary: every model with 95 % CIs, and the paired differences
    BattPFN - comparator of SOH CRPS and log-EOL CRPS on the same episodes."""
    L = [f"### {title}", "", "| Use case | k | Model | " + " | ".join(h for _, h, _ in EXT_COLS) +
         " | Paired SOH CRPS (BattPFN - model) | Paired log-EOL CRPS (BattPFN - model) |", "|" + "---|" * (len(EXT_COLS) + 5)]
    for uc in TABLE_CASES:
        if _key(uc) not in S["panels"]: continue
        P = S["panels"][_key(uc)]
        for k in KS[uc]:
            for m, name in MODELS.items():
                r = P["methods"].get(m, {}).get(k) if m in P["methods"] else None
                if r is None: continue
                cells = [fmt(r.get(c), c, d, ci=True) for c, _, d in EXT_COLS]
                pd_ = P.get("paired_vs_battpfn", {}).get(m, {}).get(k, {})
                cells += [fmt(pd_.get("d_crps_soh"), "", 4, True, True), fmt(pd_.get("d_crps_eol"), "", 3, True, True)] \
                    if m != "battpfn" else ["", ""]
                if m == "foundation_model": name += " (pretrained)" if k == 0 else " (fine-tuned)"
                L.append(f"| {NAMES[uc]} | {k} | {name} | " + " | ".join(cells) + " |")
    return "\n".join(L) + "\n"


def table_settings(runs):
    """BattPFN under a changed setting (runs: {label: summary}); seeds as the per-seed estimates."""
    cols = [("crps_soh", "SOH CRPS", 4), ("cov80", "SOH cov.", 2), ("crps_eol", "log-EOL CRPS", 3),
            ("eol_cov80", "EOL cov.", 2), ("eol_w80", "EOL range", None)]
    md = ["| Use case | k | Setting | " + " | ".join(h for _, h, _ in cols) + " |", "|" + "---|" * (len(cols) + 3)]
    for uc in TABLE_CASES:
        for k in KS[uc]:
            for i, (lab, S) in enumerate(runs.items()):
                if _key(uc) not in S["panels"]: continue
                r = S["panels"][_key(uc)]["methods"]["battpfn"].get(k)
                if r is None: continue
                cells = []
                for c, _, d in cols:
                    b = r.get(c)
                    if b is None: cells.append("–"); continue
                    ps = b.get("per_seed") or []
                    if len(ps) > 1:
                        cells.append(", ".join(_range(np.exp(x)) if c == "eol_w80" else f"{x:.{d}f}" for x in ps))
                    else:
                        cells.append(fmt(b, c, d, ci=True))
                md.append(f"| {NAMES[uc] if k == KS[uc][0] and i == 0 else ''} | {k if i == 0 else ''} | {lab} | "
                          + " | ".join(cells) + " |")
    return "\n".join(md) + "\n"
