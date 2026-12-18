"""Compact per-block tables for fisher_identifiability.md (from results.json).
Usage: python final_tables.py results.json OUT.md OUT.json"""
import sys, json, math
from collections import defaultdict, Counter
import numpy as np

PLATING = ("phi_pl", "w_pl", "k_pl", "d_clog")
TEMP = ("T_star", "m_cold", "E_hot", "kap_T")


def med(v):
    v = [x if (x is not None and math.isfinite(x)) else np.inf for x in v]
    if not v: return float("nan")
    s = sorted(v); n = len(s)
    return s[n // 2] if n % 2 else (0.5 * (s[n // 2 - 1] + s[n // 2]) if math.isfinite(s[n // 2]) else math.inf)


def f2(x):
    return "∞" if not math.isfinite(x) else f"{x:.2f}"


def main(rj, out_md, out_json):
    R = json.load(open(rj))
    for d in R.values():
        if d["group"] == "T" and d["sel_eol"].get("l100_25", 1) < 0.03: d["group"] = "Tx"
    G = defaultdict(list)
    for key, d in R.items():
        for r in d["rows"]:
            if r["cell"]["prior"] > 0:
                G[(r["block"], r["scen"], r["h"], d["group"])].append(r)
    L, J = [], {}

    def row(block, scen, h, g, extra=()):
        rs = G.get((block, scen, h, g), [])
        if not rs: return None
        ninf = sum(1 for r in rs if r["cell"]["crb"] is None or not math.isfinite(r["cell"]["crb"]))
        out = dict(n=len(rs), ninf=ninf, crb=med([r["cell"]["crb"] for r in rs]), floor=med([r["cell"]["floor"] for r in rs]),
                   bayes=med([r["cell"]["bayes"] for r in rs]), prior=med([r["cell"]["prior"] for r in rs]),
                   ratio=med([r["cell"]["bayes"] / r["cell"]["prior"] for r in rs]),
                   ratio_d=med([r["design"]["bayes"] / r["design"]["prior"] for r in rs]),
                   bayes_hi_noise=med([r["cell"].get("bayes_sigQ3e-3") for r in rs]) if "bayes_sigQ3e-3" in rs[0]["cell"] else None)
        J["|".join(map(str, (block, scen, h, g)))] = out
        return out, rs

    def unid(rs, params, thr=0.5):
        """share of designs in which a parameter lies (> thr) in the numerical null space / in the lambda < 1 space"""
        n = len(rs)
        return {p: (sum(r["nullfrac"].get(p, 0) > thr for r in rs) / n, sum(r["weakfrac"].get(p, 0) > thr for r in rs) / n)
                for p in params}

    def top_dirs(rs, k=2):
        c = Counter()
        for r in rs:
            for d in r["design"]["dominant_bayes"][:1]:
                c.update([x.split()[-1] for x in d["vec"].split(", ")[:3]])
        return ", ".join(f"{p} ({n})" for p, n in c.most_common(k + 3))

    hdr = "| design group | scenario | n | CRB = ∞ | median CRB SD (cell) | floor (θ known) | Bayes bound | prior SD | Bayes / prior | Bayes / prior, design-level | Bayes, σ_Q = 3e-3 |"
    sep = "|---|---|---|---|---|---|---|---|---|---|---|"

    def table(title, items):
        L.append(f"\n**{title}**\n"); L.append(hdr); L.append(sep)
        for block, scen, h, g, label in items:
            x = row(block, scen, h, g)
            if x is None: continue
            o, rs = x
            bn = "–" if o["bayes_hi_noise"] is None else f"{o['bayes_hi_noise']:.2f}"
            L.append(f"| {g} | {label} | {o['n']} | {o['ninf']}/{o['n']} | {f2(o['crb'])} | {o['floor']:.2f} | {o['bayes']:.2f} | "
                     f"{o['prior']:.2f} | {o['ratio']:.2f} | {o['ratio_d']:.2f} | {bn} |")

    def unid_table(title, items, params):
        L.append(f"\n**{title}** (share of designs where the parameter lies mainly in the numerical null space / in the "
                 "data-weaker-than-prior space λ < 1)\n")
        L.append("| group | scenario | " + " | ".join(params) + " | dominant posterior direction (top params, count) |")
        L.append("|---|---|" + "---|" * len(params) + "---|")
        for block, scen, h, g, label in items:
            rs = G.get((block, scen, h, g), [])
            if not rs: continue
            u = unid(rs, params)
            L.append(f"| {g} | {label} | " + " | ".join(f"{u[p][0]:.2f} / {u[p][1]:.2f}" for p in params) + f" | {top_dirs(rs)} |")

    # ---- temperature
    T = [("temperature", s, h, g, f"{s} (h={h})") for g in ("T", "O") for h in (10, 100)
         for s in ("S0", "S1", "S1b", "S1c", "S2", "S3", "S4")]
    table("Temperature block (25 °C query at 0.4C; references at the same current)", T)
    unid_table("Temperature-law and plating parameters, temperature block (h = 10)",
               [x for x in T if x[2] == 10], TEMP + ("L_ref", "phi_pl", "k_pl"))
    table("Features added (sensitivity; assumed feature noise)", [("temperature_feat", s, 10, g, s) for g in ("T", "O") for s in ("S1", "S1c", "S4")])
    # ---- cold
    C = [("cold", s, 10, g, lab) for g in ("O", "T") for s, lab in
         (("K0", "K0: −5 °C query, none"), ("K1", "K1: −5 °C query, ref 25"), ("K2", "K2: −5 °C query, refs 25+45"),
          ("K3", "K3: −5 °C query, ref −5 (same)"), ("K4", "K4: 25 °C query, refs −5+45 (bracket)"), ("K5", "K5: 25 °C query, ref 45"))]
    table("Cold-query block (UMich-like −5 / 25 / 45 °C)", C)
    unid_table("Cold block", C, TEMP + ("phi_pl", "k_pl", "w_pl"))
    # ---- hot
    H = [("hot", s, 10, g, lab) for g in ("T", "O") for s, lab in
         (("Ha", "(a) ref 35"), ("Hb", "(b) ref 40"), ("Hc", "(c) ref 25"), ("Hd", "(d) refs 25+35"), ("He", "(e) none"))]
    table("Hot-query block (45 °C query)", H)
    unid_table("Hot block", H, TEMP + ("L_ref",))
    # ---- manufacturing with theory floor
    L.append("\n**Manufacturing block (references at the query's protocol)**\n")
    L.append("| group | k | n | CRB=∞ | median CRB SD (cell) | theory σ_L √(1+1/k) | theory σ_ν √(1+1/k) | CRB / theory σ_ν | n numerically-null θ dirs | θ params null in > 50 % of designs |")
    L.append("|---|---|---|---|---|---|---|---|---|---|")
    for g in ("T", "O", "P"):
        for k in (1, 2, 4):
            rs = G.get(("manufacturing", f"M{k}", 10, g), [])
            if not rs: continue
            th_L = [r["sig_eL"] * math.sqrt(1 + 1 / k) for r in rs]
            th_n = [r["sig_nu"] * math.sqrt(1 + 1 / k) for r in rs]
            rat = [(r["cell"]["crb"] if r["cell"]["crb"] is not None else math.inf) / (r["sig_nu"] * math.sqrt(1 + 1 / k)) for r in rs]
            c = Counter(p for r in rs for p in r["null_params"])
            ninf = sum(1 for r in rs if r["cell"]["crb"] is None or not math.isfinite(r["cell"]["crb"]))
            L.append(f"| {g} | {k} | {len(rs)} | {ninf}/{len(rs)} | {f2(med([r['cell']['crb'] for r in rs]))} | {med(th_L):.2f} | {med(th_n):.2f} | "
                     f"{f2(med(rat))} | {med([r['n_null'] for r in rs]):.0f} | {', '.join(p for p, n in c.most_common() if n > len(rs) / 2)} |")
            J[f"manufacturing|M{k}|{g}|theory"] = dict(theory_L=med(th_L), theory_nu=med(th_n), crb_over_theory=med(rat))
    # ---- current
    for q, lab in (("I25", "2.5C query"), ("I10", "1C query")):
        names = {"I25": dict(C0="none", C1="0.5C", C2="0.5C + 1C", C3="2.5C (same)", C4="1C + 4C (bracket)", C5="4C (harsher)"),
                 "I10": dict(C0="none", C1="0.5C", C2="0.5C + 0.7C", C3="1C (same)", C4="0.5C + 2C (bracket)", C5="2C (harsher)")}[q]
        items = [(f"current_q{q}", s, 10, g, names[s]) for g in ("P", "O") for s in ("C0", "C1", "C2", "C3", "C4", "C5")]
        table(f"Current block, {lab} at 25 °C (references at the same temperature)", items)
        unid_table(f"Current block, {lab}", items, PLATING + ("gamma_c", "L_ref"))
    # ---- formation
    F = [("formation", s, 10, g, lab) for g in ("T", "O", "P") for s, lab in
         (("F0", "F0: new-process query only"), ("F1", "F1: + 2 base-process refs"), ("F2", "F2: F1 + 1 new-process ref"))]
    table("Formation block (query from the new process, same protocol)", F)
    dl = ["delta_lli_form", "delta_n_sei", "delta_r0", "delta_r1", "delta_a_lo", "delta_a_act", "delta_L_ref"]
    unid_table("Formation shift δ", F, tuple(dl))
    open(out_md, "w").write("\n".join(L) + "\n")
    json.dump(J, open(out_json, "w"), indent=1)


if __name__ == "__main__":
    main(*sys.argv[1:4])
