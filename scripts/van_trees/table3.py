"""Bounds of the paper's use-case table (Table 3) from the scenario results of run_scenarios.py.

Bound = lower bound on the SD of ln EOL of the query (van Trees, eqn 5), relative to its prior SD, h = 10 EFC, median over
the simulated designs of a design group (T: temperature-sensitive designs with a lifetime optimum near 35 degC, O: ordinary
hotter-is-shorter designs, P: designs whose fast-charge lifetime is set by lithium plating). Ranges run over groups.
Manufacturing variation also gets the plain Cramer-Rao bound (absolute SD of ln EOL, cell level) with references at the
query's condition, and the theory floor sigma sqrt(1 + 1/k).

    python scripts/van_trees/table3.py results.json [out.json]
"""
import json, math, sys
from collections import defaultdict


def med(v):
    v = sorted(x if (x is not None and math.isfinite(x)) else math.inf for x in v)
    n = len(v)
    if not n: return float("nan")
    return v[n // 2] if n % 2 else (0.5 * (v[n // 2 - 1] + v[n // 2]) if math.isfinite(v[n // 2]) else math.inf)


def load(path):
    R = json.load(open(path))
    for d in R.values():                       # designs whose 45 degC lifetime is not set by the temperature law
        if d["group"] == "T" and d["sel_eol"].get("l100_25", 1) < 0.03: d["group"] = "Tx"
    G = defaultdict(list)
    for d in R.values():
        for r in d["rows"]:
            if r["cell"]["prior"] > 0: G[(r["block"], r["scen"], r["h"], d["group"])].append(r)
    return G


def ratio(G, block, scen, g, h=10):
    rs = G[(block, scen, h, g)]
    return med([r["cell"]["bayes"] / r["cell"]["prior"] for r in rs])


def table3(G):
    R = lambda b, s, gs, h=10: {g: ratio(G, b, s, g, h) for g in gs}
    out = {
        "query_only_h10": {**{f"temperature|{g}": ratio(G, "temperature", "S0", g) for g in "TO"},
                           **{f"formation|{g}": ratio(G, "formation", "F0", g) for g in "TO"},
                           **{f"current_1C|{g}": ratio(G, "current_qI10", "C0", g) for g in "PO"}},
        "query_only_h100": {f"temperature|{g}": ratio(G, "temperature", "S0", g, 100) for g in "TO"},
        "manufacturing": {f"k{k}|{g}": dict(
            crb_sd=med([r["cell"]["crb"] for r in G[("manufacturing", f"M{k}", 10, g)]]),
            bound_over_prior=med([r["cell"]["bayes"] / r["cell"]["prior"] for r in G[("manufacturing", f"M{k}", 10, g)]]),
            theory_sd=med([r["sig_nu"] * math.sqrt(1 + 1 / k) for r in G[("manufacturing", f"M{k}", 10, g)]]))
            for k in (1, 2, 4) for g in "TOP"},
        "formation": {s: R("formation", s, "TOP") for s in ("F0", "F1", "F2")},
        "current_2.5C_query": {lab: R("current_qI25", s, "PO") for s, lab in
                               (("C0", "query_only"), ("C1", "0.5C"), ("C2", "0.5C+1C"), ("C3", "2.5C_same"),
                                ("C4", "1C+4C_bracket"))},
        "temperature_25C_query": {lab: R(b, s, "T") for b, s, lab in
                                  (("temperature", "S0", "query_only"), ("temperature", "S1", "45C"),
                                   ("temperature", "S1b", "35C"), ("temperature", "S1c", "15C"),
                                   ("temperature", "S2", "35C+45C"), ("temperature", "S3", "35C+45C+55C"),
                                   ("temperature", "S4", "25C_same"))},
        "temperature_bracket_-5C_45C": R("cold", "K4", "OT"),
    }
    return out


def rng(d):
    v = [x for x in d.values()]
    return f"{min(v):.2f}-{max(v):.2f}" if len(v) > 1 else f"{v[0]:.2f}"


if __name__ == "__main__":
    T = table3(load(sys.argv[1]))
    if len(sys.argv) > 2: json.dump(T, open(sys.argv[2], "w"), indent=1)
    print("query only, h = 10:", rng(T["query_only_h10"]), "| h = 100:", rng(T["query_only_h100"]))
    for k in (1, 2, 4):
        m = {g: T["manufacturing"][f"k{k}|{g}"] for g in "TOP"}
        print(f"manufacturing k = {k}: CRB SD " + ", ".join(f"{g} {v['crb_sd']:.2f}" for g, v in m.items())
              + " | bound / prior SD " + ", ".join(f"{g} {v['bound_over_prior']:.2f}" for g, v in m.items()))
    for s, v in T["formation"].items(): print(f"formation {s}:", {g: round(x, 2) for g, x in v.items()}, rng(v))
    for s, v in T["current_2.5C_query"].items(): print(f"current {s}:", {g: round(x, 2) for g, x in v.items()}, rng(v))
    for s, v in T["temperature_25C_query"].items(): print(f"temperature {s}: {v['T']:.2f}")
    print("temperature bracket -5 / 45 C:", rng(T["temperature_bracket_-5C_45C"]))
