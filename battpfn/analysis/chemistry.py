"""Predictions behind Fig 5 (generalisation across chemistries): every cell with a measured EOL of the designs with at
least three cells, of seven chemistry families, predicted from the prediction start h with k = 0, 1, 2, 4 reference
cells of its own design.

Query set: every cell of the family's designs (>= 3 cells) whose SOH reaches 0.8 (measured EOL) and that has an
accepted prediction start h (default 10 EFC) before its EOL.
References: the first k other cells of the same design with an identical cycling protocol, in registry order (relation
label "same design"); a query enters k only if it has at least k such cells.
Example cells (panel a): one fixed cell per family (EXAMPLES), with dense predicted SOH bands.
Per prediction: the evaluation's own scores (Evaluator.episode) and the EOL quantiles (10/50/90 %).

    python -m battpfn.analysis.chemistry [--h 10] [--model battpfn_s0]   ->  <records>/analysis/chemistry_h10.json
"""
import collections, time

import numpy as np

from ..data.registry import build_registry, proto_diff
from ..evaluation.decode import eol as eol_of
from ..evaluation.evaluator import Evaluator, load_model

from ..features import soh_anchor
from .common import ORDER, r4, down, predictive_band, weights, cli, out_path, setup_device, write_json

EXAMPLES = {"NMC": "Stanford_Nova_Regular_Ref_100", "NCA": "Tongji1_CY25-025_1--1", "LFP": "MATR_b2c21",
            "LCO": "CALCE_CS2_35", "LCO-NMC": "HNEI_18650_NMC_LCO_25C_0-100_0.5-1.5C_a", "NMC-NCA": "Tongji3_CY25-05_1--1",
            "Na": "NA-ion_270040-3-3-54"}
KS = (0, 1, 2, 4)
MIN_CELLS = 3                                # designs with at least this many cells
REL_SAME_DESIGN = 1


def same_protocol_refs(info, members, qi):
    """Other cells of the query's design with an identical protocol (registry order)."""
    return [o for o in members if o != qi and proto_diff(info[qi]["proto"], info[o]["proto"]) == []]


def run(model_name="battpfn_s0", h_start=10.0, device=None, log=print, rate_fix=False):
    t0 = time.time()
    cells, info, _ = build_registry(rate_fix=rate_fix)   # the bundled Fig 5 run: without the C-rate input correction
    model, _ = load_model(weights(model_name), device)
    ev = Evaluator(model, cells, device=device); ev.cur_rel = REL_SAME_DESIGN
    G = collections.defaultdict(list)
    for r in info: G[r["group"]].append(r["i"])
    designs = {c: sorted([g for g, ms in G.items() if info[ms[0]]["family"] == c and len(ms) >= MIN_CELLS],
                         key=lambda g: (-len(G[g]), g)) for c in ORDER}
    measured_eol = lambda i: eol_of(cells[i]["cyc"]["efc_all"], cells[i]["cyc"]["soh_all"])
    temps = {r["name"]: round(r["proto"]["T"], 2) for r in info if r["name"] in EXAMPLES.values() and r["proto"]}
    out = dict(meta=dict(model=model_name, h=h_start, ks=list(KS), min_cells=MIN_CELLS, examples=EXAMPLES, temperatures=temps),
               queries=[])
    for c in ORDER:
        for g in designs[c]:
            ms = G[g]
            for qi in ms:
                cy = cells[qi]["cyc"]; e = measured_eol(qi)
                base = dict(chem=c, group=g, design=info[qi]["design"], lab=info[qi]["lab"], dataset=info[qi]["dataset"],
                            cell=info[qi]["name"], qi=int(qi), n_design=len(ms))
                if not np.isfinite(e):
                    out["queries"].append(dict(base, skip="no measured EOL")); continue
                hs = {float(cy["_hnom"][j]): j for j in ev.horizons(qi) if 0 < cy["efc"][j] < e}
                if h_start not in hs:
                    out["queries"].append(dict(base, skip=f"no start at h = {h_start:g} EFC")); continue
                jh = hs[h_start]
                c1 = same_protocol_refs(info, ms, qi); refs = c1[:max(KS)]
                is_ex = info[qi]["name"] == EXAMPLES[c]
                rec = dict(base, eol=round(float(e), 2), h=h_start, jh=int(jh), soh_h=round(float(soh_anchor(cy["soh"], jh)), 4),
                           refs=[info[o]["name"] for o in refs], n_same_protocol=len(c1), example=is_ex, pred={})
                end = float(np.nanmax(cy["efc_all"][np.isfinite(cy["soh_all"])]))
                for k in KS:
                    if k > len(refs): continue
                    ctx = np.array(refs[:k], dtype=np.int64)
                    m = ev.episode(qi, ctx, jh)
                    if m is None: continue
                    tmax = None
                    if is_ex:
                        _, T = predictive_band(ev, model, qi, ctx, h_start, jh, None)
                        tmax = max(end, e, min(float(T[2]), 3 * e)) * 1.1
                    band, T80 = predictive_band(ev, model, qi, ctx, h_start, jh, tmax)
                    p = {kk: (round(float(v), 6) if isinstance(v, float) else v) for kk, v in m.items()}
                    p["t80"] = r4(T80, 2)
                    if band: p["band"] = band
                    rec["pred"][f"full|{k}"] = p
                if is_ex:
                    rec["true"] = dict(zip(("efc", "soh"), down(cy["efc_all"], cy["soh_all"])))
                out["queries"].append(rec)
            log(f"{c:8s} {g:40s} n={len(ms):3d} ({time.time() - t0:.0f} s)")
    return out


def main(argv=None):
    ap = cli(__doc__, "chemistry_h10.json")
    ap.add_argument("--rate-fix", action="store_true", help="apply the C-rate input correction of 13 cells (not applied in the bundled run)")
    ap.add_argument("--h", type=float, default=10.0, help="prediction start (EFC), one of 10, 20, 50, 100")
    ap.add_argument("--model", default="battpfn_s0")
    a = ap.parse_args(argv)
    dev = setup_device(a)
    o = out_path(a, f"chemistry_h{a.h:g}.json") if not a.out else out_path(a, None)
    print("wrote", write_json(run(a.model, a.h, dev, rate_fix=a.rate_fix), o))


if __name__ == "__main__":
    main()
