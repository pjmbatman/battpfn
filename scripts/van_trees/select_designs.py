"""Select Tongji-like (T), ordinary hotter-is-shorter (O) and plating-stress (P) designs from the prior.

Stage 1: 4096 prior designs (seeds 920000-920007 x 512), simulated deterministically at 0.4C CC-CV charge / 1C
discharge at 25, 35, 45 degC, and at 25 degC with 0.5C and 2.5C charge.
Stage 2 (T, O candidates): L_ref rescaled (a prior coordinate, kept inside its clip) so that EOL25 ~ 220 EFC, re-simulated;
final criteria (real Tongji pattern):
  T strict: EOL25 in [150, 300], EOL35 / EOL25 in [2.2, 4.0], EOL45 / EOL25 in [1.4, 2.2], loss100(45)/loss100(25) in [0.7, 1.43]
  T (used, strict first, then filled up to 16): EOL35 / EOL25 in [2.0, 4.5], EOL45 / EOL25 in [1.3, 2.6], loss ratio [0.6, 1.6]
  O: EOL25 in [150, 300], EOL35 / EOL25 < 0.9, EOL45 / EOL35 < 0.9
  P: (no rescaling) EOL at 0.4C 25 degC in [150, 3000], EOL(2.5C) in [40, 0.4 EOL(0.5C)], plating share of the lithium
     loss at EOL(2.5C) >= 0.4, at EOL(0.5C) <= 0.1
Usage: python select_designs.py OUT.pkl
"""
import sys, os, pickle, time, json
import numpy as np
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
NW, NT = 8, 2


def _work(args):
    import torch; torch.set_num_threads(NT)
    import fim_lib as F
    items, E_end, growth = args
    cells = [F.make_cell(t, F.protocol(t, c_ch=c, T_C=T)) for t, c, T in items]
    P = F.to_P(cells, [x[0]["u_pe"] for x in items], [x[0]["u_ne"] for x in items])
    g = F.e_grid(E_end, growth)
    o = F.run_fixed(P, g, features=False, states=True)
    return g, o["Q"], o["LLI_pl"], o["LLI"]


def sim(items, E_end=4000, growth=0.06):
    ch = np.array_split(np.arange(len(items)), NW)
    with Pool(NW) as pool:
        res = pool.map(_work, [([items[i] for i in c], E_end, growth) for c in ch])
    g = res[0][0]
    return g, np.concatenate([r[1] for r in res]), np.concatenate([r[2] for r in res]), np.concatenate([r[3] for r in res])


def summarise(g, Q, thr=0.8):
    import fim_lib as F
    e = F.eol(g, Q, thr)
    soh = Q / Q[:, :1]
    l100 = np.array([1 - np.interp(100, g[np.isfinite(s)], s[np.isfinite(s)]) if np.isfinite(s[g <= 101]).all() else np.nan
                     for s in soh])
    return e, l100


def main(out):
    import fim_lib as F
    t0 = time.time()
    D = []
    for sd in range(920000, 920008):
        D += F.sample_designs(512, sd)
    PR1 = [(0.4, 25.0), (0.4, 35.0), (0.4, 45.0), (0.5, 25.0), (2.5, 25.0)]
    items = [(t, c, T) for t in D for c, T in PR1]
    g, Q, LPL, LLI = sim(items)
    e, l100 = summarise(g, Q)
    n = len(PR1)
    E = e.reshape(-1, n); L100 = l100.reshape(-1, n)
    soh = (Q / Q[:, :1])
    # plating share of lithium loss at EOL
    share = np.full(len(Q), np.nan)
    for i in range(len(Q)):
        if np.isfinite(e[i]):
            j = min(np.searchsorted(g, e[i]), len(g) - 1)
            share[i] = LPL[i, j] / max(LLI[i, j], 1e-9)
    SH = share.reshape(-1, n)
    print(f"stage1 {len(D)} designs {time.time() - t0:.0f}s", flush=True)
    r35, r45 = E[:, 1] / E[:, 0], E[:, 2] / E[:, 0]
    fin = np.isfinite(E[:, :3]).all(1) & (E[:, 0] > 20)
    candT = np.where(fin & (r35 >= 1.8) & (r45 >= 1.1) & (r45 <= 3.0))[0]
    candO = np.where(fin & (r35 < 0.9) & (E[:, 2] / E[:, 1] < 0.9))[0]
    rng = np.random.default_rng(0)
    candO = rng.permutation(candO)[:120]
    print("candidates T", len(candT), "O", len(candO), flush=True)
    candT_set = set(candT.tolist()); candO_set = set(candO.tolist())
    # stage 2: rescale L_ref -> EOL25 ~ 220
    S2 = []
    for i in list(candT) + list(candO):
        t = dict(D[i]); f = 220.0 / E[i, 0]
        Lnew = t["L_ref"] * f
        if not (150.0 <= Lnew <= 2.0e4): continue
        t["L_ref"] = Lnew; t["_rescale"] = f; t["_stage1"] = int(i)
        S2.append(t)
    for it in range(2):
        items = [(t, c, T) for t in S2 for c, T in PR1[:3]]
        g2, Q2, _, _ = sim(items, E_end=4000, growth=0.05)
        e2, l2 = summarise(g2, Q2)
        E2 = e2.reshape(-1, 3); L2 = l2.reshape(-1, 3)
        if it == 0:                                       # second, finer rescale
            for k, t in enumerate(S2):
                if np.isfinite(E2[k, 0]) and E2[k, 0] > 0:
                    f = 220.0 / E2[k, 0]
                    if 150.0 <= t["L_ref"] * f <= 2.0e4:
                        t["L_ref"] *= f; t["_rescale"] *= f
    T, O = [], []
    for k, t in enumerate(S2):
        e25, e35, e45 = E2[k]; l25, l45 = L2[k, 0], L2[k, 2]
        t["_eol"] = dict(e25=e25, e35=e35, e45=e45, l100_25=l25, l100_45=l45)
        if not (150 <= e25 <= 300): continue
        t["_strict"] = bool(2.2 <= e35 / e25 <= 4.0 and 1.4 <= e45 / e25 <= 2.2 and 0.7 <= l45 / l25 <= 1.43)
        if t["_stage1"] in candT_set and 2.0 <= e35 / e25 <= 4.5 and 1.3 <= e45 / e25 <= 2.6 and 0.6 <= l45 / l25 <= 1.6:
            T.append(t)
        elif t["_stage1"] in candO_set and e35 / e25 < 0.9 and e45 / e35 < 0.9:
            O.append(t)
    # P: plating-stress designs
    Pd = []
    for i in range(len(D)):
        e04, e05, e25c = E[i, 0], E[i, 3], E[i, 4]
        if not (np.isfinite(e04) and np.isfinite(e05) and np.isfinite(e25c)): continue
        if 150 <= e04 <= 3000 and 40 <= e25c <= 0.4 * e05 and SH[i, 4] >= 0.4 and SH[i, 3] <= 0.1:
            t = dict(D[i]); t["_stage1"] = i; t["_rescale"] = 1.0
            t["_eol"] = dict(e04_25=e04, e05=e05, e25c=e25c, share25c=SH[i, 4], share05=SH[i, 3]); Pd.append(t)
    print(f"final T {len(T)} O {len(O)} P {len(Pd)}  {time.time() - t0:.0f}s", flush=True)
    rng = np.random.default_rng(1)
    pick = lambda L_, n: [L_[j] for j in sorted(rng.permutation(len(L_))[:n])]
    strict = [t for t in T if t["_strict"]]; loose = [t for t in T if not t["_strict"]]
    selT = strict[:16] + pick(loose, max(0, 16 - len(strict)))
    sel = dict(T=selT, O=pick(O, 12), P=pick(Pd, 10))
    s2tab = [dict(stage1=t["_stage1"], rescale=t["_rescale"], **{k: float(v) for k, v in t["_eol"].items()}) for t in S2]
    # prior mass of the Tongji pattern (stage 1, unrescaled, all designs with finite EOLs): ratio criteria only
    ok = fin
    mass = dict(n=int(ok.sum()), r35_ge_2p2=float(np.mean(r35[ok] >= 2.2)),
                tongji_ratio=float(np.mean((r35[ok] >= 2.2) & (r35[ok] <= 4) & (r45[ok] >= 1.4) & (r45[ok] <= 2.2))),
                hotter_shorter=float(np.mean((r35[ok] < 0.9) & (E[ok, 2] / E[ok, 1] < 0.9))),
                n_T_final=len(T), n_T_strict=int(sum(t["_strict"] for t in T)), n_O_final=len(O), n_P_final=len(Pd), n_stage2=len(S2))
    pickle.dump(dict(sel=sel, mass=mass, s2=s2tab, stage1=dict(E=E, L100=L100, SH=SH, fam=[d["pe_family"] for d in D])), open(out, "wb"))
    json.dump(mass, open(out.replace(".pkl", "_mass.json"), "w"), indent=1)
    print(json.dumps(mass), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
