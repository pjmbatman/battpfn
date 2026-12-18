"""All four use-case blocks x scenarios x designs: CRB, Bayesian bound, prior SD, null / weak directions.
Usage: python run_scenarios.py designs.pkl JACDIR OUT.json"""
import sys, os, json, pickle, math
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")          # single-threaded linear algebra: bit-identical results.json across machines
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import fim_analysis as A

T15, T25, T35, T45, T55, I05, I07, I10, I20, I25, I40, TM5, T05, T10, T20, T30, T40, T50 = range(18)


def scenarios(group):
    p0 = I25 if group == "P" else T25
    S = []
    if group in ("T", "O"):
        temp = dict(S0=[], S1=[T45], S1b=[T35], S1c=[T15], S2=[T35, T45], S3=[T35, T45, T55], S4=[T25])
        for h in (10, 100):
            for k, refs in temp.items():
                S.append(("temperature", k, T25, refs, h, False, False))
        for k in ("S1", "S1c", "S4"):
            S.append(("temperature_feat", k, T25, temp[k], 10, False, True))
        # cold-query block (UMich-like -5 / 25 / 45 degC grid)
        for k, q, refs in (("K0", TM5, []), ("K1", TM5, [T25]), ("K2", TM5, [T25, T45]), ("K3", TM5, [TM5]),
                           ("K4", T25, [TM5, T45]), ("K5", T25, [T45])):
            S.append(("cold", k, q, refs, 10, False, False))
        # hot-query block (45 degC query; Tongji-like T* ~ 35 degC)
        for k, refs in (("Ha", [T35]), ("Hb", [T40]), ("Hc", [T25]), ("Hd", [T25, T35]), ("He", [])):
            S.append(("hot", k, T45, refs, 10, False, False))
        # single-reference temperature scan for the 25 and 45 degC queries
        for q in (T25, T45):
            for p in (TM5, T05, T10, T15, T20, T25, T30, T35, T40, T45, T50, T55):
                S.append((f"tscan_q{A.PROTO_NAMES[q]}", A.PROTO_NAMES[p], q, [p], 10, False, False))
    for k in (1, 2, 4):
        S.append(("manufacturing", f"M{k}", p0, [p0] * k, 10, False, False))
    S.append(("manufacturing", "M0", p0, [], 10, False, False))
    for q, sets in ((I25, dict(C0=[], C1=[I05], C2=[I05, I10], C3=[I25], C4=[I10, I40], C5=[I40])),
                    (I10, dict(C0=[], C1=[I05], C2=[I05, I07], C3=[I10], C4=[I05, I20], C5=[I20]))):
        if group == "T": continue
        for k, refs in sets.items():
            S.append((f"current_q{A.PROTO_NAMES[q]}", k, q, refs, 10, False, False))
    for k, base_refs, sib_refs in (("F0", [], []), ("F1", [p0, p0], []), ("F2", [p0, p0], [p0])):
        S.append(("formation", k, p0, (base_refs, sib_refs), 10, True, False))
    return S


def run_design(D, group):
    res = []
    for block, name, q, refs, h, form, feat in scenarios(group):
        if form:
            base_refs, sib_refs = refs
            cells = [(q, "q", True)] + [(p, "r", False) for p in base_refs] + [(p, "r", True) for p in sib_refs]
        else:
            cells = [(q, "q", False)] + [(p, "r", False) for p in refs]
        if not all(D.valid[c[0]] for c in cells) or not np.isfinite(D.eol8[q]):
            continue                                        # protocol not runnable for this design / EOL beyond grid
        J, w, names, nth, g, gd = A.build(D, cells, h, form=form, features=feat)
        b = A.bounds(J, w, nth, g, gd)
        thn = names[:nth]
        gq = {n: float(g[i]) for i, n in enumerate(names) if n.startswith("q0_") or n.startswith("camp_")}
        camp_q = [n for n in names if n.startswith("camp_")][0]      # the query's campaign (first listed)
        sig_nu = math.sqrt(sum(v ** 2 for n, v in gq.items() if n.startswith("q0_")))
        sig_eL = abs(gq.get("q0_eL", 0.0)); sig_camp = abs(gq[camp_q])
        lam, V, nm = b["lam"], b["V"], b["nullmask"]
        nullfrac = A.null_fraction(V, nm)
        weakfrac = A.null_fraction(V, lam < 1.0)
        r = dict(block=block, scen=name, q=A.PROTO_NAMES[q], h=h, n_null=int(nm.sum()), n_weak=int((lam < 1).sum()),
                 sig_nu=sig_nu, sig_eL=sig_eL, sig_camp=sig_camp,
                 n_theta=nth, lam_max=float(lam.max()),
                 null_params=[thn[i] for i in np.argsort(-nullfrac) if nullfrac[i] > 0.5],
                 weak_params=[thn[i] for i in np.argsort(-weakfrac) if weakfrac[i] > 0.5],
                 nullfrac={thn[i]: float(nullfrac[i]) for i in range(nth)},
                 weakfrac={thn[i]: float(weakfrac[i]) for i in range(nth)})
        for tag in ("cell", "design"):
            bb = b[tag]
            r[tag] = {k: bb[k] for k in ("crb", "crb_nonnull", "floor", "null_overlap", "unresolved", "bayes", "prior")}
            gt = bb["gt"]; proj = bb["proj"]; gn = np.linalg.norm(gt) + 1e-300
            # the three smallest-eigenvalue directions and the three directions contributing most to the CRB
            r[tag]["weakest"] = [dict(lam=float(lam[i]), overlap=float(abs(proj[i]) / gn), vec=A.describe_vec(V[:, i], thn))
                                 for i in range(3)]
            # contribution to the CRB, null directions taken at the null tolerance (ranking only)
            con = proj ** 2 / np.maximum(lam, A.NULL_REL * lam.max())
            order = np.argsort(-con)[:3]
            r[tag]["dominant"] = [dict(lam=float(lam[i]), overlap=float(abs(proj[i]) / gn), contrib=float(con[i]),
                                       null=bool(nm[i]), vec=A.describe_vec(V[:, i], thn), idx=int(i)) for i in order]
            # directions dominating the posterior (prior + data) variance: proj^2 / (lambda + 1)
            conb = proj ** 2 / (lam + 1.0)
            r[tag]["dominant_bayes"] = [dict(lam=float(lam[i]), overlap=float(abs(proj[i]) / gn), contrib=float(conb[i]),
                                             share=float(conb[i] / conb.sum()), vec=A.describe_vec(V[:, i], thn, 5))
                                        for i in np.argsort(-conb)[:3]]
        if block in ("temperature", "cold", "hot", "current_qI25", "current_qI10") and not feat:
            J2, w2, _, _, g2, gd2 = A.build(D, cells, h, form=form, features=False, sigQ=3e-3)
            b2 = A.bounds(J2, w2, nth, g2, gd2)
            r["cell"]["crb_sigQ3e-3"] = b2["cell"]["crb"]; r["design"]["crb_sigQ3e-3"] = b2["design"]["crb"]
            r["cell"]["bayes_sigQ3e-3"] = b2["cell"]["bayes"]; r["design"]["bayes_sigQ3e-3"] = b2["design"]["bayes"]
        for nr in (1e-7, 1e-11):                          # sensitivity of the CRB to the numerical-null tolerance
            b3 = A.bounds(J, w, nth, g, gd, null_rel=nr)
            for tag in ("cell", "design"):
                r[tag][f"crb_null{nr:.0e}"] = b3[tag]["crb"]
        r["h_eff"] = A.h_eff(D, q, h)
        res.append(r)
    return res


def main(dp, jdir, out, keys=None):
    sel = pickle.load(open(dp, "rb"))["sel"]
    allres = {}
    keys = set(keys.split(",")) if keys else None
    for g in ("T", "O", "P"):
        for i, t in enumerate(sel[g]):
            key = f"{g}{i:02d}"; fn = f"{jdir}/{key}.npz"
            if not os.path.exists(fn) or (keys and key not in keys): continue
            D = A.Design(fn, t)
            allres[key] = dict(group=g, eol={A.PROTO_NAMES[p]: D.eol8[p] for p in range(len(A.PROTO_NAMES))},
                               nan_fd={f"{A.PROTO_NAMES[p]}_{k}": v for (p, k), v in D.nanfrac.items() if v},
                               sigQ=D.sigQ, camp_sd=D.camp_sd, sd_eL=D.sd_eL, family=t["pe_family"],
                               T_star_C=t["T_star"] - 273.15, sel_eol={k: float(v) for k, v in t["_eol"].items()},
                               rows=run_design(D, g))
            print(key, "done", flush=True)
    json.dump(allres, open(out, "w"), default=lambda x: None if (isinstance(x, float) and not math.isfinite(x)) else x)


if __name__ == "__main__":
    main(*sys.argv[1:5])
