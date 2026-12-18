"""Profile likelihood (Raue et al. 2009) along the direction that dominates the CRB of ln L_q.

Synthetic noise-free data y0 = G(theta0). Along v (unit vector in standardised theta space, eigenvector of the
nuisance-marginalised information S), theta = theta0 + t v + (complement), every other theta coordinate, all
campaign shifts, cell nuisances and capacity offsets are refitted (chord Gauss-Newton / Levenberg-Marquardt with the
Jacobian frozen at theta0, true simulator residuals; nuisances keep their unit prior). Records chi2(t) and the
design-level ln L_q (query cell with nuisance 0) and the fitted-cell ln L_q.
Linearisation predicts chi2(t) = lambda t^2 and Delta ln L_q = t (g~ . v).
Usage: python profile_lik.py designs.pkl JACDIR OUT.json KEY:BLOCK:SCEN[:h] ...
"""
import sys, os, json, pickle, math, time
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "2")          # two threads per job, as the paper run: identical profiles
import numpy as np
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)

TGRID = [-3.0, -2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0, 3.0]
NIT = 7


def job(args):
    import torch; torch.set_num_threads(2)
    import fim_lib as F, fim_analysis as A, run_scenarios as RS
    dp, jdir, key, block, scen, h = args
    t0c = time.time()
    sel = pickle.load(open(dp, "rb"))["sel"]
    t = sel[key[0]][int(key[1:])]
    D = A.Design(f"{jdir}/{key}.npz", t)
    sc = [s for s in RS.scenarios(key[0]) if s[0] == block and s[1] == scen and s[4] == h][0]
    _, _, q, refs, h, form, feat = sc
    cells = [(q, "q", False)] + [(p, "r", False) for p in refs]
    J, w, names, nth, g, gd = A.build(D, cells, h)
    b = A.bounds(J, w, nth, g, gd)
    lam_all, proj = b["lam"], b["design"]["proj"]
    # direction dominating the posterior (Van Trees) variance of ln L_q within the prior range: max proj^2 / (lambda + 1)
    i = int(np.argmax(proj ** 2 / (lam_all + 1.0)))
    v = b["V"][:, i]; lam = float(b["lam"][i]); gtv = float(b["design"]["gt"] @ v)
    if gtv < 0: v, gtv = -v, -gtv
    npar = J.shape[1]
    th_spec, nu_spec = D.th, D.nu
    nnu = len(nu_spec)
    camps = []
    for p, role, sib in cells:
        if (p, sib) not in camps: camps.append((p, sib))
    grid = D.grid
    dEk = np.maximum(1.0, np.gradient(grid))
    # observed index sets, same as build()
    obs = []
    for c, (p, role, sib) in enumerate(cells):
        ks = np.where(grid <= A.h_eff(D, p, h) + 1e-9)[0] if role == "q" else np.arange(D.win7[p])
        obs.append(ks[np.isfinite(D.base[p]["lnQ"][ks])])
    y0 = np.concatenate([D.base[p]["lnQ"][obs[c]] for c, (p, _, _) in enumerate(cells)])
    W = w
    prior_mask = np.zeros(npar); prior_mask[nth:] = 1.0             # unit prior on all nuisances
    # complement basis: theta coordinates orthogonal to v, plus all nuisances
    Bth = np.linalg.svd(np.eye(nth) - np.outer(v, v))[0][:, :nth - 1]
    B = np.zeros((npar, npar - 1)); B[:nth, :nth - 1] = Bth; B[nth:, nth - 1:] = np.eye(npar - nth)
    JB = J @ B
    H0 = (JB * W[:, None]).T @ JB + np.diag(B.T @ prior_mask)

    def phi_to_sims(phis):
        """phis: list of full standardised vectors -> cells to simulate (all scenario cells + design-level query)."""
        cl, up, un = [], [], []
        for phi in phis:
            tt = dict(t)
            for k, (n, kind, sd, fd) in enumerate(th_spec):
                if phi[k] != 0: tt = F.apply_theta(tt, n, kind, phi[k] * sd)
            for c, (p, role, sib) in enumerate(cells):
                o = nth + len(camps) + c * (nnu + 1)
                nu = {n: phi[o + j] * sd for j, (n, sd) in enumerate(nu_spec)}
                nu["eL"] = nu.get("eL", 0.0) + phi[nth + camps.index((p, sib))] * D.camp_sd
                _, c_, T_ = RS_PROTOS[p]
                cl.append(F.make_cell(tt, F.protocol(tt, c_ch=c_, T_C=T_), nu))
            _, c_, T_ = RS_PROTOS[q]
            cl.append(F.make_cell(tt, F.protocol(tt, c_ch=c_, T_C=T_)))
        P = F.to_P(cl, [t["u_pe"]] * len(cl), [t["u_ne"]] * len(cl))
        o = F.run_fixed(P, grid, features=False)
        return o["Q"]

    import fisher_run as FR
    RS_PROTOS = [(n, c, T) for n, c, T in FR.PROTOS]
    nc = len(cells) + 1
    # linear starting point z(t) = 0 because v is an eigenvector of S (decoupled); start from it
    Z = [np.zeros(npar - 1) for _ in TGRID]
    hist = []
    best = [None] * len(TGRID)
    mu = 1e-3 * np.trace(H0) / len(H0)
    for it in range(NIT + 1):
        phis = [tt_ * np.r_[v, np.zeros(npar - nth)] + B @ z for tt_, z in zip(TGRID, Z)]
        Q = phi_to_sims(phis)
        rec = []
        for k, phi in enumerate(phis):
            Qk = Q[k * nc:(k + 1) * nc]
            lnQ = np.log(np.clip(Qk, 1e-9, None))
            y = []
            for c in range(len(cells)):
                o = nth + len(camps) + c * (nnu + 1) + nnu
                y.append(lnQ[c, obs[c]] + phi[o] * D.sig_mfg)
            y = np.concatenate(y)
            r = y - y0
            ok = np.isfinite(r)
            chi2 = float((W[ok] * r[ok] ** 2).sum() + (prior_mask * phi ** 2).sum()) if ok.all() else float("inf")
            eol_d = float(F.eol(grid, Qk[-1:])[0]); eol_c = float(F.eol(grid, Qk[:1])[0])
            if best[k] is None or chi2 < best[k]["chi2"]:
                best[k] = dict(t=TGRID[k], chi2=chi2, lnL_design=math.log(eol_d) if np.isfinite(eol_d) and eol_d > 0 else None,
                               lnL_cell=math.log(eol_c) if np.isfinite(eol_c) and eol_c > 0 else None, it=it)
            rec.append(chi2)
            if it < NIT and ok.all():
                grad = JB.T @ (W * r) + B.T @ (prior_mask * phi)
                Z[k] = Z[k] - np.linalg.solve(H0 + mu * np.eye(len(H0)), grad)
            elif it < NIT:
                Z[k] = 0.5 * Z[k]
        hist.append(rec)
    base = [b_ for b_ in best if b_["t"] == 0.0][0]
    for b_ in best:
        b_["dchi2"] = b_["chi2"] - base["chi2"]
        b_["dlnL_design"] = (b_["lnL_design"] - base["lnL_design"]) if b_["lnL_design"] is not None and base["lnL_design"] is not None else None
        b_["lin_dchi2"] = lam * b_["t"] ** 2; b_["lin_dlnL"] = gtv * b_["t"]
    return dict(key=key, block=block, scen=scen, h=h, lam=lam, gtv=gtv, direction=A.describe_vec(v, D.th_names, 6),
                crb_design=b["design"]["crb"], prior_design=b["design"]["prior"], profile=best, chi2_hist=hist,
                sec=time.time() - t0c)


def main(argv):
    dp, jdir, out = argv[:3]
    jobs = []
    for s in argv[3:]:
        parts = s.split(":")
        jobs.append((dp, jdir, parts[0], parts[1], parts[2], int(parts[3]) if len(parts) > 3 else 10))
    with Pool(min(8, len(jobs))) as pool:
        res = pool.map(job, jobs)
    json.dump(res, open(out, "w"), indent=1)
    for r in res:
        print(r["key"], r["scen"], f"lam={r['lam']:.3g} gtv={r['gtv']:.3g}", r["direction"])
        for b in r["profile"]:
            print(f"   t={b['t']:+.1f} dchi2={b['dchi2']:.3g} (lin {b['lin_dchi2']:.3g})  dlnL={b['dlnL_design']} (lin {b['lin_dlnL']:.3g})")


if __name__ == "__main__":
    main(sys.argv[1:])
