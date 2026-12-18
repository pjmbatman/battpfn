"""Fisher information, Cramer-Rao bounds and null spaces from the finite-difference Jacobians (fisher_run.py output).

Coordinates are standardised: every design coordinate theta_i, formation shift delta_k, campaign shift c_p, cell
nuisance nu_j and capacity offset is measured in units of its prior SD, so the prior precision is the identity.
"""
import json, math
import numpy as np

FORM = [("lli_form", "log", math.log(1.6 / 0.7) / math.sqrt(12)), ("n_sei", "lin", 0.35 / math.sqrt(12)),
        ("r0", "log", math.log(1.2 / 0.85) / math.sqrt(12)), ("r1", "log", math.log(1.6 / 0.63) / math.sqrt(12)),
        ("a_lo", "log", math.log(1.25 / 0.8) / math.sqrt(12)), ("a_act", "lin", 0.14 / math.sqrt(12)),
        ("w_wet", "lin", 1 / math.sqrt(12)), ("L_ref", "log", None)]
FEAT_SD = (0.002, 0.005)      # per-cycle noise of mean discharge / charge voltage (V) and CV time fraction (assumed)
FEAT_OFF = (0.02, 0.05)       # per-cell offset prior sd of the same features (cell-to-cell spread, assumed)
PROTO_NAMES = ["T15", "T25", "T35", "T45", "T55", "I05", "I07", "I10", "I20", "I25", "I40", "Tm5", "T05", "T10", "T20", "T30", "T40", "T50"]


def _eol(grid, Q, thr=0.8):
    soh = Q / Q[:, :1]
    out = np.full(len(Q), np.inf)
    for i in range(len(Q)):
        s = soh[i]
        idx = np.where(np.isfinite(s) & (s < thr))[0]
        if len(idx) == 0: continue
        j = idx[0]
        if j == 0: out[i] = 0.0; continue
        out[i] = grid[j - 1] + (grid[j] - grid[j - 1]) * (s[j - 1] - thr) / (s[j - 1] - s[j])
    return out


class Design:
    """Jacobians of one design: per protocol p, d logQ / d xi (K x n), d feature / d xi, d ln EOL / d xi."""

    def __init__(self, fn, t):
        z = np.load(fn, allow_pickle=False)
        self.t = t
        self.grid = z["grid"]; self.step = float(z["step"])
        self.th = json.loads(str(z["th"])); self.nu = json.loads(str(z["nu"]))
        self.th_names = [x[0] for x in self.th]; self.nu_names = [x[0] for x in self.nu]
        rp, rk, ri = z["rows_p"], z["rows_k"], z["rows_i"]
        Q, Vd, Vc, tcv = z["Q"], z["Vd"], z["Vc"], z["tcv"]
        self.nP = len(PROTO_NAMES)
        self.base, self.dQ_th, self.dQ_nu, self.dF_th, self.dF_nu, self.dE_th, self.dE_nu = {}, {}, {}, {}, {}, {}, {}
        self.eol8, self.win7, self.nanfrac, self.valid = {}, {}, {}, {}
        lnQ = np.log(np.clip(Q, 1e-9, None)); lnQ[~np.isfinite(Q)] = np.nan
        F = np.stack([Vd, Vc, tcv], 2)                                      # (cells, K, 3)
        E8 = np.log(np.clip(_eol(self.grid, Q, 0.8), 1e-6, None))
        s = self.step
        for p in range(self.nP):
            m = rp == p
            ib = np.where(m & (rk == "base"))[0][0]
            self.base[p] = dict(lnQ=lnQ[ib], F=F[ib], soh=Q[ib] / Q[ib, 0])
            self.eol8[p] = float(np.exp(E8[ib]))
            soh = Q[ib] / Q[ib, 0]
            ok = np.isfinite(soh)
            below = np.where(ok & (soh < WIN_SOH))[0]
            if not ok.any() or not np.isfinite(soh[0]):
                k7 = 0
            else:
                k7 = below[0] + 1 if len(below) else int(np.where(ok)[0].max()) + 1   # include the record past EOL
            self.valid[p] = bool(ok.sum() >= 3)
            self.win7[p] = k7                                               # reference observed for k < k7
            for kind, names, dQ, dF, dE in (("th", self.th, self.dQ_th, self.dF_th, self.dE_th),
                                            ("nu", self.nu, self.dQ_nu, self.dF_nu, self.dE_nu)):
                n = len(names)
                A = np.zeros((len(self.grid), n)); B = np.zeros((len(self.grid), n, 3)); e = np.zeros(n)
                nbad = 0
                for i in range(n):
                    r = np.where(m & (rk == kind) & (ri == i))[0]
                    fd = names[i][3] if kind == "th" else "c"
                    if fd == "c":
                        a, b = r[0], r[1]                                    # +h, -h
                        d = lambda X: (X[a] - X[b]) / (2 * s)
                    else:
                        a, b = r[0], r[1]                                    # +h, +2h
                        d = lambda X, a=a, b=b: (-3 * X[ib] + 4 * X[a] - X[b]) / (2 * s)
                    col = d(lnQ); bad = ~np.isfinite(col); nbad += int(bad[:k7].sum()); col[bad] = 0.0
                    A[:, i] = col
                    fc = d(F); fc[~np.isfinite(fc)] = 0.0; B[:, i] = fc
                    ee = d(E8); e[i] = ee if np.isfinite(ee) else 0.0
                dQ[p], dF[p], dE[p] = A, B, e
                self.nanfrac[(p, kind)] = nbad
        self.sigQ = float(t["sig_Q"]); self.sigv = float(t["sig_v"])
        self.camp_sd = float(t["_camp_sd"])
        self.iL = self.nu_names.index("eL"); self.sd_eL = float(self.nu[self.iL][1])
        self.sig_mfg = float(t["sig_mfg"])
        # formation-shift columns: map onto theta columns (kind conversion, FORM prior sd)
        self.form_map = []
        for n, kind, sd in FORM:
            if n not in self.th_names:
                self.form_map.append(None); continue
            i = self.th_names.index(n); tk, tsd = self.th[i][1], self.th[i][2]
            if n == "L_ref": sd = 0.35 * (t["w_cal"] + t["w_cyc"])
            sd = max(sd, 1e-6)
            # d/d(form coordinate in sd units) = d/d(theta coordinate) * dtheta/dform
            if tk == kind: fac = sd / tsd
            elif tk == "lin" and kind == "log": fac = t[n] * sd / tsd
            else: fac = sd / (t[n] * tsd)
            self.form_map.append((i, fac))


def h_eff(D, p, h):
    """Query horizon: h EFC, but at most 10 % of the query's life (early-life prediction only)."""
    return min(float(h), max(2.0, 0.1 * D.eol8[p]))


def build(D, cells, h, form=False, features=False, sigQ=None):
    """cells: list of (protocol index, role in {'q', 'r'}, sib flag). The query is cells[0].
    Returns J (rows x params), w (rows), names, blocks, g_cell, g_design (gradients of ln L_q)."""
    sigQ = D.sigQ if sigQ is None else sigQ
    nth, nnu = len(D.th), len(D.nu)
    nform = len(FORM) if form else 0
    camps = []
    for p, role, sib in cells:
        if (p, sib) not in camps: camps.append((p, sib))
    ncell = len(cells)
    nfo = 3 if features else 0                       # per-cell feature offsets (cell-to-cell calibration / build spread)
    blk = nnu + 1 + nfo
    npar = nth + nform + len(camps) + ncell * blk
    names = list(D.th_names) + [f"delta_{x[0]}" for x in FORM[:nform]] + [f"camp_{PROTO_NAMES[p]}{'_new' if s else ''}" for p, s in camps]
    for c, (p, role, sib) in enumerate(cells):
        names += [f"{role}{c}_{n}" for n in D.nu_names] + [f"{role}{c}_offset"] + [f"{role}{c}_foff{k}" for k in range(nfo)]
    rows, wts = [], []
    grid = D.grid
    dEk = np.maximum(1.0, np.gradient(grid))
    for c, (p, role, sib) in enumerate(cells):
        if role == "q":
            ks = np.where(grid <= h_eff(D, p, h) + 1e-9)[0]
        else:
            ks = np.arange(D.win7[p])
        ks = ks[np.isfinite(D.base[p]["lnQ"][ks])]
        o_nu = nth + nform + len(camps) + c * blk
        ic = nth + nform + camps.index((p, sib))
        nf = 4 if features else 1
        for f in range(nf):
            if f == 0:
                Xt, Xn, sd = D.dQ_th[p][ks], D.dQ_nu[p][ks], np.full(len(ks), sigQ)
            else:
                Xt, Xn = D.dF_th[p][ks, :, f - 1], D.dF_nu[p][ks, :, f - 1]
                sd = np.full(len(ks), [FEAT_SD[0], FEAT_SD[0], FEAT_SD[1]][f - 1])
                okf = np.isfinite(D.base[p]["F"][ks, f - 1])
                Xt, Xn, sd = Xt * okf[:, None], Xn * okf[:, None], np.where(okf, sd, 1e9)
            R = np.zeros((len(ks), npar))
            R[:, :nth] = Xt
            if form and sib:
                for k, mp in enumerate(D.form_map):
                    if mp is not None: R[:, nth + k] = Xt[:, mp[0]] * mp[1]
            R[:, ic] = Xn[:, D.iL] / D.sd_eL * D.camp_sd
            R[:, o_nu:o_nu + nnu] = Xn
            if f == 0: R[:, o_nu + nnu] = D.sig_mfg
            else: R[:, o_nu + nnu + f] = [FEAT_OFF[0], FEAT_OFF[0], FEAT_OFF[1]][f - 1] * okf
            rows.append(R); wts.append(dEk[ks] / sd ** 2)
    J = np.concatenate(rows) if rows else np.zeros((0, npar)); w = np.concatenate(wts) if wts else np.zeros(0)
    # gradient of ln L_q (query = cells[0])
    p, _, sib = cells[0]
    g = np.zeros(npar)
    g[:nth] = D.dE_th[p]
    if form and sib:
        for k, mp in enumerate(D.form_map):
            if mp is not None: g[nth + k] = D.dE_th[p][mp[0]] * mp[1]
    gd = g.copy()
    g[nth + nform + camps.index((p, sib))] = D.dE_nu[p][D.iL] / D.sd_eL * D.camp_sd
    g[nth + nform + len(camps): nth + nform + len(camps) + nnu] = D.dE_nu[p]
    return J, w, names, nth + nform, g, gd


WIN_SOH = 0.8        # a reference is observed over its life to this SOH (its EOL)
NULL_REL = 1e-9      # numerical null: lambda_i / lambda_max below this (set from the FD-error check, see fd_check.py)
OV_TOL = 1e-3        # CRB reported infinite if |proj of g~ on the numerical null space| / |g~| exceeds this


def bounds(J, w, ntheta, g, gd, null_rel=None, ov_tol=None):
    """CRB (theta flat, nuisance with unit prior precision), Bayesian bound (all unit prior), prior SD, null space."""
    null_rel = NULL_REL if null_rel is None else null_rel
    ov_tol = OV_TOL if ov_tol is None else ov_tol
    npar = J.shape[1]
    I = (J * w[:, None]).T @ J
    I = 0.5 * (I + I.T)
    th, nu = slice(0, ntheta), slice(ntheta, npar)
    Inn = I[nu, nu] + np.eye(npar - ntheta)
    Ainv = np.linalg.inv(Inn)
    A = Ainv @ I[nu, th]
    S = I[th, th] - I[th, nu] @ A                                   # Schur complement: information on theta
    S = 0.5 * (S + S.T)
    lam, V = np.linalg.eigh(S)
    lam = np.clip(lam, 0, None)
    lmax = max(lam.max(), 1e-300)
    out = {}
    for tag, gg in (("cell", g), ("design", gd)):
        gn = gg[nu]; gt = gg[th] - A.T @ gn
        floor = float(gn @ Ainv @ gn)
        proj = V.T @ gt
        nullm = lam < null_rel * lmax
        null_overlap = float(np.sqrt((proj[nullm] ** 2).sum()) / max(np.linalg.norm(gt), 1e-300))
        contrib = np.where(nullm, np.inf, proj ** 2 / np.where(nullm, 1, lam))
        th_part = float(contrib[~nullm].sum())
        crb = float("inf") if null_overlap > ov_tol else math.sqrt(floor + th_part)
        weakm = lam < 1.0
        unresolved = float((proj[weakm] ** 2).sum() / max((proj ** 2).sum(), 1e-300))
        # Bayesian bound: full unit prior precision
        Ifull = I + np.eye(npar)
        bay = float(math.sqrt(gg @ np.linalg.solve(Ifull, gg)))
        prior = float(np.linalg.norm(gg))
        # sloppy-but-finite version: CRB restricted to the non-null part (for reporting when null overlap is small)
        out[tag] = dict(crb=crb, crb_nonnull=math.sqrt(floor + th_part), floor=math.sqrt(floor), null_overlap=null_overlap,
                        unresolved=unresolved,
                        bayes=bay, prior=prior, gt=gt, proj=proj, contrib=np.where(np.isfinite(contrib), contrib, -1.0))
    out["lam"], out["V"], out["nullmask"] = lam, V, lam < null_rel * lmax
    return out


def null_fraction(V, mask):
    """Per-parameter squared projection onto the span of the masked eigenvectors."""
    if mask.sum() == 0: return np.zeros(V.shape[0])
    U = V[:, mask]
    return (U ** 2).sum(1)


def describe_vec(v, names, k=4):
    idx = np.argsort(-np.abs(v))[:k]
    return ", ".join(f"{'+' if v[i] > 0 else '-'}{abs(v[i]):.2f} {names[i]}" for i in idx)
