"""Physics-informed prior: sampler of virtual cell designs, test protocols and cells.

The prior is hierarchical:

    material  -> electrode materials shared by a cluster of 2-5 designs (other coordinates copula-correlated)
    design    -> OCP curves, voltage window, N/P ratio, formation loss, resistances, time constants, thermal
                 parameters, aging law (mechanism mix, stress sensitivities, activation energies, lifetime scale)
                 and a set of test protocols (one base protocol and its one- or two-factor variations, a single-axis
                 ladder, or independent protocols); some designs get a formation-variant sibling
    cell      -> design + manufacturing variation (lot and cell level, an observable quality latent)
                 + one protocol of the design's set + a test-campaign shift per (design, protocol)

Design and material coordinates are scrambled Sobol draws (one fixed dimension per named coordinate); lot, cell and
protocol draws are pseudo-random. ``sample_batch`` returns flat per-cell parameter arrays for
``battpfn.prior.simulator.simulate``.

All parameter ranges are listed in ``PRIOR``; the supplementary information of the paper gives their physical and
literature justification. Quantities are nondimensional: capacity in units of the fresh capacity, currents in C-rate,
time in hours, resistances as fractions of the voltage window per C.

Note on reproducibility: the map from coordinate names to Sobol dimensions is filled in order of first use and kept for
the lifetime of the process (``_COORD_INDEX``), exactly as in the generator that produced the paper's tables. A worker
that generates several table parts in sequence therefore reuses the map of its first part.
"""
import numpy as np
from scipy.stats import qmc
from scipy.special import ndtri, ndtr, gammaincinv

from .ocp import load_library, blend

# voltage windows by positive-electrode family: (V_max range, V_min range), V
FAMILY_WINDOW = {
    "NMC": ((4.05, 4.45), (2.00, 3.00)),
    "LCO": ((4.10, 4.45), (2.50, 3.10)),
    "NCA": ((4.05, 4.40), (2.00, 3.00)),
    "LFP": ((3.45, 3.75), (1.80, 2.60)),
    "NaPE": ((3.80, 4.30), (1.50, 2.80)),
}
PE_FAMILIES = ("NMC", "LCO", "NCA", "LFP", "NaPE")   # NaPE: sodium-ion positive electrode (polyanion, with hard carbon)
V_EDGE = 0.05                                        # protocol window variations may leave the family range by this much
T_LO, T_HI = 253.15, 328.15                          # ambient temperature range (K): -20 to 55 degC
D_SOBOL = 128                                        # Sobol dimensions per design (named coordinates beyond: pseudo-random)

PRIOR = dict(
    # protocol sets
    p_single=0.25,                # share of designs tested under one protocol only
    p_indep=0.20,                 # share of non-base protocols drawn independently of the base protocol
    ladder=(0.3, 0.45, 0.35, 0.2),  # share of multi-protocol designs with a single-axis ladder; axis weights charge / T / discharge
    mat_proto=0.4,                # share of material clusters whose designs all run one protocol set
    p_pw=0.12,                    # share of full-depth protocols cycled in a partial voltage window
    p_dis_ln=0.65,                # discharge rate log-normal around 1C, else log-uniform 0.1-6C
    cb_mu=0.15, cb_sd=0.6, p_cb_tail=0.15,   # charge rate exp(N(cb_mu, cb_sd)) C, tail log-uniform 0.1-8C
    na_dis=(0.5, 2.5),            # sodium-ion cells: with probability 0.5 the discharge rate x 2.5
    # lifetime scale under the reference cycle (1C / 1C, 25 degC, full depth, to 80 %): log10 L_ref ~ N(log10 median, sd)
    L_fam={"LFP": (3000.0, 0.28), "NMC": (1100.0, 0.30), "NCA": (800.0, 0.30), "LCO": (600.0, 0.18),
           "NaPE": (2400.0, 0.35)},
    L_lo=150.0, L_hi=2.0e4,       # clip of the design-level L_ref (EFC)
    # mechanism mix (calendar SEI, cycling SEI, anode LAM, cathode LAM): gamma shapes, off-probabilities
    w_shape=(0.7, 0.4, 1.5, 0.4), w_off=(0.25, 0.3, 0.05, 0.3),
    w_fam={"LFP": (1.0, 1.0, 1.0, 0.25)},   # olivine cathodes: small cathode LAM
    n_sei=(0.45, 0.8),            # SEI growth exponent in effective time
    z_acc=(1.5, 3.0),             # LAM exponent of accelerating designs (35 % linear, 65 % accelerating)
    kappa_n=(3.0, 7.0),
    gamma_c=(0.3, 1.25), gamma_d=(0.0, 0.7),   # charge / discharge rate stress exponents
    rate_tau=(0.1, 0.5, 0.35, 1.6),            # charge-rate tolerance of short-diffusion designs: x clip((tau_dn/0.1)^0.5, 0.35, 1.6)
    Ea_R=(15e3, 40e3), Ea_Rn_add=(0.0, 20e3),  # charge-transfer activation energy (cell / extra for the anode), J/mol
    Ea_sei=(20e3, 55e3), Ea_cyc=(5e3, 40e3),   # calendar SEI / electrolyte dry-out activation energies, J/mol
    sens=0.8,                     # sd of the log design-level protocol-sensitivity multiplier
    sens_keys=("gamma_c", "gamma_d", "gamma", "b_ne", "b_pe", "beta"),
    Ea_clip={"Ea_sei": (10e3, 120e3), "Ea_cyc": (5e3, 120e3), "b_ne": (0.0, 3.9), "b_pe": (0.0, 7.8),
             "gamma_c": (0.0, 4.0), "beta": (1.0, 4.5), "beta_p": (1.0, 4.5)},   # physical limits after the sensitivity scaling
    # two-branch temperature factor of the cycling stress: design temperature of slowest aging T* (degC), cold-branch
    # multiplier of (Ea_Dn + Ea_Rn), hot-branch activation energy (J/mol), sharpness, copula correlation within a material
    t2b=dict(Ts=(5.0, 45.0), mc=(0.6, 2.2), Eh=(15e3, 100e3), kap=(1.0, 3.0), rho=0.7),
    dT1C=(0.1, 10.0),             # steady-state self-heating at 1C (K), log-uniform
    k_pl=(1e-4, 3e-3),            # plating loss per (C x h x 10 mV overpotential)
    p_el=0.4, a_el=(0.05, 1.0),   # electrolyte dry-out: on-probability, amplitude (log-uniform)
    p_clog=0.5, d_clog=(0.5, 3.0),  # pore clogging: on-probability, strength (log-uniform)
    p_bf_one=0.35, bf_lo=0.2,     # share of the fade budget reached at L_ref
    a_act_lo=-0.06,               # lower bound of the early capacity change (continued formation / activation)
    # material hierarchy: designs per material, innovation scales s = sqrt(1 - rho^2) of shared / design coordinates
    mat=(2, 5), rho_mat=(0.5, 0.95), s_mat=(0.02, 0.6), s_des=(0.02, 0.2),
    # cell-to-cell variation
    sig_age=(0.02, 0.1),          # cell aging spread (log-uniform per design)
    sig_lot=(0.05, 0.4),          # lot offset spread (log-uniform per design)
    q_cell=(0.05, 0.4), q_lot=(0.2, 0.8),   # quality latent: sd per design, share of its variance shared within a lot
    eps_a=(0.0, 0.15),            # amplitude of the slowly varying aging-rate multiplier (model discrepancy)
    camp=(0.15, 0.55),            # sd of the log lifetime shift per (design, protocol): test-campaign effect
    # formation-variant siblings: share, re-drawn formation parameters, lifetime-scale sd
    form_sib=dict(p=0.18, lli=(0.7, 1.6), r0=(0.85, 1.2), L_sd=0.35, r1=(0.63, 1.6), a_lo=(0.8, 1.25)),
)

_COORD_INDEX = {}                 # coordinate name -> Sobol dimension (order of first use; see module docstring)


# material hierarchy: coordinates copied from the material (electrode materials), shared with the copula correlation
# rho (mechanism mix, sensitivities, kinetics, material part of the lifetime scale) or with rho_des (design variables).
MAT_EXACT = {"pe", "ne", "si", "si_frac"}
MAT_SHARED = {*(f"w{k}" for k in range(4)), *(f"woff{k}" for k in range(4)), "won", "n_sei", "zc_one", "z_cyc", "zl_kind",
              "z_lam", "z_lam_acc", "Ea_sei", "Ea_cyc", "b_ne", "b_pe", "beta", "beta_p", "gamma", "gamma_c", "gamma_d",
              "kappa_n", "k_si", "f_lith_n", "f_lith_p", "phi_pl", "w_pl", "k_pl", "clog_on", "d_clog", "el_on", "a_el",
              "c_se", "Ea_R", "Ea_Rn", "Ea_Dn", "Ea_Dp", "Ea_e", "H_hi", "H_lo", "gam_h", "L_ref", "sens", "sens_T", "a_lo", "a_hi",
              "w_lo1", "w_hi1", "a_lo2", "w_lo2", "a_hi2", "w_hi2", "a_sei0", "a_sei1", "a_lam1", "a_lam2", "a_tau",
              "a_tau1", "a_H"}
MAT_DESIGN = {"V_max", "V_min", "np", "lli_form", "r0", "r1", "r2", "tau1", "tau2", "k_e", "c_lim", "tau_e", "tau_dn",
              "tau_dp", "f_ne", "dT1C", "tau_th", "bf_one", "L_el", "rec_off", "rate_rec", "A_rec", "tau_rec", "act_off",
              "a_act", "w_wet", "E_act", "base_frac"}


class QR:
    """Named quasi-random coordinates: each named draw maps to a fixed Sobol dimension. With a parent (the material of
    a cluster of designs), a coordinate in MAT_EXACT is copied from the parent and one in MAT_SHARED / MAT_DESIGN is the
    Gaussian-copula mix Phi(rho z_parent + sqrt(1 - rho^2) z_own); all other coordinates are the design's own."""
    def __init__(self, u, rng, parent=None, rho=0.0, rho_des=0.0):
        self.u, self.rng, self.parent, self.rho, self.rho_des, self.cache = u, rng, parent, float(rho), float(rho_des), {}

    def _own(self, name):
        if name not in self.cache:
            k = _COORD_INDEX.setdefault(name, len(_COORD_INDEX))
            v = self.u[k] if k < len(self.u) else self.rng.random()
            self.cache[name] = float(np.clip(v, 1e-9, 1 - 1e-9))
        return self.cache[name]

    def _u(self, name):
        p = self.parent
        if p is None: return self._own(name)
        if name in MAT_EXACT or name.startswith(("pe_", "ne_")): return p._u(name)
        r = self.rho if name in MAT_SHARED else (self.rho_des if name in MAT_DESIGN else 0.0)
        if r > 0:
            z = r * ndtri(p._u(name)) + np.sqrt(1 - r ** 2) * ndtri(self._own(name))
            return float(np.clip(ndtr(z), 1e-9, 1 - 1e-9))
        return self._own(name)

    def unif(self, name, a, b): return a + (b - a) * self._u(name)
    def logu(self, name, a, b): return float(np.exp(self.unif(name, np.log(a), np.log(b))))
    def bern(self, name, p): return self._u(name) < p
    def idx(self, name, n): return min(n - 1, int(self._u(name) * n))
    def normal(self, name, sd=1.0): return float(ndtri(self._u(name)) * sd)
    def gamma(self, name, a): return float(gammaincinv(a, self._u(name)))


def lu(rng, lo, hi):
    """Log-uniform draw."""
    return float(np.exp(rng.uniform(np.log(lo), np.log(hi))))


def _clip_c(x):
    return float(np.clip(x, 0.05, 10.0))


# ------------------------------------------------------------------------------------------------ electrodes
def _warp(q, tag, u):
    """Monotone reparametrisation of the OCP curve (Kumaraswamy CDF) plus a small voltage offset."""
    s = np.linspace(0, 1, len(u))
    a, b = q.logu(tag + "_wa", 0.8, 1.25), q.logu(tag + "_wb", 0.8, 1.25)
    sw = 1.0 - (1.0 - s ** a) ** b
    return np.interp(sw, s, u) + float(np.clip(q.normal(tag + "_off", 0.012), -0.03, 0.03))


def sample_electrodes(q):
    """Positive electrode: family uniform over the five families, curve uniform within the family, 20 % blends of two
    curves of one family; negative electrode: graphite (25 % with SiOx) or hard carbon for sodium-ion cells."""
    lib = load_library()
    names, el, fam = lib["names"], lib["electrode"], lib["family"]
    pos_idx = [i for i in range(len(names)) if el[i] == "pos"]
    fams = [f for f in PE_FAMILIES if any(fam[i] == f for i in pos_idx)]
    cand = [i for i in pos_idx if fam[i] == fams[q.idx("pe", len(fams))]]
    i_pe = cand[q.idx("pe_in", len(cand))]
    pe_fam = fam[i_pe]
    u_pe = lib["U"][i_pe].copy()
    same = [i for i in pos_idx if fam[i] == pe_fam and i != i_pe]
    if same and q.bern("pe_blend", 0.2):
        u_pe = blend(u_pe, lib["U"][same[q.idx("pe_blend_with", len(same))]], q.unif("pe_blend_w", 0.3, 0.7))
    si = 0.0
    if pe_fam == "NaPE":
        u_ne = lib["U"][int(np.where(fam == "hardcarbon")[0][0])].copy()
    else:
        gr = [i for i in range(len(names)) if fam[i] == "graphite"]
        u_ne = lib["U"][gr[q.idx("ne", len(gr))]].copy()
        if q.bern("si", 0.25):
            si = q.unif("si_frac", 0.05, 0.25)
            u_ne = blend(lib["U"][int(np.where(fam == "SiOx")[0][0])], u_ne, si)
    u_pe, u_ne = _warp(q, "pe", u_pe), _warp(q, "ne", u_ne)
    hyst = bool(lib["hyst"][i_pe]) or si > 0
    return dict(u_pe=np.minimum.accumulate(u_pe), u_ne=np.minimum.accumulate(u_ne),
                pe_family=str(pe_fam), pe_name=str(names[i_pe]), si_frac=si, hyst_prone=hyst)


# ------------------------------------------------------------------------------------------------ protocols
FTAG = dict(ch=1, dis=2, T=4, win=8, cv=16, rest=32, steps=64, indep=128)   # protocol factor tags (bit mask)


def _charge_steps(rng, cb, kind):
    """Charge-step structure at mean charge level cb for one charge kind."""
    if kind == "cccv":
        c, e = [cb] * 3, [9.0] * 3
    elif kind == "stepdown":
        c1 = cb * rng.uniform(1.2, 3.0); c2 = c1 * rng.uniform(0.2, 0.9); c3 = min(c2, lu(rng, 0.2, 2.5))
        e1 = rng.uniform(0.1, 0.7); c, e = [c1, c2, c3], [e1, rng.uniform(e1 + 0.05, 0.9), 9.0]
    elif kind == "anyorder":
        e1 = rng.uniform(0.01, 0.6)
        c, e = [cb * lu(rng, 0.5, 2.0), cb * lu(rng, 0.7, 3.0), lu(rng, 0.3, 2.0)], [e1, rng.uniform(e1 + 0.05, 0.9), 9.0]
    else:
        c2 = lu(rng, 0.3, 1.5); c, e = [cb * lu(rng, 1.5, 4.0), c2, c2], [rng.uniform(0.4, 0.9), 9.0, 9.0]
    return [_clip_c(x) for x in c], e, ("cccv" if kind == "cccv" else "multistep")


def sample_protocol(rng, fam):
    """One test protocol. Charge level log-normal around 1C (x2.5 for sodium-ion cells) with a log-uniform 0.1-8C tail;
    four charge kinds (CC-CV, step-down, any-order multi-step, fast first step); optional CV cut-off; discharge
    log-normal around 1C or log-uniform 0.1-6C, optionally multi-stage and with a CV hold; full or partial depth of
    discharge (window centre sampled) or a partial voltage window; ambient -20 to 55 degC; rests up to 4 h; reference
    performance tests at a fixed rate."""
    p = {"stepdown": 1.0, "dV_max": 0.0, "dV_min": 0.0}
    cb = float(np.exp(rng.normal(PRIOR["cb_mu"], PRIOR["cb_sd"]))) if rng.random() > PRIOR["p_cb_tail"] else lu(rng, 0.1, 8.0)
    if fam == "NaPE":
        cb *= 2.5
    kind = rng.choice(["cccv", "stepdown", "anyorder", "fast"], p=[0.45, 0.25, 0.1, 0.2])
    p["kind"] = "cccv" if kind == "cccv" else "multistep"
    if kind == "cccv":
        p["c_ch"] = [cb] * 3; p["e_ch"] = [9.0] * 3
    elif kind == "stepdown":
        c1 = cb * rng.uniform(1.2, 3.0); c2 = c1 * rng.uniform(0.2, 0.9); c3 = min(c2, lu(rng, 0.2, 2.5))
        e1 = rng.uniform(0.1, 0.7); e2 = rng.uniform(e1 + 0.05, 0.9)
        p["c_ch"] = [c1, c2, c3]; p["e_ch"] = [e1, e2, 9.0]
    elif kind == "anyorder":
        e1 = rng.uniform(0.01, 0.6); e2 = rng.uniform(e1 + 0.05, 0.9)
        p["c_ch"] = [cb * lu(rng, 0.5, 2.0), cb * lu(rng, 0.7, 3.0), lu(rng, 0.3, 2.0)]; p["e_ch"] = [e1, e2, 9.0]
    else:
        c2 = lu(rng, 0.3, 1.5); p["c_ch"] = [cb * lu(rng, 1.5, 4.0), c2, c2]; p["e_ch"] = [rng.uniform(0.4, 0.9), 9.0, 9.0]
    p["c_ch"] = [_clip_c(c) for c in p["c_ch"]]
    p["c_cut"] = 99.0 if rng.random() < 0.2 else lu(rng, 0.02, 0.3)
    p["c_dis"] = _clip_c(np.exp(rng.normal(0.0, 0.7)) if rng.random() < PRIOR["p_dis_ln"] else lu(rng, 0.1, 6.0))
    if fam == "NaPE" and rng.random() < PRIOR["na_dis"][0]:
        p["c_dis"] = _clip_c(p["c_dis"] * PRIOR["na_dis"][1])
    if rng.random() < 0.15:
        e1 = rng.uniform(0.1, 0.6)
        if rng.random() < 0.5:
            p["c_dis_st"] = [lu(rng, 0.3, 6.0), p["c_dis"], p["c_dis"]]; p["e_dis"] = [e1, 9.0, 9.0]
        else:
            p["c_dis_st"] = [lu(rng, 0.3, 6.0), lu(rng, 0.3, 6.0), p["c_dis"]]; p["e_dis"] = [e1, rng.uniform(e1 + 0.05, 0.9), 9.0]
    else:
        p["c_dis_st"] = [p["c_dis"]] * 3; p["e_dis"] = [9.0] * 3
    p["c_cut_d"] = lu(rng, 0.02, 0.7 * p["c_dis"]) if (rng.random() < 0.2 and p["c_dis"] > 0.05) else 99.0
    p["dod"] = 1.0 if rng.random() < 0.7 else rng.uniform(0.1, 0.9)
    p["soc_hi"] = 1.0
    if p["dod"] < 1 and rng.random() < 0.5:                           # SOC-centred window (e.g. 20-80 %, 40-60 %)
        ctr = rng.uniform(p["dod"] / 2, 1 - p["dod"] / 2); p["soc_hi"] = min(ctr + p["dod"] / 2, 0.995)
    p["pw_lo"] = p["pw_hi"] = 0.0
    if p["dod"] >= 1.0 and rng.random() < PRIOR["p_pw"]:              # voltage-limited partial window (SOC units)
        w = rng.uniform(0.2, 0.7); ctr = rng.uniform(w / 2, 1 - w / 2)
        p["pw_lo"], p["pw_hi"] = ctr - w / 2, ctr + w / 2
    p["pw_rpt"] = float(rng.random() < 0.5)                            # label: full-window RPT vs window capacity
    r = rng.random()
    p["T_amb"] = 298.15 if r < 0.3 else (273.15 + rng.uniform(10, 45) if r < 0.75 else rng.uniform(T_LO, T_HI))
    p["t_rest1"] = 0.0 if rng.random() < 0.3 else lu(rng, 1 / 60, 4.0)
    p["t_rest2"] = 0.0 if rng.random() < 0.3 else lu(rng, 1 / 60, 4.0)
    p["has_rpt"] = bool(p["dod"] < 1.0 or (p["pw_hi"] > 0 and p["pw_rpt"] > 0.5) or rng.random() < 0.5)
    p["c_rpt"] = float(rng.choice([0.05, 0.1, 0.2, 1 / 3, 0.5, 1.0]))
    p["T_rpt"] = 298.15 if (rng.random() < 0.5 or p["T_amb"] < 278.15) else p["T_amb"]
    return p


def _perturb_tw(p, base, rng, fac):
    """Temperature ('T') and window ('win') factors of a protocol variation, applied to p."""
    for f in fac:
        if f == "T":
            d = rng.uniform(5, 30) * (1 if rng.random() < 0.5 else -1)
            T = p["T_amb"] + d
            if T < T_LO or T > T_HI:
                T = p["T_amb"] - d
            p["T_amb"] = float(np.clip(T, T_LO, T_HI))
            p["T_rpt"] = 298.15 if (base["T_rpt"] == 298.15 or p["T_amb"] < 278.15) else p["T_amb"]
        else:
            if p["dod"] < 1.0:
                if rng.random() < 0.5:
                    p["dod"] = float(np.clip(p["dod"] * lu(rng, 0.5, 1.6), 0.1, 0.95))
                else:
                    ctr = rng.uniform(p["dod"] / 2, 1 - p["dod"] / 2)
                    p["soc_hi"] = min(ctr + p["dod"] / 2, 0.995)
                p["soc_hi"] = max(p["soc_hi"], p["dod"]) if p["soc_hi"] < 1 else 1.0
            elif p["pw_hi"] > 0:
                w = float(np.clip((p["pw_hi"] - p["pw_lo"]) * lu(rng, 0.6, 1.6), 0.15, 0.9)); ctr = rng.uniform(w / 2, 1 - w / 2)
                p["pw_lo"], p["pw_hi"] = ctr - w / 2, ctr + w / 2
            else:
                r = rng.random()
                if r < 0.45:
                    p["dV_max"] = rng.uniform(0.05, 0.15) * (1 if rng.random() < 0.5 else -1)
                elif r < 0.65:
                    p["dV_min"] = rng.uniform(0.1, 0.4) * (1 if rng.random() < 0.5 else -1)
                else:                                                   # full -> partial depth of discharge
                    p["dod"] = rng.uniform(0.3, 0.9); p["has_rpt"] = True
                    p["soc_hi"] = 1.0 if rng.random() < 0.5 else min(rng.uniform(p["dod"], 1.0), 0.995)
    return p


def perturb_protocol(base, rng, fam):
    """One- (75 %) or two-factor variation of the base protocol, as real test matrices vary them: charge rate (40 %
    small x logU(0.8, 1.25), else x logU(1/3, 3)), discharge rate (small or x logU(1/3, 3)), CV cut-off (add, remove or
    move it), rests (re-drawn), charge-step structure (another charge kind at the same mean level), ambient temperature
    (+-5-30 K) and voltage window / depth of discharge."""
    p = {k: (list(v) if isinstance(v, list) else v) for k, v in base.items()}
    nf = 1 if rng.random() < 0.75 else 2
    fac = rng.choice(["ch", "dis", "T", "win", "cv", "rest", "steps"], size=nf, replace=False,
                     p=[0.22, 0.13, 0.2, 0.1, 0.12, 0.1, 0.13])
    tw = [f for f in fac if f in ("T", "win")]
    p["ftag"] = float(sum(FTAG[f] for f in fac))             # factors that differ from the base protocol
    for f in fac:
        if f == "ch":
            m = lu(rng, 0.8, 1.25) if rng.random() < 0.4 else lu(rng, 1 / 3, 3.0)
            p["c_ch"] = [_clip_c(c * m) for c in p["c_ch"]]
        elif f == "dis":
            m = lu(rng, 0.8, 1.25) if rng.random() < 0.4 else lu(rng, 1 / 3, 3.0)
            p["c_dis"] = _clip_c(p["c_dis"] * m); p["c_dis_st"] = [_clip_c(c * m) for c in p["c_dis_st"]]
            p["c_cut_d"] = min(p["c_cut_d"], 0.7 * p["c_dis"]) if p["c_cut_d"] < 50 else 99.0
        elif f == "cv":
            if p["c_cut"] > 50:
                p["c_cut"] = lu(rng, 0.02, 0.3)
            elif rng.random() < 0.3:
                p["c_cut"] = 99.0
            else:
                p["c_cut"] = float(np.clip(p["c_cut"] * lu(rng, 0.3, 3.0), 0.01, 0.5))
        elif f == "rest":
            for k in (["t_rest1"], ["t_rest2"], ["t_rest1", "t_rest2"])[int(rng.integers(3))]:
                p[k] = 0.0 if rng.random() < 0.3 else lu(rng, 1 / 60, 4.0)
        elif f == "steps":
            used = [p["c_ch"][0]] + [p["c_ch"][i + 1] for i in range(2) if p["e_ch"][i] < 1.0]
            cb = float(np.exp(np.mean(np.log(used))))
            kinds = ["cccv", "stepdown", "anyorder", "fast"]
            if p["kind"] == "cccv": kinds.remove("cccv")
            p["c_ch"], p["e_ch"], p["kind"] = _charge_steps(rng, cb, kinds[int(rng.integers(len(kinds)))])
    if tw:
        p = _perturb_tw(p, base, rng, tw)
    return p


def _ladder(base, rng, fam):
    """Single-axis ladder of 3-5 levels from the base protocol, all other values equal. Charge / discharge rate:
    log-spaced levels lo x ratio^k, lo ~ logU(0.2, 1.5) C (x2.5 charge for sodium-ion cells), ratio ~ logU(1.3, 3.0)
    (charge-step structure scaled as a whole; levels equal after the 10C clip are dropped); ambient: start
    U(-15, 25) degC, step U(5, 15) K, inside the ambient range. Returns None if fewer than two distinct levels remain."""
    n = int(rng.integers(3, 6)); _, p_ch, p_T, p_dis = PRIOR["ladder"]
    f = rng.choice(["ch", "T", "dis"], p=np.array([p_ch, p_T, p_dis]) / (p_ch + p_T + p_dis))
    protos = []
    if f == "T":
        t0 = rng.uniform(-15, 25); st = rng.uniform(5, 15)
        lv = [273.15 + t0 + k * st for k in range(n)]
        lv = [x for x in lv if T_LO <= x <= T_HI] or [base["T_amb"]]
    else:
        lo = lu(rng, 0.2, 1.5) * (2.5 if (f == "ch" and fam == "NaPE") else 1.0); ra = lu(rng, 1.3, 3.0)
        lv = [lo * ra ** k for k in range(n)]
    for k, x in enumerate(lv):
        p = {kk: (list(v) if isinstance(v, list) else v) for kk, v in base.items()}
        if f == "T":
            p["T_amb"] = float(x); p["T_rpt"] = 298.15 if (base["T_rpt"] == 298.15 or x < 278.15) else float(x)
        elif f == "ch":
            used = [p["c_ch"][0]] + [p["c_ch"][i + 1] for i in range(2) if p["e_ch"][i] < 1.0]
            m = x / float(np.exp(np.mean(np.log(used)))); p["c_ch"] = [_clip_c(c * m) for c in p["c_ch"]]
        else:
            m = x / p["c_dis"]; p["c_dis"] = _clip_c(x); p["c_dis_st"] = [_clip_c(c * m) for c in p["c_dis_st"]]
            p["c_cut_d"] = min(p["c_cut_d"], 0.7 * p["c_dis"]) if p["c_cut_d"] < 50 else 99.0
        if f != "T" and protos:                                    # drop levels equal to the previous one after the clip
            if (p["c_ch"] if f == "ch" else [p["c_dis"]]) == (protos[-1]["c_ch"] if f == "ch" else [protos[-1]["c_dis"]]):
                continue
        p["ftag"] = 0.0 if not protos else float(FTAG[f])
        protos.append(p)
    if len(protos) < 2:
        return None
    return protos


def sample_protocol_set(rng, fam):
    """Protocol set of one design: one protocol (25 %) or 2-5; a single-axis ladder for 30 % of the multi-protocol
    designs, otherwise variations of the base protocol (20 % independent protocols)."""
    n = 1 if rng.random() < PRIOR["p_single"] else int(rng.integers(2, 6))
    base = sample_protocol(rng, fam)
    protos = [base]
    base["ftag"] = 0.0
    if n > 1 and rng.random() < PRIOR["ladder"][0]:
        lad = _ladder(base, rng, fam)
        if lad is not None: return lad
    for _ in range(n - 1):
        if rng.random() < PRIOR["p_indep"]:
            protos.append(sample_protocol(rng, fam))
            protos[-1]["ftag"] = float(FTAG["indep"])
        else:
            protos.append(perturb_protocol(base, rng, fam))
    return protos


# ------------------------------------------------------------------------------------------------ designs and cells
def _copy_protos(protos):
    return [{k: (list(v) if isinstance(v, list) else v) for k, v in x.items()} for x in protos]


def sample_task(u, rng, n_cells, parent=None, rho=0.0, rho_des=0.0, form=None):
    """One design (a 'task') with n_cells cells. u: the design's Sobol point; parent: QR of its material cluster.
    form: protocol set of the base design when this design is its formation-variant sibling.
    Returns (U_pe, U_ne, cells, protocol set before the per-design clipping)."""
    q = QR(u, rng, parent, rho, rho_des)
    t = sample_electrodes(q)
    fam = t["pe_family"]
    lo_hi = FAMILY_WINDOW[fam]
    t["V_max"] = q.unif("V_max", *lo_hi[0]); t["V_min"] = q.unif("V_min", *lo_hi[1])
    t["np_ratio"] = q.unif("np", 1.02, 1.25)
    t["lli_form"] = q.unif("lli_form", 0.03, 0.15)
    t["np_nom"], t["lli_nom"] = t["np_ratio"], t["lli_form"]
    t["r0"] = q.logu("r0", 0.01, 0.12); t["r1"] = q.logu("r1", 0.005, 0.06); t["r2"] = q.logu("r2", 0.01, 0.3)
    t["tau1"] = q.logu("tau1", 5, 60) / 3600; t["tau2"] = q.logu("tau2", 300, 20000) / 3600
    t["a_lo"], t["a_hi"] = q.logu("a_lo", 0.05, 20.0), q.logu("a_hi", 0.02, 1.0)
    t["w_lo1"], t["w_hi1"] = q.unif("w_lo1", 0.03, 0.2), q.unif("w_hi1", 0.03, 0.15)
    t["a_lo2"] = q.logu("a_lo2", 0.1, 30.0); t["w_lo2"] = q.unif("w_lo2", 0.05, 0.3)
    t["a_hi2"] = q.logu("a_hi2", 0.05, 10.0); t["w_hi2"] = q.unif("w_hi2", 0.03, 0.2)
    t["k_e"] = q.unif("k_e", 0.01, 0.05); t["c_lim"] = q.logu("c_lim", 3.0, 40.0); t["tau_e"] = q.logu("tau_e", 20, 600) / 3600
    t["tau_dn"] = q.logu("tau_dn", 0.01, 1.0); t["tau_dp"] = q.logu("tau_dp", 0.02, 4.0)
    t["Ea_R"] = q.unif("Ea_R", *PRIOR["Ea_R"])                          # charge transfer
    t["Ea_Rn"] = t["Ea_R"] + q.unif("Ea_Rn", *PRIOR["Ea_Rn_add"])        # anode charge transfer: slower in the cold
    t["Ea_Dn"] = q.unif("Ea_Dn", 20e3, 50e3); t["Ea_Dp"] = q.unif("Ea_Dp", 20e3, 50e3)   # solid diffusion
    t["Ea_e"] = q.unif("Ea_e", 10e3, 25e3)                              # electrolyte limiting current
    t["f_ne"] = q.unif("f_ne", 0.2, 0.7)
    t["H"] = (q.logu("H_hi", 5, 30) if t["hyst_prone"] else q.logu("H_lo", 0.5, 5)) / 1000.0
    t["gam_h"] = q.logu("gam_h", 5, 50)
    t["dT1C"] = q.logu("dT1C", *PRIOR["dT1C"]); t["tau_th"] = q.logu("tau_th", 0.05, 1.5)
    # aging: lifetime scale under the reference cycle + mechanism mix
    L_med, L_sd = PRIOR["L_fam"][fam]
    t["L_ref"] = float(10 ** np.clip(np.log10(L_med) + q.normal("L_ref", L_sd), np.log10(PRIOR["L_lo"]), np.log10(PRIOR["L_hi"])))
    w = np.array([q.gamma(f"w{k}", PRIOR["w_shape"][k]) for k in range(4)]) + 1e-12
    off = np.array([q.bern(f"woff{k}", PRIOR["w_off"][k]) for k in range(4)])
    if off.all():
        off[q.idx("won", 4)] = False
    w[off] = 0
    if fam in PRIOR["w_fam"]:
        w = w * np.asarray(PRIOR["w_fam"][fam])
        if w.sum() <= 1e-9: w[0] = 1.0
    w = w / w.sum()
    t["w_cal"], t["w_cyc"], t["w_lamn"], t["w_lamp"] = w
    t["n_sei"] = q.unif("n_sei", *PRIOR["n_sei"])
    t["z_cyc"] = 1.0 if q.bern("zc_one", 0.4) else q.unif("z_cyc", 0.4, 1.0)
    t["z_lam"] = 1.0 if q._u("zl_kind") < 0.35 else q.unif("z_lam_acc", *PRIOR["z_acc"])   # 35 % linear, 65 % accelerating
    t["Ea_sei"] = q.unif("Ea_sei", *PRIOR["Ea_sei"]); t["Ea_cyc"] = q.unif("Ea_cyc", *PRIOR["Ea_cyc"])
    t["b_ne"] = q.unif("b_ne", 0, 2.0)
    t["b_pe"] = q.unif("b_pe", 0, 2.0)
    t["beta"] = q.unif("beta", 1.0, 2.5); t["beta_p"] = q.unif("beta_p", 1.0, 2.5)
    t["gamma"] = q.unif("gamma", 0.0, 1.5)        # mean-rate exponent; the simulator uses the charge / discharge split
    t["gamma_c"] = q.unif("gamma_c", *PRIOR["gamma_c"]); t["gamma_d"] = q.unif("gamma_d", *PRIOR["gamma_d"])
    tm, ex, lo, hi = PRIOR["rate_tau"]                 # charge-rate tolerance of power (short-diffusion) designs
    t["gamma_c"] *= float(np.clip((t["tau_dn"] / tm) ** ex, lo, hi))
    # design-level protocol sensitivity: one log-normal multiplier on the stress exponents, one on the activation energies
    sv = float(np.exp(q.normal("sens", PRIOR["sens"])))
    SK = PRIOR["sens_keys"]
    for k in ("gamma_c", "gamma_d", "gamma", "b_ne", "b_pe"):
        if k in SK: t[k] *= sv
    t["beta"] = 1 + (t["beta"] - 1) * sv; t["beta_p"] = 1 + (t["beta_p"] - 1) * sv
    svT = float(np.exp(q.normal("sens_T", PRIOR["sens"])))
    for k in ("Ea_cyc", "Ea_sei"): t[k] *= svT
    for k, (lo, hi) in PRIOR["Ea_clip"].items():
        t[k] = float(np.clip(t[k], lo, hi))
    # two-branch temperature factor of the cycling stress (design level, copula-correlated within the material)
    c2 = PRIOR["t2b"]; rT = float(c2["rho"])

    def cop(name):
        z = ndtri(q._own(name))
        if q.parent is not None:
            z = rT * ndtri(q.parent._u(name)) + np.sqrt(1 - rT ** 2) * z
        return float(ndtr(z))
    t["T_star"] = 273.15 + c2["Ts"][0] + (c2["Ts"][1] - c2["Ts"][0]) * cop("T_star")
    t["E_cold"] = (c2["mc"][0] + (c2["mc"][1] - c2["mc"][0]) * cop("m_cold2")) * (t["Ea_Dn"] + t["Ea_Rn"])
    t["E_hot"] = float(np.exp(np.log(c2["Eh"][0]) + np.log(c2["Eh"][1] / c2["Eh"][0]) * cop("E_hot")))
    t["kap_T"] = q.unif("kap_T", *c2["kap"])
    t["kappa_n"] = q.unif("kappa_n", *PRIOR["kappa_n"]); t["k_si"] = q.unif("k_si", 0, 6)
    t["f_lith_n"], t["f_lith_p"] = q.unif("f_lith_n", 0, 1), q.unif("f_lith_p", 0, 1)
    # lithium plating: threshold <= 0 V, width <= 5 mV, irreversible loss per unit charge 10 mV below the threshold
    t["phi_pl"] = q.unif("phi_pl", -0.04, 0.0); t["w_pl"] = q.logu("w_pl", 0.002, 0.005)
    t["k_pl"] = q.logu("k_pl", *PRIOR["k_pl"])
    t["d_clog"] = q.logu("d_clog", *PRIOR["d_clog"]) if q.bern("clog_on", PRIOR["p_clog"]) else 0.0
    t["base_frac"] = 1.0 if q.bern("bf_one", PRIOR["p_bf_one"]) else q.logu("base_frac", PRIOR["bf_lo"], 1.0)
    t["a_sei0"], t["a_sei1"] = q.unif("a_sei0", 0.5, 5), q.unif("a_sei1", 0.5, 5)
    t["a_lam1"], t["a_lam2"], t["a_tau"] = q.unif("a_lam1", 0, 3), q.unif("a_lam2", 0.5, 5), q.unif("a_tau", 0, 5)
    t["a_el"] = q.logu("a_el", *PRIOR["a_el"]) if q.bern("el_on", PRIOR["p_el"]) else 0.0
    t["L_el_mult"] = q.logu("L_el", 0.5, 3.0); t["c_se"] = q.unif("c_se", 0.0, 1.0)
    t["a_tau1"] = q.unif("a_tau1", 0, 3); t["a_H"] = q.unif("a_H", 0, 2)
    t["rate_rec"] = 0.0 if q.bern("rec_off", 0.5) else q.logu("rate_rec", 1e-4, 5e-3)
    t["A_rec"] = q.unif("A_rec", 0.002, 0.015); t["tau_rec"] = q.logu("tau_rec", 5, 100)
    t["a_act"] = 0.0 if q.bern("act_off", 0.5) else q.unif("a_act", PRIOR["a_act_lo"], 0.08)
    t["w_wet"] = q.unif("w_wet", 0.0, 1.0)
    t["E_act"] = q.logu("E_act", 5, 300)
    # spreads and measurement layer
    t["sig_mfg"] = q.logu("sig_mfg", 0.003, 0.03); t["sig_age"] = q.logu("sig_age", *PRIOR["sig_age"])
    t["sig_r"] = q.logu("sig_r", 0.01, 0.08); t["sig_pl"] = q.unif("sig_pl", 0.002, 0.01); t["sig_lli"] = q.logu("sig_lli", 0.001, 0.01)
    t["sig_v"] = q.logu("sig_v", 0.5e-3, 5e-3); t["sig_T"] = q.logu("sig_T", 0.1, 0.5); t["T_off"] = q.normal("T_off", 1.0)
    t["eps_I"] = q.unif("eps_I", -0.005, 0.005); t["sig_Q"] = q.logu("sig_Q", 1e-4, 3e-3)
    # protocol set: shared by all designs of a material for a share mat_proto of the clusters
    if parent is not None and not hasattr(parent, "share_protos"):
        parent.share_protos = bool(np.random.default_rng([int(parent.u[0] * 2**31), 17]).random() < PRIOR["mat_proto"])
    if parent is not None and parent.share_protos:
        if not hasattr(parent, "protos"):
            parent.protos = sample_protocol_set(np.random.default_rng(int(parent.u[0] * 2**31)), fam)
        protos = [dict(x) for x in parent.protos]
    else:
        protos = sample_protocol_set(rng, fam)
    if form is not None:                                      # formation sibling: same protocol set, formation re-drawn
        protos = _copy_protos(form)
        fs = PRIOR["form_sib"]
        t["lli_form"] = float(np.clip(t["lli_form"] * lu(rng, *fs["lli"]), 0.01, 0.2)); t["lli_nom"] = t["lli_form"]
        t["n_sei"] = float(rng.uniform(*PRIOR["n_sei"]))
        t["r0"] = t["r0"] * lu(rng, *fs["r0"])
        t["r1"] = t["r1"] * lu(rng, *fs["r1"])               # interphase (SEI film) resistance
        t["a_lo"] = t["a_lo"] * lu(rng, *fs["a_lo"])         # low-SOC resistance rise
        t["a_act"] = 0.0 if rng.random() < 0.5 else float(rng.uniform(PRIOR["a_act_lo"], 0.08)); t["w_wet"] = float(rng.uniform(0, 1))
        t["L_ref"] = t["L_ref"] * float(np.exp(rng.normal(0.0, fs["L_sd"]) * (t["w_cal"] + t["w_cyc"])))
        t["form_sib"] = 1.0
    else:
        t["form_sib"] = 0.0
    protos_raw = _copy_protos(protos)
    cap_dis = 1.5 / (t["r0"] + t["r1"] + 0.3 * t["r2"])
    vmax_lo, vmax_hi = lo_hi[0][0] - V_EDGE, lo_hi[0][1] + V_EDGE
    vmin_lo, vmin_hi = lo_hi[1][0] - V_EDGE, lo_hi[1][1] + V_EDGE
    for pr in protos:
        pr["c_dis"] = min(pr["c_dis"], cap_dis); pr["c_dis_st"] = [min(x, cap_dis) for x in pr["c_dis_st"]]
        pr["V_max"] = float(np.clip(t["V_max"] + pr.pop("dV_max"), vmax_lo, vmax_hi))
        pr["V_min"] = float(np.clip(t["V_min"] + pr.pop("dV_min"), vmin_lo, min(vmin_hi, pr["V_max"] - 0.6)))
    # lots, quality latent, aging drift and test-campaign shifts
    cells = []
    n_lot = 1 if rng.random() < 0.5 else int(rng.integers(2, 4))
    sig_lot = lu(rng, *PRIOR["sig_lot"])
    sig_mech = lu(rng, 0.02, 0.4)
    lot_off = rng.standard_normal((n_lot, 2)) * sig_lot
    MECH = ("a_sei1", "a_lam1", "a_lam2", "b_ne", "b_pe", "k_si", "a_tau", "a_el", "k_pl")
    sig_q = lu(rng, *PRIOR["q_cell"]); f_lot = rng.uniform(*PRIOR["q_lot"])
    lot_q = rng.standard_normal(n_lot) * sig_q * np.sqrt(f_lot)
    ld = dict(r=rng.uniform(0.2, 1.0), lli=rng.uniform(0.0, 1.0), np=rng.uniform(0.0, 1.0), pl=rng.uniform(0.0, 1.0),
              el=rng.uniform(0.0, 1.0), L=rng.uniform(0.3, 1.2), kpl=rng.uniform(0.0, 1.5))
    eps_amp = rng.uniform(*PRIOR["eps_a"])
    camp = rng.standard_normal(len(protos)) * rng.uniform(*PRIOR["camp"])
    for _ in range(n_cells):
        c = {k: v for k, v in t.items() if k not in ("u_pe", "u_ne")}
        pi = rng.integers(len(protos)); c.update(protos[pi])
        li = rng.integers(n_lot); lot = lot_off[li]
        m = 1 + t["sig_mfg"] * rng.standard_normal(3)
        c["np_ratio"] = max(t["np_ratio"] * m[0], 1.02); c["r_scale"] = m[1]; c["cp_scale"] = m[2]
        c["lli_form"] = float(np.clip(t["lli_form"] + t["sig_lli"] * rng.standard_normal(), 0.01, 0.2))
        for k in ("r0", "r1", "r2", "tau_dn", "tau_dp"):
            c[k] = t[k] * float(np.exp(t["sig_r"] * rng.standard_normal()))
        c["phi_pl"] = float(min(t["phi_pl"] + t["sig_pl"] * rng.standard_normal(), 0.0))
        c["L_ref"] = t["L_ref"] * np.exp(-(lot[0] + t["sig_age"] * rng.standard_normal()) - camp[pi])
        for k in MECH:
            c[k] = t[k] * float(np.exp(sig_mech * rng.standard_normal()))
        c["k_pl"] *= float(np.exp(lot[1]))
        # quality latent: a worse cell (zq > 0) has higher impedance, more formation loss, a thinner N/P margin,
        # earlier plating, less electrolyte and faster aging
        zq = float(lot_q[li] + sig_q * np.sqrt(1 - f_lot) * rng.standard_normal())
        for k in ("r0", "r1", "r2"):
            c[k] *= float(np.exp(ld["r"] * zq))
        c["lli_form"] = float(np.clip(c["lli_form"] + 0.03 * ld["lli"] * zq, 0.01, 0.25))
        c["np_ratio"] = max(c["np_ratio"] * float(np.exp(-0.05 * ld["np"] * zq)), 1.02)
        c["phi_pl"] = float(min(c["phi_pl"] + 0.015 * ld["pl"] * zq, 0.0))
        c["L_el_mult"] = t["L_el_mult"] * float(np.exp(-ld["el"] * zq))
        c["L_ref"] *= float(np.exp(-ld["L"] * zq)); c["k_pl"] *= float(np.exp(ld["kpl"] * zq))
        c["eps_a"] = eps_amp; c["eps_ph1"] = rng.uniform(0, 2 * np.pi); c["eps_ph2"] = rng.uniform(0, 2 * np.pi)
        w = np.array([t["w_cal"], t["w_cyc"], t["w_lamn"], t["w_lamp"]]) * np.exp(sig_mech * rng.standard_normal(4))
        c["w_cal"], c["w_cyc"], c["w_lamn"], c["w_lamp"] = w / w.sum()
        cells.append(c)
    return t["u_pe"], t["u_ne"], cells, protos_raw


def sample_batch(n_tasks, cells_per_task, seed=0):
    """Sample n_tasks designs (consecutive designs form material clusters of 2-5) with cells_per_task cells each, plus
    formation-variant siblings (task id n_tasks + i). Returns flat per-cell parameter arrays (dict of numpy arrays)
    with OCP tables U_pe / U_ne, task_id, mat_id, pe_family and the protocol kind."""
    rng = np.random.default_rng(seed)
    U = qmc.Sobol(D_SOBOL, scramble=True, seed=seed).random(n_tasks)
    Up = qmc.Sobol(D_SOBOL, scramble=True, seed=seed + 7919).random(n_tasks)
    U_pe, U_ne, cells, task_id, mat_id = [], [], [], [], []
    MAT = PRIOR["mat"]
    ci, left, parent, rho, rho_des = -1, 0, None, 0.0, 0.0
    frng = np.random.default_rng([seed, 4242])                 # formation-sibling decisions (own stream)
    for ti in range(n_tasks):
        if left == 0:                                          # next material cluster
            ci += 1; left = int(rng.integers(MAT[0], MAT[1] + 1))
            parent = QR(Up[ci], np.random.default_rng([seed, 7919, ci]))
            rho = float(rng.uniform(*PRIOR["rho_mat"]))         # drawn for the stream; replaced by the innovation scale
            rho = float(np.sqrt(1 - lu(rng, *PRIOR["s_mat"]) ** 2))
            rho_des = float(np.sqrt(1 - lu(rng, *PRIOR["s_des"]) ** 2))
        left -= 1
        upe, une, cs, protos = sample_task(U[ti], rng, cells_per_task, parent, rho, rho_des)
        for c in cs:
            U_pe.append(upe); U_ne.append(une); cells.append(c); task_id.append(ti); mat_id.append(ci)
        if frng.random() < PRIOR["form_sib"]["p"]:              # formation-variant sibling of this design
            upe, une, cs, _ = sample_task(U[ti], rng, cells_per_task, parent, rho, rho_des, form=protos)
            for c in cs:
                U_pe.append(upe); U_ne.append(une); cells.append(c); task_id.append(n_tasks + ti); mat_id.append(ci)
    keys = [k for k, v in cells[0].items() if isinstance(v, (int, float, np.floating, np.integer, bool, np.bool_))]
    P = {k: np.array([c[k] for c in cells], dtype=np.float64) for k in keys}
    for k in ("c_ch", "e_ch", "c_dis_st", "e_dis"):
        P[k] = np.array([c[k] for c in cells], dtype=np.float64)
    P["U_pe"] = np.stack(U_pe); P["U_ne"] = np.stack(U_ne)
    P["task_id"] = np.array(task_id); P["mat_id"] = np.array(mat_id)
    P["pe_family"] = np.array([c["pe_family"] for c in cells])
    P["kind"] = np.array([c["kind"] for c in cells])
    P["kind_code"] = (P["kind"] == "multistep").astype(np.float64)
    return P
