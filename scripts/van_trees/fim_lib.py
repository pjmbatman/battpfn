"""Fisher-information identifiability of the BattPFN prior simulator (shared machinery).

Package code is used unchanged (battpfn/prior: sampler and simulator of the training prior).
Two in-process adaptations, no file edited:
  * sampler.sample_task is re-compiled from its own source with two text edits that only EXPOSE values it already
    draws (design dict t, lot / quality / mechanism / campaign spreads); the RNG stream is unchanged;
  * Cells.age is re-compiled with the drift multiplier exp(eps_a (sin(x1 + ph1) + 0.6 sin(x2 + ph2))) written in its
    equivalent linear form exp(A1 sin x1 + B1 cos x1 + A2 sin x2 + B2 cos x2), so that the per-cell drift is a smooth
    nuisance (A, B) with prior variance eps_a^2 / 2 (and 0.36 eps_a^2 / 2).
Deterministic forward map: fixed throughput grid (no adaptive record spacing, no measurement noise, no recovery
events), so theta -> trajectory is smooth for finite differences.
"""
import os, sys, inspect, textwrap, math
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")))
import torch
from battpfn.prior import sampler as S
from battpfn.prior import simulator as SIM

# ----------------------------------------------------------------------------------------------- sampler exposure
_src = textwrap.dedent(inspect.getsource(S.sample_task))
_a = 'camp = rng.standard_normal(len(protos)) * rng.uniform(*PRIOR["camp"])'
_b = '_cz = rng.standard_normal(len(protos)); _csd = rng.uniform(*PRIOR["camp"]); camp = _cz * _csd'
_r = 'return t["u_pe"], t["u_ne"], cells, protos_raw'
_r2 = ('t.update(_sig_lot=sig_lot, _sig_mech=sig_mech, _sig_q=sig_q, _f_lot=f_lot, _ld=dict(ld), _eps_amp=eps_amp, '
       '_camp_sd=_csd)\n    return t["u_pe"], t["u_ne"], cells, protos_raw, t')
assert _src.count(_a) == 1 and _src.count(_r) == 1
_ns = dict(vars(S))
exec(compile(_src.replace(_a, _b).replace(_r, _r2), "sample_task_exposed", "exec"), _ns)
sample_task_x = _ns["sample_task"]


def sample_designs(n_tasks, seed):
    """Design dicts t of sample_batch(n_tasks, 1, seed) (same material clusters / Sobol points; siblings skipped)."""
    from scipy.stats import qmc
    rng = np.random.default_rng(seed)
    U = qmc.Sobol(S.D_SOBOL, scramble=True, seed=seed).random(n_tasks)
    Up = qmc.Sobol(S.D_SOBOL, scramble=True, seed=seed + 7919).random(n_tasks)
    MAT = S.PRIOR["mat"]; ci, left, parent, rho, rho_des = -1, 0, None, 0.0, 0.0
    frng = np.random.default_rng([seed, 4242]); out = []
    for ti in range(n_tasks):
        if left == 0:
            ci += 1; left = int(rng.integers(MAT[0], MAT[1] + 1))
            parent = S.QR(Up[ci], np.random.default_rng([seed, 7919, ci]))
            rho = float(rng.uniform(*S.PRIOR["rho_mat"])); rho = float(np.sqrt(1 - S.lu(rng, *S.PRIOR["s_mat"]) ** 2))
            rho_des = float(np.sqrt(1 - S.lu(rng, *S.PRIOR["s_des"]) ** 2))
        left -= 1
        upe, une, cs, protos, t = sample_task_x(U[ti], rng, 1, parent, rho, rho_des)
        t = dict(t); t["u_pe"], t["u_ne"] = upe, une; t["_seed"], t["_ti"], t["_mat"] = seed, ti, ci
        out.append(t)
        if frng.random() < S.PRIOR["form_sib"]["p"]:
            sample_task_x(U[ti], rng, 1, parent, rho, rho_des, form=protos)
    return out


# ----------------------------------------------------------------------------------------------- simulator drift
_asrc = textwrap.dedent(inspect.getsource(SIM.Cells.age))
_d0 = ('dE = dE * torch.exp(p["eps_a"] * (torch.sin(2 * np.pi * u / 1.6 + p["eps_ph1"]) + 0.6 * torch.sin(2 * np.pi * u / 0.7 + '
       'p["eps_ph2"])))')
_d1 = ('dE = dE * torch.exp(p["dA1"] * torch.sin(2 * np.pi * u / 1.6) + p["dB1"] * torch.cos(2 * np.pi * u / 1.6) + '
       'p["dA2"] * torch.sin(2 * np.pi * u / 0.7) + p["dB2"] * torch.cos(2 * np.pi * u / 0.7))')
assert _asrc.count(_d0) == 1
_ns2 = dict(vars(SIM))
exec(compile(_asrc.replace(_d0, _d1), "age_linear_drift", "exec"), _ns2)


class CellsX(SIM.Cells):
    age = _ns2["age"]


# ----------------------------------------------------------------------------------------------- parameters
# design-level theta in the sampler's coordinates: (name, kind, prior sd of the coordinate). kind 'lin' -> x,
# 'log' -> ln x. sd = range / sqrt(12) of the sampler's uniform / log-uniform draw (normal draws: their sd).
SQ12 = math.sqrt(12.0)
L = math.log
THETA = [
    # cell model (thermodynamics, kinetics, thermal)
    ("V_max", "lin", 0.35 / SQ12), ("V_min", "lin", 0.8 / SQ12), ("np_ratio", "lin", 0.23 / SQ12),
    ("lli_form", "lin", 0.12 / SQ12), ("r0", "log", L(12) / SQ12), ("r1", "log", L(12) / SQ12), ("r2", "log", L(30) / SQ12),
    ("tau2", "log", L(20000 / 300) / SQ12), ("a_lo", "log", L(400) / SQ12), ("a_hi", "log", L(50) / SQ12),
    ("k_e", "lin", 0.04 / SQ12), ("c_lim", "log", L(40 / 3) / SQ12), ("tau_dn", "log", L(100) / SQ12),
    ("tau_dp", "log", L(200) / SQ12), ("Ea_R", "lin", 25e3 / SQ12), ("Ea_Rn_add", "lin", 20e3 / SQ12),
    ("Ea_Dn", "lin", 30e3 / SQ12), ("Ea_Dp", "lin", 30e3 / SQ12), ("Ea_e", "lin", 15e3 / SQ12), ("f_ne", "lin", 0.5 / SQ12),
    ("dT1C", "log", L(100) / SQ12), ("tau_th", "log", L(30) / SQ12),
    # ageing law
    ("L_ref", "log", None), ("w_cal", "lin", 0.15), ("w_cyc", "lin", 0.15), ("w_lamn", "lin", 0.15), ("w_lamp", "lin", 0.15),
    ("n_sei", "lin", 0.35 / SQ12), ("z_cyc", "lin", 0.6 / SQ12), ("z_lam", "lin", 0.6), ("Ea_sei", "lin", 35e3 / SQ12),
    ("Ea_cyc", "lin", 35e3 / SQ12), ("b_ne", "lin", 2.0 / SQ12), ("b_pe", "lin", 2.0 / SQ12), ("beta", "lin", 1.5 / SQ12),
    ("beta_p", "lin", 1.5 / SQ12), ("gamma_c", "lin", 0.95 / SQ12), ("gamma_d", "lin", 0.7 / SQ12),
    ("T_star", "lin", 40.0 / SQ12), ("m_cold", "lin", 1.6 / SQ12), ("E_hot", "log", L(100 / 15) / SQ12),
    ("kap_T", "lin", 2.0 / SQ12), ("kappa_n", "lin", 4.0 / SQ12), ("f_lith_n", "lin", 1 / SQ12), ("f_lith_p", "lin", 1 / SQ12),
    ("phi_pl", "lin", 0.04 / SQ12), ("w_pl", "log", L(2.5) / SQ12), ("k_pl", "log", L(30) / SQ12),
    ("d_clog", "log", L(6) / SQ12), ("base_frac", "log", L(5) / SQ12), ("a_sei0", "lin", 4.5 / SQ12),
    ("a_sei1", "lin", 4.5 / SQ12), ("a_lam1", "lin", 3 / SQ12), ("a_lam2", "lin", 4.5 / SQ12), ("a_tau", "lin", 5 / SQ12),
    ("a_el", "log", L(20) / SQ12), ("L_el_mult", "log", L(6) / SQ12), ("c_se", "lin", 1 / SQ12), ("a_tau1", "lin", 3 / SQ12),
    ("a_H", "lin", 2 / SQ12), ("a_act", "lin", 0.14 / SQ12), ("w_wet", "lin", 1 / SQ12), ("E_act", "log", L(60) / SQ12),
    ("k_si", "lin", 6 / SQ12),
]
# formation-process shift (sampler.PRIOR['form_sib']): coordinates re-drawn for a formation-variant sibling
FORM = [("lli_form", "log", L(1.6 / 0.7) / SQ12), ("n_sei", "lin", 0.35 / SQ12), ("r0", "log", L(1.2 / 0.85) / SQ12),
        ("r1", "log", L(1.6 / 0.63) / SQ12), ("a_lo", "log", L(1.25 / 0.8) / SQ12), ("a_act", "lin", 0.14 / SQ12),
        ("w_wet", "lin", 1 / SQ12), ("L_ref", "log", None)]   # L_ref: sd 0.35 (w_cal + w_cyc) (design-specific)
OFF_FWD = {"w_cal", "w_cyc", "w_lamn", "w_lamp", "d_clog", "a_el"}   # at 0 when switched off: one-sided (forward) FD
MECH = ("a_sei1", "a_lam1", "a_lam2", "b_ne", "b_pe", "k_si", "a_tau", "a_el")


def theta_spec(t):
    """Per-design list of (name, kind, sd, fd) with fd in {'c', 'f'}; drops parameters without any effect."""
    out = []
    for n, kind, sd in THETA:
        if n == "L_ref":
            sd = S.PRIOR["L_fam"][t["pe_family"]][1] * L(10)
        if n == "k_si" and t["si_frac"] <= 0: continue
        if n in ("w_cal", "w_cyc", "w_lamn", "w_lamp"):
            if n == max(("w_cal", "w_cyc", "w_lamn", "w_lamp"), key=lambda k: t[k]): continue   # reference weight
            out.append((n, "lin", sd, "f" if t[n] <= 0 else "c")); continue
        if n in ("d_clog", "a_el") and t[n] <= 0:
            out.append((n, "lin", {"d_clog": 3.0, "a_el": 1.0}[n] / SQ12, "f")); continue
        if n == "w_wet" and t["a_act"] == 0: continue
        out.append((n, kind, sd, "c"))
    return out


def nuis_spec(t):
    """Per-cell nuisance (name, prior sd) from the design's own spreads (sample_task cell loop), cell-level quality
    latent and lot treated as independent per cell (no sharing between reference and query: conservative)."""
    ld, sq, sl, sm = t["_ld"], t["_sig_q"], t["_sig_lot"], t["_sig_mech"]
    out = [("eL", math.sqrt(sl ** 2 + t["sig_age"] ** 2 + (ld["L"] * sq) ** 2)),
           ("ekpl", math.sqrt(sl ** 2 + sm ** 2 + (ld["kpl"] * sq) ** 2)),
           ("ephi", math.sqrt(t["sig_pl"] ** 2 + (0.015 * ld["pl"] * sq) ** 2)),
           ("elli", math.sqrt(t["sig_lli"] ** 2 + (0.03 * ld["lli"] * sq) ** 2)),
           ("er", math.sqrt(t["sig_r"] ** 2 + (ld["r"] * sq) ** 2)),
           ("eLel", max(ld["el"] * sq, 1e-3)), ("enp", math.sqrt(t["sig_mfg"] ** 2 + (0.05 * ld["np"] * sq) ** 2))]
    out += [("m_" + k, sm) for k in MECH if not (k == "k_si" and t["si_frac"] <= 0) and not (k == "a_el" and t["a_el"] <= 0)]
    out += [("w_" + k, sm) for k in ("w_cal", "w_cyc", "w_lamn", "w_lamp") if t[k] > 0]
    ea = max(t["_eps_amp"], 1e-3)
    out += [("dA1", ea / math.sqrt(2)), ("dB1", ea / math.sqrt(2)), ("dA2", 0.6 * ea / math.sqrt(2)), ("dB2", 0.6 * ea / math.sqrt(2))]
    return out


def apply_theta(t, name, kind, dx):
    """Return a copy of design t with coordinate `name` moved by dx (coordinate units), derived values updated."""
    t = dict(t)
    if name == "m_cold":
        t["E_cold"] = t["E_cold"] + dx * (t["Ea_Dn"] + t["Ea_Rn"])
    elif name == "Ea_Rn_add":
        t["Ea_Rn"] = t["Ea_Rn"] + dx; t["E_cold"] *= (t["Ea_Dn"] + t["Ea_Rn"]) / (t["Ea_Dn"] + t["Ea_Rn"] - dx)
    elif name in ("Ea_R", "Ea_Dn"):
        m = t["E_cold"] / (t["Ea_Dn"] + t["Ea_Rn"])
        t[name] = t[name] + dx
        if name == "Ea_R": t["Ea_Rn"] = t["Ea_Rn"] + dx     # Ea_Rn = Ea_R + Ea_Rn_add
        t["E_cold"] = m * (t["Ea_Dn"] + t["Ea_Rn"])
    elif name in ("w_cal", "w_cyc", "w_lamn", "w_lamp"):
        t[name] = t[name] + dx                              # renormalised in make_cell
    elif kind == "log":
        t[name] = t[name] * math.exp(dx)
    else:
        t[name] = t[name] + dx
    if name == "lli_form": t["lli_nom"] = t["lli_nom"]      # nominal capacity unit stays the design's
    return t


def protocol(t, c_ch=0.4, c_dis=1.0, T_C=25.0):
    cap = 1.5 / (t["r0"] + t["r1"] + 0.3 * t["r2"])
    cd = min(c_dis, cap)
    return dict(stepdown=1.0, c_ch=[c_ch] * 3, e_ch=[9.0] * 3, c_cut=0.05, c_dis=cd, c_dis_st=[cd] * 3, e_dis=[9.0] * 3,
                c_cut_d=99.0, dod=1.0, soc_hi=1.0, pw_lo=0.0, pw_hi=0.0, pw_rpt=0.0, T_amb=273.15 + T_C, t_rest1=0.1,
                t_rest2=0.1, has_rpt=0.0, c_rpt=0.5, T_rpt=298.15, V_max=t["V_max"], V_min=t["V_min"], ftag=0.0)


def make_cell(t, proto, nu=None):
    """Flat cell dict (design + protocol + cell nuisance nu: dict name -> value in its coordinate)."""
    nu = nu or {}
    c = {k: v for k, v in t.items() if not k.startswith("_") and k not in ("u_pe", "u_ne") and
         isinstance(v, (int, float, np.floating, np.integer, bool))}
    c.update(proto)
    c["r_scale"] = 1.0; c["cp_scale"] = 1.0
    c["np_ratio"] = c["np_ratio"] * math.exp(nu.get("enp", 0.0))
    c["lli_form"] = c["lli_form"] + nu.get("elli", 0.0)
    for k in ("r0", "r1", "r2"): c[k] = c[k] * math.exp(nu.get("er", 0.0))
    c["phi_pl"] = c["phi_pl"] + nu.get("ephi", 0.0)
    c["L_ref"] = c["L_ref"] * math.exp(nu.get("eL", 0.0))
    c["k_pl"] = c["k_pl"] * math.exp(nu.get("ekpl", 0.0))
    c["L_el_mult"] = c["L_el_mult"] * math.exp(nu.get("eLel", 0.0))
    for k in MECH: c[k] = c[k] * math.exp(nu.get("m_" + k, 0.0))
    raw = np.array([c[k] * math.exp(nu.get("w_" + k, 0.0)) for k in ("w_cal", "w_cyc", "w_lamn", "w_lamp")])
    raw = raw / raw.sum()
    c["w_cal"], c["w_cyc"], c["w_lamn"], c["w_lamp"] = (float(x) for x in raw)
    for k in ("dA1", "dB1", "dA2", "dB2"): c[k] = nu.get(k, 0.0)
    c["eps_a"] = 0.0; c["eps_ph1"] = 0.0; c["eps_ph2"] = 0.0
    c["rate_rec"] = 0.0; c["sig_Q"] = 0.0
    return c


def to_P(cells, upes, unes):
    keys = [k for k in cells[0] if isinstance(cells[0][k], (int, float, np.floating, np.integer, bool))]
    P = {k: np.array([c[k] for c in cells], dtype=np.float64) for k in keys}
    for k in ("c_ch", "e_ch", "c_dis_st", "e_dis"):
        P[k] = np.array([c[k] for c in cells], dtype=np.float64)
    P["U_pe"] = np.stack(upes); P["U_ne"] = np.stack(unes)
    return P


def e_grid(E_end, growth=0.04):
    g = [float(i) for i in range(11)]
    while g[-1] < E_end:
        g.append(g[-1] * (1 + growth))
    return np.array(g)


@torch.no_grad()
def run_fixed(P, grid, features=True, states=False):
    """Deterministic simulation on a fixed throughput grid. Returns Q (B, K) discharge capacity (true), and
    features Vd (B, K), Vc (B, K) mean discharge / charge voltage, tcv (B, K) CV time fraction; NaN once invalid."""
    cells = CellsX(P, "cpu", 0)
    B, K = cells.B, len(grid)
    Q = np.full((B, K), np.nan); Vd = np.full((B, K), np.nan); Vc = np.full((B, K), np.nan); tcv = np.full((B, K), np.nan)
    LPL = np.full((B, K), np.nan); LLI = np.full((B, K), np.nan)
    for _ in range(SIM.N_WARM):
        s0 = cells.render()
    alive = cells.valid_init & torch.isfinite(s0["Qd_true"])
    for j in range(K):
        s = cells.render(record_raw=features)
        a = (alive & torch.isfinite(s["Qd_true"]) & (s["Q_ocv"] > 0.45)).numpy()
        q = s["Qd_true"].numpy().copy(); q[~a] = np.nan; Q[:, j] = q
        if states:
            LPL[:, j] = cells.LLI_pl.numpy(); LLI[:, j] = (cells.LLI_cal + cells.LLI_cyc + cells.LLI_pl + cells.LLI_lam).numpy()
        if features:
            r = s["raw"]; ex = SIM.exact_integrals(r["c"], r["V"], r["dt"], r["act"])
            for arr_, v in ((Vd, ex["Vd_mean"]), (Vc, ex["Vc_mean"]), (tcv, s["t_cv_frac"])):
                v = v.numpy().copy(); v[~a] = np.nan; arr_[:, j] = v
        if j + 1 < K:
            dE = torch.full((B,), float(grid[j + 1] - grid[j]), dtype=torch.float64)
            cells.age(s, dE, alive)
    out = dict(Q=Q, Vd=Vd, Vc=Vc, tcv=tcv)
    if states:
        out["LLI_pl"], out["LLI"] = LPL, LLI
    return out


def eol(grid, Q, thr=0.8):
    """EFC where Q / Q[0] first crosses thr (linear interpolation); inf if never on the grid."""
    soh = Q / Q[:, :1]
    out = np.full(len(Q), np.inf)
    for i in range(len(Q)):
        s = soh[i]; ok = np.isfinite(s)
        idx = np.where(ok & (s < thr))[0]
        if len(idx) == 0:
            continue
        j = idx[0]
        if j == 0: out[i] = 0.0; continue
        s0, s1 = s[j - 1], s[j]
        out[i] = grid[j - 1] + (grid[j] - grid[j - 1]) * (s0 - thr) / (s0 - s1)
    return out
