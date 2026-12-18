"""Batched GPU simulator of the physics-informed prior: virtual cells cycled under their test protocols.

Each cell is a two-electrode OCP model (half-cell curves on a lithiation coordinate, N/P ratio, lithium inventory) with
a resistance network (ohmic R0, two RC branches, an electrolyte branch), solid-diffusion modes, hysteresis and a lumped
thermal model. Every cycle is rendered step by step (CC charge stages, CV hold, rest, CC discharge stages, optional CV
discharge hold, rest) and summarised into the per-cycle features of real cyclers. Between recorded cycles the cell ages
over an adaptive throughput step:

 - SEI growth (power law in an effective time weighted by anode potential and temperature) and cycling-driven SEI,
 - loss of active material of both electrodes (linear or accelerating in a stress integral; stresses: stoichiometry
   swing (Woehler form), charge / discharge rate, cathode top potential, and a two-branch temperature factor with a
   design temperature of slowest aging),
 - lithium plating: irreversible loss proportional to the charge passed while the local anode potential is below the
   plating threshold,
 - pore clogging, electrolyte dry-out (knee), impedance growth, early capacity change (activation / wetting),
 - reversible recovery events and capacity measurement noise (applied to label and feature alike).

Every stress is normalised by the same cell's fresh value under a reference cycle (CC-CV 1C / CC 1C, 25 degC, full
window), so the mechanism mix defines the fade budget at the lifetime scale L_ref. The capacity label is the measured
cycle capacity for full-depth cells and a reference performance test over the full window for partial-depth (and
some partial-window) cells.
"""
import numpy as np
import torch
import torch.nn.functional as F

from ..constants import R_GAS, T_REF, VGRID
from ..features import cycle_summary

FADE_BUDGET = 0.2      # capacity loss at L_ref under the reference cycle (defines EOL 80 %)
PL_DEPTH_REF = 0.01    # V: k_pl is the irreversible loss per unit charge passed 10 mV below the plating threshold
SEI_REF = 0.1          # LLI_sei scale for pore clogging / electrolyte coupling
N_CC, N_CV, N_REST, N_DIS, N_RPT = 64, 40, 12, 128, 128
DIFF_L2 = (20.191, 59.680, 118.900)
DIFF_W = (0.09905, 0.03351, 0.01682)
DIFF_I = 0.2 - sum(DIFF_W)


def arr(Ea, T):
    return torch.exp(Ea / R_GAS * (1.0 / T_REF - 1.0 / T))


def interp_table(tab, s):
    """tab (B,N) decreasing on uniform s in [0,1]; s (B,) or (B,G). Steep linear extrapolation outside."""
    N = tab.shape[1]
    squeeze = s.dim() == 1
    if squeeze:
        s = s[:, None]
    s = torch.nan_to_num(s, nan=0.5, posinf=2.0, neginf=-1.0)
    x = s.clamp(0.0, 1.0) * (N - 1)
    i0 = x.floor().long().clamp(max=N - 2)
    f = x - i0
    u = tab.gather(1, i0) * (1 - f) + tab.gather(1, i0 + 1) * f
    u = u + 5.0 * (-s).clamp(min=0) - 5.0 * (s - 1).clamp(min=0)
    return u[:, 0] if squeeze else u


class Cells:
    def __init__(self, P, device, seed=0):
        self.dev = device
        f64 = dict(dtype=torch.float64, device=device)
        t = lambda k: torch.as_tensor(P[k], **f64)
        self.p = {k: t(k) for k in P if isinstance(P[k], np.ndarray) and P[k].dtype.kind in "fb" and P[k].ndim == 1}
        p = self.p
        B_ = len(P["c_dis"]); self.B = B_
        z_ = torch.zeros(B_, **f64)
        self.c_ch, self.e_ch = t("c_ch"), t("e_ch")
        self.c_dst, self.e_dis = t("c_dis_st"), t("e_dis")
        self.U_pe, self.U_ne = t("U_pe"), t("U_ne")
        L2 = torch.tensor(DIFF_L2, **f64); W = torch.tensor(DIFF_W, **f64)
        for e in ("n", "p"):
            td = p["tau_d" + e]
            setattr(self, "dtau_" + e, (td[:, None] / L2).clamp(min=1e-9))
            setattr(self, "damp_" + e, td[:, None] / 3 * W)
            setattr(self, "dins_" + e, td / 3 * DIFF_I)
        self.c_cut_d = p["c_cut_d"]
        self.n_cvd = N_CV if bool((self.c_cut_d < 50).any()) else 0
        self.soc_hi = p["soc_hi"]
        self.gen = torch.Generator(device=device).manual_seed(seed)
        self.dVw = p["V_max"] - p["V_min"]                     # full window (resistance scale, label window)
        # ---- capacities: nominal design (cp = 1, np_nom, lli_nom) defines the capacity unit
        self.C_p, self.C_n, self.nLi = torch.ones_like(z_), p["np_nom"].clone(), 1 - p["lli_nom"]
        qb, qt = self.bounds(); Qn = qt - qb
        C_p = p["cp_scale"]; C_n = p["np_ratio"] * C_p; nLi = C_p * (1 - p["lli_form"])
        self.C_p, self.C_n, self.nLi = C_p.clone(), C_n.clone(), nLi.clone()
        qb, qt = self.bounds()
        Q0 = qt - qb
        self.valid_init = torch.isfinite(Q0) & (Q0 > 0.5 * torch.minimum(C_p, C_n))
        ok_n = torch.isfinite(Qn) & (Qn > 0.05)
        self.valid_init = self.valid_init & ok_n
        Qn = torch.where(self.valid_init, Qn, torch.ones_like(Qn))
        self.C_p0, self.C_n0, self.nLi0 = C_p / Qn, C_n / Qn, nLi / Qn
        self.C_p, self.C_n, self.nLi = self.C_p0.clone(), self.C_n0.clone(), self.nLi0.clone()
        qb, qt = self.bounds()
        self.Q_fresh = (qt - qb)
        # ---- cycling window: full window, or a partial voltage window given in SOC units of the fresh OCV
        self.Vlo, self.Vhi = p["V_min"].clone(), p["V_max"].clone()
        self.pw = (p["pw_hi"] - p["pw_lo"]).clamp(min=0)
        pwm = self.pw > 0
        if bool(pwm.any()):
            qlo = qb + p["pw_lo"] * self.Q_fresh; qhi = qb + p["pw_hi"] * self.Q_fresh
            self.Vlo = torch.where(pwm, self._ocv_B(qlo), self.Vlo)
            self.Vhi = torch.where(pwm, self._ocv_B(qhi), self.Vhi)
        self.dVc = (self.Vhi - self.Vlo).clamp(min=1e-3)
        self.qbot0_B = qb
        z0 = torch.zeros(self.B, **f64)
        self.tau_eff, self.S_cyc, self.S_ln, self.S_lp = z0.clone(), z0.clone(), z0.clone(), z0.clone()
        self.LLI_cal, self.LLI_cyc, self.LLI_pl, self.LLI_lam = z0.clone(), z0.clone(), z0.clone(), z0.clone()
        self.LAMn, self.LAMp = z0.clone(), z0.clone()
        self.r_fac = torch.ones_like(z0)
        self.r0f, self.r1f, self.r2f, self.tau2f, self.tau1f, self.Hf = (torch.ones_like(z0) for _ in range(6))
        self.el, self.clog = z0.clone(), torch.ones_like(z0)
        self.E_tot, self.E_el, self.LLI_act = z0.clone(), z0.clone(), z0.clone()
        self.carry = None
        self.R_ref = (p["r0"] + p["r1"] + p["r2"]) * self.dVw * p["r_scale"]
        # ---- per-cell reference cycle (fresh, 1C/1C, 25 degC, full window): stress normalisation
        self.ref = self._reference()
        L = p["L_ref"]; F_ = FADE_BUDGET * p["base_frac"]
        tpe = self.ref["t_per_E"]
        self.tau_ref = L * tpe
        self.k_cal = p["w_cal"] * F_ / self.tau_ref ** p["n_sei"]
        self.k_cyc = p["w_cyc"] * F_ / L
        self.k_lamn = p["w_lamn"] * F_ * p["kappa_n"] / L
        self.k_lamp = p["w_lamp"] * F_ / L
        self.L_el = L * p["L_el_mult"]

    # ------------------------------------------------------------ thermodynamics
    def _ocv_B(self, q):
        sq = q.dim() == 1
        Cn = self.C_n if sq else self.C_n[:, None]
        Cp = self.C_p if sq else self.C_p[:, None]
        nL = self.nLi if sq else self.nLi[:, None]
        return interp_table(self.U_pe, (nL - q) / Cp) - interp_table(self.U_ne, q / Cn)

    def ocv_s(self, q, Sn, Sp):
        return interp_table(self.U_pe, (self.nLi - q - Sp) / self.C_p) - interp_table(self.U_ne, (q + Sn) / self.C_n)

    def _bisect(self, f, lo, hi, it=48):
        for _ in range(it):
            mid = 0.5 * (lo + hi)
            pos = f(mid) > 0
            hi = torch.where(pos, mid, hi); lo = torch.where(pos, lo, mid)
        return 0.5 * (lo + hi)

    def bounds(self):
        """Equilibrium charge coordinate at OCV = V_min (bottom) and OCV = V_max (top) of the FULL window."""
        p = self.p
        lo = (self.nLi - self.C_p).clamp(min=0) - 0.05
        hi = torch.minimum(self.C_n, self.nLi) + 0.05
        qb = self._bisect(lambda q: self._ocv_B(q) - p["V_min"], lo.clone(), hi.clone())
        qt = self._bisect(lambda q: self._ocv_B(q) - p["V_max"], lo.clone(), hi.clone())
        return qb, qt

    # ------------------------------------------------------------ kinetics
    def resist(self, z, T):
        p = self.p
        zc = z.clamp(0, 1)
        soc_f = 1 + p["a_lo"] * torch.exp(-zc / p["w_lo1"]) + p["a_hi"] * torch.exp(-(1 - zc) / p["w_hi1"])
        g = p["r_scale"] * self.dVw * self._kin(T)[0]
        soc_f2 = 1 + p["a_lo2"] * torch.exp(-zc / p["w_lo2"]) + p["a_hi2"] * torch.exp(-(1 - zc) / p["w_hi2"])
        return p["r0"] * g * soc_f * self.r0f, p["r1"] * g * soc_f * self.r1f, p["r2"] * g * soc_f2 * self.r2f

    def _kin(self, T):
        """charge-transfer temperature factor: anode (Ea_Rn) and the rest (Ea_R) age with their own activation energy.
        Returns (resistance factor relative to 25 degC, anode share of the kinetic overpotential)."""
        p = self.p
        ap = 1 / arr(p["Ea_R"], T)
        an = 1 / arr(p["Ea_Rn"], T)
        g = p["f_ne"] * an + (1 - p["f_ne"]) * ap
        return g, p["f_ne"] * an / g

    def _diff(self, T):
        """solid-diffusion modes at temperature T (diffusion time ~ 1/D, Arrhenius)."""
        p = self.p
        fn = 1 / arr(p["Ea_Dn"], T)
        fp = 1 / arr(p["Ea_Dp"], T)
        return (self.dtau_n * fn[:, None], self.dtau_p * fp[:, None], self.damp_n * fn[:, None], self.damp_p * fp[:, None],
                self.dins_n * fn, self.dins_p * fp)

    def _c_lim(self, T):
        p = self.p
        c = p["c_lim"] / (1 + self.el)
        return c * arr(p["Ea_e"], T)

    # ------------------------------------------------------------ reference cycle
    def _reference(self):
        p, B = self.p, self.B
        f64 = dict(device=self.dev, dtype=torch.float64)
        one = torch.ones(B, **f64)
        pk = ("c_dis", "dod", "T_amb", "t_rest1", "t_rest2", "c_cut", "stepdown")
        ak = ("c_ch", "e_ch", "c_dst", "e_dis", "c_cut_d", "Vlo", "Vhi", "soc_hi", "n_cvd", "dVc")
        sp = {k: p.get(k) for k in pk}; sa = {k: getattr(self, k) for k in ak}
        p.update(c_dis=one, dod=one, T_amb=one * T_REF, t_rest1=one * 0.25, t_rest2=one * 0.25, c_cut=one * 0.05, stepdown=0 * one)
        self.c_ch = one[:, None].repeat(1, 3); self.e_ch = 9 * self.c_ch; self.c_dst = self.c_ch.clone(); self.e_dis = 9 * self.c_ch
        self.c_cut_d = 99 * one; self.Vlo, self.Vhi = p["V_min"], p["V_max"]; self.soc_hi = one; self.n_cvd = 0; self.dVc = self.dVw
        self.carry = None
        self.render()
        s = self.render()
        for k, v in sp.items():
            if v is None: p.pop(k, None)
            else: p[k] = v
        for k, v in sa.items():
            setattr(self, k, v)
        self.carry = None
        Qd = s["Qd_true"].clamp(min=1e-3)
        return dict(phin_avg=s["phin_avg"], phip_max=s["phip_max"], dx_ne=s["dx_ne"].clamp(min=0.05), dy_pe=s["dy_pe"].clamp(min=0.05),
                    c_mean=s["c_mean"].clamp(min=0.05), c_chg=s["c_chg"].clamp(min=0.05), c_dsg=s["c_dsg"].clamp(min=0.05), T_avg=s["T_avg"], T_chg=s["T_chg"], t_per_E=(s["t_cycle"] / Qd).clamp(0.5, 20),
                    pl_cyc=s["pl_cyc"], Qd=Qd)

    # ------------------------------------------------------------ one cycle
    def render(self, record_raw=False):
        p, B, dev = self.p, self.B, self.dev
        qb, qt = self.bounds()
        Qeq = (qt - qb).clamp(min=1e-3)
        Tamb = p["T_amb"]
        H = p["H"] * self.Hf; gam = p["gam_h"]; t1, t2 = p["tau1"] * self.tau1f, p["tau2"] * self.tau2f
        te = p["tau_e"]; c_lim = self._c_lim(Tamb); k_e = p["k_e"]
        eta_e = lambda c: k_e * torch.atanh((c / c_lim).clamp(-0.97, 0.97))
        f64 = dict(device=dev, dtype=torch.float64)
        Vlo, Vhi = self.Vlo, self.Vhi
        clog = self.clog
        phi_pl, w_pl = p["phi_pl"], p["w_pl"]

        tn, tp, an, ap, i_n, i_p = self._diff(Tamb)
        Sss_n = p["c_dis"] * (an.sum(1) + i_n); Sss_p = p["c_dis"] * (ap.sum(1) + i_p)

        def f_bot(q):
            R0, R1, R2 = self.resist((q - qb) / Qeq, Tamb)
            return self.ocv_s(q, -Sss_n, -Sss_p) - H - p["c_dis"] * (R0 + R1 + R2) - Vlo
        q_low = self._bisect(f_bot, qb - 0.05, qt.clone())
        full = p["dod"] >= 0.999
        win = (~full) & (self.soc_hi < 0.999)                           # SOC-centred partial-DoD window
        q_top_t = torch.where(win, qb + self.soc_hi * Qeq, qt + 1.0)    # charge-amount limit of the window top
        q_bot_w = torch.maximum(torch.minimum(q_top_t, qt) - p["dod"], q_low)
        q = torch.where(full, q_low, q_bot_w)
        R0, R1, R2 = self.resist((q - qb) / Qeq, Tamb)
        tdis = p["dod"] / p["c_dis"]
        V1 = -p["c_dis"] * R1 * (1 - torch.exp(-tdis / t1)) * torch.exp(-p["t_rest2"] / t1)
        V2 = -p["c_dis"] * R2 * (1 - torch.exp(-tdis / t2)) * torch.exp(-p["t_rest2"] / t2)
        V3 = -eta_e(p["c_dis"]) * torch.exp(-p["t_rest2"] / te)
        tdis_ = tdis[:, None]; tr2 = p["t_rest2"][:, None]; cd_ = p["c_dis"][:, None]
        sn = -an * cd_ * (1 - torch.exp(-tdis_ / tn)) * torch.exp(-tr2 / tn)
        sp = -ap * cd_ * (1 - torch.exp(-tdis_ / tp)) * torch.exp(-tr2 / tp)
        h = -H.clone(); T = Tamb.clone()
        if self.carry is not None:
            zc, V1, V2, V3, h, T, sn, sp = self.carry
            q = torch.where(win, q_bot_w, qb + zc * Qeq)                # SOC windows are re-anchored every cycle
        rec = {k: [] for k in ("V", "c", "T", "q", "dt", "act", "z", "phin", "phip", "x", "y")}
        pl_acc = torch.zeros(B, **f64)

        def surf(c, sn_, sp_):
            return sn_.sum(1) + i_n * c, sp_.sum(1) + i_p * c

        def do_step(c, dt, act):
            nonlocal q, V1, V2, V3, h, T, sn, sp, pl_acc
            dt = torch.where(act, dt, torch.zeros_like(dt))
            c = torch.where(act, c, torch.zeros_like(c))
            z = (q - qb) / Qeq
            R0, R1, R2 = self.resist(z, T)
            e1, e2 = torch.exp(-dt / t1), torch.exp(-dt / t2)
            V1 = V1 * e1 + c * R1 * (1 - e1)
            V2 = V2 * e2 + c * R2 * (1 - e2)
            e3 = torch.exp(-dt / te); V3 = V3 * e3 + eta_e(c) * (1 - e3)
            en, ep = torch.exp(-dt[:, None] / tn), torch.exp(-dt[:, None] / tp)
            sn = sn * en + an * c[:, None] * (1 - en); sp = sp * ep + ap * c[:, None] * (1 - ep)
            Sn, Sp = surf(c, sn, sp)
            q = q + c * dt
            sgn = torch.sign(c)
            h = torch.where(c != 0, sgn * H + (h - sgn * H) * torch.exp(-gam * c.abs() * dt), h)
            Tss = Tamb + p["dT1C"] * c ** 2 * (R0 + R1 + R2) / self.R_ref
            T = Tss + (T - Tss) * torch.exp(-dt / p["tau_th"])
            xs, ys = q / self.C_n, (self.nLi - q) / self.C_p
            Un, Up = interp_table(self.U_ne, xs + Sn / self.C_n), interp_table(self.U_pe, ys - Sp / self.C_p)
            eta_k = c * R0 + V1 + V3                     # kinetic / ohmic / electrolyte: split between the electrodes
            eta = eta_k + V2
            V = Up - Un + h + eta
            fne = self._kin(T)[1]
            phin = Un - fne * clog * eta_k               # local anode potential vs Li (charging: below its OCP)
            phip = Up + (1 - fne) * eta_k
            depth = w_pl * F.softplus((phi_pl - phin) / w_pl)
            pl_acc = pl_acc + c.clamp(min=0) * dt * depth / PL_DEPTH_REF
            for k, v in (("V", V), ("c", c), ("T", T), ("q", q), ("dt", dt), ("act", act), ("z", (q - qb) / Qeq),
                         ("phin", phin), ("phip", phip), ("x", xs), ("y", ys)):
                rec[k].append(v)
            return V

        slope = {1: torch.zeros(B, **f64), -1: torch.zeros(B, **f64)}
        slope0 = {1: torch.zeros(B, **f64), -1: torch.zeros(B, **f64)}

        def limited_step(c, dt, act, V_lim, sgn, tol=2e-3):
            R0s, _, _ = self.resist((q - qb) / Qeq, T)
            Vs = self.ocv_s(q, *surf(c, sn, sp)) + h + c * R0s + V1 + V2 + V3
            gap = sgn * (V_lim - Vs)
            at_lim = act & (gap <= tol)
            act = act & ~at_lim
            dq_full = (c * dt).abs()
            s1, s0 = sgn * slope[sgn], sgn * slope0[sgn]
            growth = torch.where(s0 > 0, s1 / s0.clamp(min=1e-12), torch.ones_like(s1)).clamp(1, 8) ** 2
            rise = s1 * growth * dq_full
            f = torch.where(rise > 0.5 * gap, (0.5 * gap / rise.clamp(min=1e-12)).clamp(0, 1), torch.ones_like(gap))
            V = do_step(c, dt * f, act)
            dq = dq_full * f
            upd = act & (dq > 1e-6)
            slope0[sgn] = torch.where(upd, slope[sgn], slope0[sgn])
            slope[sgn] = torch.where(upd, (V - Vs) / dq.clamp(min=1e-12), slope[sgn])
            done = at_lim | (act & (sgn * (V_lim - V) <= tol))
            return V, done

        # ---- CC charge stages (charge-amount limit q_top_t for SOC windows)
        q0 = q.clone(); cc_done = torch.zeros(B, dtype=torch.bool, device=dev)
        sd = p["stepdown"] > 0.5
        c_last = self.c_ch[:, 0].clone()
        lim_w = q_top_t - q0
        for k in range(3):
            tgt = torch.where(self.e_ch[:, k] > 5, qt - q0 + 0.15, self.e_ch[:, k])
            tgt = torch.minimum(tgt, lim_w)
            dq = (tgt - (q - q0)).clamp(min=0) / N_CC
            ck = self.c_ch[:, k]
            sdone = torch.where(sd, torch.zeros_like(cc_done), cc_done)
            for _ in range(N_CC):
                act = (~sdone) & (dq > 0)
                V, crossed = limited_step(ck, dq / ck, act, Vhi, 1)
                c_last = torch.where(act, ck, c_last)
                sdone = sdone | crossed | (act & (V >= Vhi))
            cc_done = torch.where(sd, sdone, cc_done | sdone)
        q_cc_end = q.clone()

        def cv_hold(V_lim, sgn, c_prev, done, c_cut):
            for i in range(N_CV):
                dt = torch.full((B,), 10 / 3600 * 1.105 ** i, **f64)
                R0, R1, R2 = self.resist((q - qb) / Qeq, T)
                e1, e2, e3 = torch.exp(-dt / t1), torch.exp(-dt / t2), torch.exp(-dt / te)
                en, ep = torch.exp(-dt[:, None] / tn), torch.exp(-dt[:, None] / tp)
                Sn0, Sp0 = (sn * en).sum(1), (sp * ep).sum(1)
                bn, bp = (an * (1 - en)).sum(1) + i_n, (ap * (1 - ep)).sum(1) + i_p
                g0 = self.ocv_s(q, Sn0, Sp0)
                Rl = R0 + R1 * (1 - e1) + R2 * (1 - e2) + k_e / c_lim * (1 - e3)
                num = sgn * (V_lim - g0 - h - V1 * e1 - V2 * e2 - V3 * e3)
                fv = lambda m_: Rl * m_ + sgn * (self.ocv_s(q + sgn * m_ * dt, Sn0 + sgn * bn * m_, Sp0 + sgn * bp * m_) - g0) - num
                lo, hi = torch.zeros_like(c_prev), c_prev.clone(); flo, fhi = -num, fv(hi)
                for _ in range(8):
                    mid = 0.5 * (lo + hi); fm = fv(mid); pos = fm > 0
                    hi, fhi = torch.where(pos, mid, hi), torch.where(pos, fm, fhi)
                    lo, flo = torch.where(pos, lo, mid), torch.where(pos, flo, fm)
                w_ = (-flo / (fhi - flo).clamp(min=1e-12)).clamp(0, 1)
                m = torch.where(fhi <= 0, c_prev, torch.where(flo >= 0, torch.zeros_like(lo), lo + w_ * (hi - lo)))
                if sgn > 0:                                              # SOC windows: no charge beyond the window top
                    m = torch.minimum(m, ((q_top_t - q) / dt).clamp(min=0))
                c = sgn * m
                act = ~done
                do_step(c, dt, act)
                c_prev = torch.where(act, sgn * c, c_prev)
                done = done | (sgn * c < c_cut)
                if sgn > 0:
                    done = done | (q >= q_top_t - 1e-6)

        cv_hold(Vhi, 1, c_last, ~cc_done, p["c_cut"])
        q_ch_end = q.clone()
        w = 1.5 ** torch.arange(N_REST, **f64); w = w / w.sum()
        for i in range(N_REST):
            do_step(torch.zeros(B, **f64), p["t_rest1"] * w[i], p["t_rest1"] > 0)
        # ---- CC discharge (partial DoD: closed cycle, discharge <= this cycle's charge)
        q_d0 = q.clone()
        dod_c = torch.where(full, p["dod"], torch.minimum(p["dod"], (q_ch_end - q0).clamp(min=1e-3)))
        tgt = torch.where(full, q - qb + 0.15, dod_c)
        dq = tgt / N_DIS
        dis_done = torch.zeros(B, dtype=torch.bool, device=dev); hit_min = torch.zeros_like(dis_done)
        for _ in range(N_DIS):
            act = ~dis_done
            dd = q_d0 - q
            kst = (dd >= self.e_dis[:, 0] - 1e-9).long() + (dd >= self.e_dis[:, 1] - 1e-9).long()
            cd = self.c_dst.gather(1, kst[:, None])[:, 0]
            V, crossed = limited_step(-cd, dq / cd, act, Vlo, -1)
            cross = crossed | (act & (V <= Vlo))
            hit_min = hit_min | cross
            dis_done = dis_done | cross | ((q_d0 - q) >= dod_c - 1e-9) & ~full
        if self.n_cvd:
            cv_hold(Vlo, -1, self.c_dst[:, 2].clone(), ~(hit_min & (self.c_cut_d < p["c_dis"])), self.c_cut_d)
        q_d_end = q.clone()
        for i in range(N_REST):
            do_step(torch.zeros(B, **f64), p["t_rest2"] * w[i], p["t_rest2"] > 0)
        self.carry = ((q_d_end - qb) / Qeq, V1.clone(), V2.clone(), V3.clone(), h.clone(), T.clone(), sn.clone(), sp.clone())

        R = {k: torch.stack(v, 1) for k, v in rec.items()}
        out = self._summarise(R, qb, qt, q0, q_cc_end, q_ch_end, q_d0, q_d_end, record_raw)
        out["pl_cyc"] = pl_acc
        return out

    def _noise(self, shape):
        return torch.randn(shape, generator=self.gen, device=self.dev, dtype=torch.float64)

    def _summarise(self, R, qb, qt, q0, q_cc_end, q_ch_end, q_d0, q_d_end, record_raw):
        p, B = self.p, self.B
        n_ch = 3 * N_CC; s_r1 = n_ch + N_CV; s_dis = s_r1 + N_REST; s_r2 = s_dis + N_DIS + self.n_cvd
        act, dt, c = R["act"], R["dt"], R["c"]
        V_obs = R["V"] + p["sig_v"][:, None] * self._noise(R["V"].shape)
        T_obs = R["T"] + p["T_off"][:, None] + p["sig_T"][:, None] * self._noise(R["T"].shape)
        out = {}
        out["Qd_true"], out["Qc_true"] = q_d0 - q_d_end, q_ch_end - q0
        t_ch = dt[:, :s_r1].sum(1); t_cv = dt[:, n_ch:s_r1].sum(1)
        out["t_cv_frac"] = t_cv / t_ch.clamp(min=1e-9)
        out["cc_frac"] = (q_cc_end - q0) / (q_ch_end - q0).clamp(min=1e-9)
        wt = dt * act
        tt = wt.sum(1).clamp(min=1e-9)
        out["t_cycle"] = tt
        out["T_avg"] = (R["T"] * wt).sum(1) / tt
        wc = wt * (c > 0)                                              # mean temperature while charging
        out["T_chg"] = torch.where(wc.sum(1) > 0, (R["T"] * wc).sum(1) / wc.sum(1).clamp(min=1e-9), out["T_avg"])
        out["T_max_true"] = torch.where(act, R["T"], torch.full_like(R["T"], -1e9)).max(1).values
        out["soc_avg"] = (R["z"].clamp(0, 1) * wt).sum(1) / tt
        sn = R["q"] / self.C_n[:, None]; sp = (self.nLi[:, None] - R["q"]) / self.C_p[:, None]
        out["x_top"] = torch.where(act[:, :s_r1], sn[:, :s_r1], torch.zeros_like(sn[:, :s_r1])).max(1).values
        out["x_avg"] = (sn * wt).sum(1) / tt; out["y_avg"] = (sp * wt).sum(1) / tt
        big = torch.full_like(R["phin"], 9.0)
        out["phin_min"] = torch.where(act[:, :s_r1], R["phin"][:, :s_r1], big[:, :s_r1]).min(1).values
        out["phin_avg"] = (R["phin"] * wt).sum(1) / tt
        out["phip_max"] = torch.where(act[:, :s_r1], R["phip"][:, :s_r1], -big[:, :s_r1]).max(1).values
        xa = torch.where(act, R["x"], torch.full_like(R["x"], float("nan")))
        ya = torch.where(act, R["y"], torch.full_like(R["y"], float("nan")))
        out["dx_ne"] = (torch.nan_to_num(xa, nan=-9).max(1).values - torch.nan_to_num(xa, nan=9).min(1).values).clamp(0, 1.5)
        out["dy_pe"] = (torch.nan_to_num(ya, nan=-9).max(1).values - torch.nan_to_num(ya, nan=9).min(1).values).clamp(0, 1.5)
        cc_mask = act[:, :n_ch] & (c[:, :n_ch] > 0)
        out["c_ch_max"] = torch.where(cc_mask, c[:, :n_ch], torch.zeros_like(c[:, :n_ch])).max(1).values
        t_dis = dt[:, s_dis:s_r2].sum(1)
        out["c_mean"] = (out["Qc_true"] + out["Qd_true"]) / (t_ch + t_dis).clamp(min=1e-9)
        out["c_chg"] = out["Qc_true"] / t_ch.clamp(min=1e-9)          # time-averaged charge / discharge current
        out["c_dsg"] = out["Qd_true"] / t_dis.clamp(min=1e-9)
        out["Q_ocv"] = qt - qb
        if record_raw:
            out["raw"] = dict(V=V_obs, T=T_obs, c=c, dt=dt, act=act)
        return out

    # ------------------------------------------------------------ RPT over the FULL window (aged dynamics)
    def rpt(self):
        p, B = self.p, self.B
        qb, qt = self.bounds()
        T = p["T_rpt"]
        H = p["H"] * self.Hf; t1, t2 = p["tau1"] * self.tau1f, p["tau2"] * self.tau2f
        te = p["tau_e"]; c_lim = self._c_lim(T); k_e = p["k_e"]
        tn, tp, an, ap, i_n, i_p = self._diff(T)
        q = qt.clone(); V1 = torch.zeros_like(q); V2 = torch.zeros_like(q); V3 = torch.zeros_like(q); h = H.clone()
        sn = torch.zeros_like(an); sp = torch.zeros_like(ap)
        dq = (qt - qb + 0.15) / N_RPT
        c = p["c_rpt"]; dt = dq / c
        e3_ = torch.exp(-dt / te); eta3 = k_e * torch.atanh((c / c_lim).clamp(-0.97, 0.97))
        done = torch.zeros(B, dtype=torch.bool, device=self.dev); Q = torch.zeros_like(q)
        Vp = torch.full((B,), 9.0, device=self.dev, dtype=torch.float64)
        Qeq = (qt - qb).clamp(min=1e-3)
        for _ in range(N_RPT):
            R0, R1, R2 = self.resist((q - qb) / Qeq, T)
            e1, e2 = torch.exp(-dt / t1), torch.exp(-dt / t2)
            V1n = V1 * e1 - c * R1 * (1 - e1); V2n = V2 * e2 - c * R2 * (1 - e2); V3n = V3 * e3_ - eta3 * (1 - e3_)
            qn = q - dq
            hn = -H + (h + H) * torch.exp(-p["gam_h"] * dq)
            en, ep = torch.exp(-dt[:, None] / tn), torch.exp(-dt[:, None] / tp)
            snn = sn * en - an * c[:, None] * (1 - en); spn = sp * ep - ap * c[:, None] * (1 - ep)
            V = self.ocv_s(qn, snn.sum(1) - i_n * c, spn.sum(1) - i_p * c) + hn - c * R0 + V1n + V2n + V3n
            act = ~done
            sn = torch.where(act[:, None], snn, sn); sp = torch.where(act[:, None], spn, sp)
            q = torch.where(act, qn, q); V1 = torch.where(act, V1n, V1); V2 = torch.where(act, V2n, V2)
            V3 = torch.where(act, V3n, V3); h = torch.where(act, hn, h)
            cross = act & (V <= p["V_min"])
            frac = ((Vp - p["V_min"]) / (Vp - V).clamp(min=1e-9)).clamp(0, 1)
            Q = torch.where(act, Q + torch.where(cross, frac, torch.ones_like(frac)) * dq, Q)
            Vp = torch.where(act, V, Vp)
            done = done | cross
        return Q * (1 + p["eps_I"])

    def _t2b(self, T):
        """Log of the two-branch temperature factor of the cycling stress (0 at T = T*):
        (1/kap) log(a exp(kap Ec x) + b exp(-kap Eh x)), x = (1/T - 1/T*)/R, a = Eh/(Ec+Eh), b = Ec/(Ec+Eh), i.e. a smooth
        maximum of a cold branch (apparent activation energy -E_cold) and a hot branch (+E_hot) with its minimum at T*."""
        p = self.p
        Ec, Eh, k = p["E_cold"], p["E_hot"], p["kap_T"]
        x = (1.0 / T - 1.0 / p["T_star"]) / R_GAS
        lc = torch.log(Eh / (Ec + Eh)) + k * Ec * x
        return torch.logaddexp(lc, torch.log(Ec / (Ec + Eh)) - k * Eh * x) / k

    # ------------------------------------------------------------ aging update over dE (throughput units)
    def age(self, s, dE, alive):
        p, r = self.p, self.ref
        dE = torch.where(alive, dE, torch.zeros_like(dE))
        dE_true = dE
        # model-discrepancy drift of the aging rate, smooth in log throughput
        u = torch.log1p(self.E_tot / 50.0)
        dE = dE * torch.exp(p["eps_a"] * (torch.sin(2 * np.pi * u / 1.6 + p["eps_ph1"]) + 0.6 * torch.sin(2 * np.pi * u / 0.7 + p["eps_ph2"])))
        Tavg = s["T_avg"]
        Qd = s["Qd_true"].clamp(min=1e-3)
        t_per_E = s["t_cycle"] / Qd
        n_cyc = dE / Qd
        n_cyc_true = dE_true / Qd
        LLI_before = self.LLI_cal + self.LLI_cyc + self.LLI_pl + self.LLI_lam + self.LLI_act
        si = 1 + p["k_si"] * p["si_frac"]
        # SEI (diffusion-limited, power law in effective time): anode potential and temperature relative to the reference
        a_sei = arr(p["Ea_sei"], Tavg) / arr(p["Ea_sei"], r["T_avg"])
        self.tau_eff = self.tau_eff + a_sei * torch.exp(p["b_ne"] * (r["phin_avg"] - s["phin_avg"]) / 0.1).clamp(max=50) * t_per_E * dE
        self.LLI_cal = self.k_cal * self.tau_eff ** p["n_sei"]
        a_cyc = arr(p["Ea_cyc"], Tavg) / arr(p["Ea_cyc"], r["T_avg"])
        # cycling stress (cracking-driven SEI, LAM): two-branch temperature factor, normalised at the reference cycle
        a_mech = torch.exp(self._t2b(Tavg) - self._t2b(r["T_avg"]))
        sw_n = (s["dx_ne"] / r["dx_ne"]).clamp(1e-3, 3.0); sw_p = (s["dy_pe"] / r["dy_pe"]).clamp(1e-3, 3.0)
        # charge and discharge rate act separately (the rate dependence flattens below RATE_FLOOR x the reference rate)
        cr = (s["c_chg"] / r["c_chg"]).clamp(min=RATE_FLOOR) ** p["gamma_c"] * (s["c_dsg"] / r["c_dsg"]).clamp(min=RATE_FLOOR) ** p["gamma_d"]
        # Woehler: damage per cycle ~ swing^beta  ->  per unit throughput ~ swing^(beta - 1)
        st_n = a_mech * sw_n ** (p["beta"] - SWING_EXP_SHIFT) * cr * si
        st_p = a_mech * sw_p ** (p["beta_p"] - SWING_EXP_SHIFT) * cr * torch.exp(p["b_pe"] * (s["phip_max"] - r["phip_max"]) / 0.2).clamp(max=50)
        L_ = p["L_ref"]
        self.S_cyc = self.S_cyc + st_n * dE
        self.LLI_cyc = self.k_cyc * L_ * (self.S_cyc / L_).clamp(min=0) ** p["z_cyc"]
        z_l = p["z_lam"]
        self.S_ln = self.S_ln + st_n * dE; self.S_lp = self.S_lp + st_p * dE
        shp = lambda x: x ** z_l
        Ln_new = (self.k_lamn * L_ * shp((self.S_ln / L_).clamp(min=0))).clamp(max=0.95)
        Lp_new = (self.k_lamp * L_ * shp((self.S_lp / L_).clamp(min=0))).clamp(max=0.95)
        dLn, dLp = (Ln_new - self.LAMn).clamp(min=0), (Lp_new - self.LAMp).clamp(min=0)
        self.LAMn = torch.maximum(self.LAMn, Ln_new); self.LAMp = torch.maximum(self.LAMp, Lp_new)
        # lithium plating: irreversible share of the charge passed below the threshold (integrated in render)
        self.LLI_pl = (self.LLI_pl + p["k_pl"] * s["pl_cyc"] * n_cyc).clamp(max=0.8)
        self.LLI_lam = self.LLI_lam + p["f_lith_n"] * s["x_avg"].clamp(0, 1) * dLn * self.C_n0 \
                                    + p["f_lith_p"] * s["y_avg"].clamp(0, 1) * dLp * self.C_p0
        self.E_tot = self.E_tot + dE_true
        act_f = p["a_act"] * (1 - torch.exp(-self.E_tot / p["E_act"]))
        w_wet = p["w_wet"]
        self.LLI_act = -(1 - w_wet) * act_f
        g = 1 + w_wet * act_f
        LLI = self.LLI_cal + self.LLI_cyc + self.LLI_pl + self.LLI_lam + self.LLI_act
        self.C_n = self.C_n0 * (1 - self.LAMn) * g; self.C_p = self.C_p0 * (1 - self.LAMp) * g
        self.nLi = self.nLi0 * g - LLI
        # SEI lithium drives pore clogging (anode overpotential) and electrolyte consumption (dry-out knee)
        sei = (self.LLI_cal + self.LLI_cyc).clamp(min=0)
        self.clog = (1 + p["d_clog"] * sei / SEI_REF).clamp(max=4.0)
        self.E_el = self.E_el + a_cyc * dE
        c_se = p["c_se"]
        x_el = c_se * sei / (FADE_BUDGET * 0.5) + (1 - c_se) * self.E_el / self.L_el
        el = p["a_el"] * (torch.exp(x_el.clamp(max=6)) - 1)
        lam = self.LAMn + self.LAMp
        lam_r = lam
        sei_r = sei + 0.5 * self.LLI_pl
        self.r0f = 1 + p["a_sei0"] * sei_r + el
        self.r1f = 1 + p["a_sei1"] * sei_r + p["a_lam1"] * lam_r + el
        self.r2f = 1 + p["a_lam2"] * lam_r + 0.5 * el
        self.tau2f = 1 + p["a_tau"] * lam_r
        self.tau1f = 1 + p["a_tau1"] * sei_r
        self.Hf = 1 + p["a_H"] * lam
        self.el = el
        self.r_fac = self.r1f
        loss = LLI - LLI_before
        return 1 - (loss / n_cyc_true.clamp(min=1e-9)) / s["Qc_true"].clamp(min=1e-3)


FEAT_KEYS = ["Qd", "Qc", "EE", "Vd_mean", "Vc_mean", "t_cv_frac", "dT_max", "ir30", "relax1", "relax2",
             "c_ch_eff", "c_dis_eff"]
PHYS_KEYS = ["Q_ocv", "T_max_true", "cc_frac", "x_top", "soc_avg", "phin_min", "phin_avg", "phip_max", "dx_ne", "dy_pe"]


# aging-stress constants: rate-ratio floor and Woehler shift (damage per cycle ~ swing^beta, i.e. per unit throughput
# swing^(beta - 1))
RATE_FLOOR = 0.35
SWING_EXP_SHIFT = 1.0
N_WARM = 4                       # warm-up cycles before the first record (periodic relaxation state / window position)


def exact_integrals(c, V, dt, act):
    """Charge / energy integrals of the step record (the current of a step is held over its dt; V at the step end).
    cycle_summary's left-Riemann rule is meant for point-sampled real data and miscounts steps of changing length."""
    ch = (c > 0) & act; dis = (c < 0) & act
    Qc = (c * dt * ch).sum(1); Qd = (-c * dt * dis).sum(1)
    Ec = (c * V * dt * ch).sum(1); Ed = (-c * V * dt * dis).sum(1)
    t_ch = (dt * ch).sum(1); t_dis = (dt * dis).sum(1)
    nan = torch.full_like(Qc, float("nan"))
    okc, okd = Qc > 0.02, Qd > 0.02
    # energy efficiency per cycle = (mean discharge V / mean charge V) x coulombic efficiency (<= 1): a sampled cycle
    # right after an aging step is not exactly closed (Qd > Qc by <1 %), which must not read as EE > 1
    EE = (Ed / Qd.clamp(min=1e-9)) / (Ec / Qc.clamp(min=1e-9)) * (Qd / Qc.clamp(min=1e-9)).clamp(max=1.0)
    return dict(Qc=Qc, Qd=Qd, EE=torch.where(okc & okd, EE, nan),
                Vd_mean=torch.where(okd, Ed / Qd.clamp(min=1e-9), nan), Vc_mean=torch.where(okc, Ec / Qc.clamp(min=1e-9), nan),
                c_ch_eff=torch.where(okc, Qc / t_ch.clamp(min=1e-9), nan), c_dis_eff=torch.where(okd, Qd / t_dis.clamp(min=1e-9), nan))


@torch.no_grad()
def simulate(P, J=320, E_max=20000.0, device="cuda", seed=0, dsoh=0.004, growth=0.06, soh_stop=0.6):
    """Simulate the cells of P (output of battpfn.prior.sampler.sample_batch) for up to J recorded cycles.

    Recorded cycles are spaced adaptively in throughput (about dsoh capacity loss between records, at most growth x E + 1
    EFC); a cell stops at E_max EFC, below soh_stop of its first capacity, or when it can no longer run its protocol.
    Label: full-depth cells -> measured cycle capacity (== Qd feature); partial-depth cells and partial-window cells
    with pw_rpt -> reference performance test over the full window; other partial-window cells -> window capacity (as
    reported by window-cycling datasets). Returns a dict of (B, J) float32 arrays (features, label Q_label, throughput E,
    internal states), Q(v*) curves (B, J, 64) float16 and per-cell flags."""
    cells = Cells(P, device, seed)
    B = cells.B
    keys = FEAT_KEYS + PHYS_KEYS + ["Q_rpt", "Q_label", "LLI", "LAMn", "LAMp", "r_fac", "r0f", "r2f", "E", "LLI_pl", "LLI_sei"]
    out = {k: np.full((B, J), np.nan, np.float32) for k in keys}
    out["Qdis_v"] = np.full((B, J, len(VGRID)), np.nan, np.float16)
    out["Qch_v"] = np.full((B, J, len(VGRID)), np.nan, np.float16)
    p = cells.p
    full = p["dod"] >= 0.999
    pwm = cells.pw > 0
    pw_rpt = p["pw_rpt"] > 0.5
    lab_rpt = (~full) | (pwm & pw_rpt)
    has_rpt = (p["has_rpt"] > 0.5) | lab_rpt
    for _ in range(N_WARM):                      # periodic state (relaxation / window position) before the first record
        s0 = cells.render()
    # a test protocol is one the fresh cell can actually run: it charges and discharges most of the intended swing
    # and the (warmed-up) cycle is closed
    need = torch.where(pwm, 0.3 * cells.pw * s0["Q_ocv"], 0.5 * torch.minimum(p["dod"], s0["Q_ocv"]))
    usable = (s0["Qd_true"] >= need) & (s0["Qc_true"] >= need) & \
             ((s0["Qd_true"] - s0["Qc_true"]).abs() <= 0.03 * s0["Qc_true"].clamp(min=0.05))
    cells.valid_init = cells.valid_init & usable
    alive = cells.valid_init.clone()
    E = torch.zeros(B, device=device, dtype=torch.float64)
    q_first, q_prev, E_prev = None, None, None
    rec_amp = torch.zeros(B, device=device, dtype=torch.float64)
    for j in range(J):
        s = cells.render(record_raw=True)
        r = s["raw"]
        t = torch.cumsum(r["dt"], 1)
        c_meas = r["c"] * (1 + p["eps_I"])[:, None]
        fs = cycle_summary(t, c_meas, r["V"], r["T"], r["act"], cells.Vlo, cells.Vhi)
        fs.update(exact_integrals(c_meas, r["V"], r["dt"], r["act"]))
        q_rpt = cells.rpt() if bool(has_rpt.any()) else torch.full((B,), float("nan"), device=device, dtype=torch.float64)
        obs = (1 + rec_amp)
        m_cyc = obs * (1 + p["sig_Q"] * cells._noise((B,)))
        m_rpt = obs * (1 + p["sig_Q"] * cells._noise((B,)))
        fs["Qd"] = fs["Qd"] * m_cyc
        fs["Qdis_v"] = fs["Qdis_v"] * m_cyc[:, None]
        q_rpt = q_rpt * m_rpt
        q_lab = torch.where(lab_rpt, q_rpt, fs["Qd"])
        if q_first is None:
            q_first = q_lab.clone()
        rel = q_lab / q_first
        alive = alive & torch.isfinite(s["Qd_true"]) & (s["Q_ocv"] > 0.45) & (E <= E_max)
        a = alive.cpu().numpy()

        def put(k, v):
            v = v.float().cpu().numpy(); v[~a] = np.nan; out[k][:, j] = v
        for k in FEAT_KEYS:
            put(k, fs[k])
        for k in PHYS_KEYS:
            put(k, s[k])
        put("Q_rpt", torch.where(has_rpt, q_rpt, torch.full_like(q_rpt, float("nan"))))
        put("Q_label", q_lab); put("E", E)
        for k in ("Qdis_v", "Qch_v"):
            v = fs[k].cpu().numpy().astype(np.float16); v[~a] = np.nan; out[k][:, j] = v
        put("LLI", cells.LLI_cal + cells.LLI_cyc + cells.LLI_pl + cells.LLI_lam + cells.LLI_act)
        put("LLI_pl", cells.LLI_pl); put("LLI_sei", cells.LLI_cal + cells.LLI_cyc)
        put("LAMn", cells.LAMn); put("LAMp", cells.LAMp); put("r_fac", cells.r1f); put("r0f", cells.r0f); put("r2f", cells.r2f)
        alive = alive & (rel > soh_stop)
        if not bool(alive.any()):
            break
        if q_prev is None:
            dE = torch.ones(B, device=device, dtype=torch.float64)
        else:
            rate = ((q_prev - q_lab) / q_first).clamp(min=0) / E_prev.clamp(min=1e-6)
            dE = torch.minimum(growth * E + 1.0, dsoh / rate.clamp(min=1e-9)).clamp(min=0.5)
        q_prev, E_prev = q_lab.clone(), dE.clone()
        cells.age(s, dE, alive)
        E = E + dE
        rec_amp = rec_amp * torch.exp(-dE / p["tau_rec"])
        ev = torch.rand(B, generator=cells.gen, device=device, dtype=torch.float64) < (1 - torch.exp(-p["rate_rec"] * dE))
        rec_amp = rec_amp + torch.where(ev, p["A_rec"] * torch.rand(B, generator=cells.gen, device=device, dtype=torch.float64), torch.zeros_like(rec_amp))
    out["valid_init"] = cells.valid_init.cpu().numpy()
    out["Vc_min"], out["Vc_max"] = cells.Vlo.cpu().numpy(), cells.Vhi.cpu().numpy()
    out["lab_rpt"] = lab_rpt.cpu().numpy()
    out["pl_ref"] = cells.ref["pl_cyc"].cpu().numpy()
    return out
