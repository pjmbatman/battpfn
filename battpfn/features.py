"""Per-cycle summary, identical for virtual and real cycles.

cycle_summary() takes a padded batch of cycles (one row per cycle):
    t   [h]       time since the start of the cycle
    c   [C-rate]  signed current / capacity (charge > 0)
    V   [V], T [degC or K; only differences are used], mask (valid samples), per-row V_min, V_max
and returns scalar descriptors and the Q(v*) curves of the discharge and of the constant-current part of the charge.
"""
import numpy as np
import torch

from .constants import VGRID

EPS_C = 0.01      # |c| below this is treated as rest


def _seg_integral(x, dt, m):
    return (x * dt * m).sum(1)


@torch.no_grad()
def cycle_summary(t, c, V, T, mask, V_min, V_max):
    """All inputs (B,S) float64 tensors on the same device except V_min/V_max (B,). Returns dict of tensors."""
    B, S = V.shape
    dev = V.device
    dVw = V_max - V_min
    dt = torch.zeros_like(t); dt[:, 1:] = (t[:, 1:] - t[:, :-1]).clamp(min=0)
    m = mask.double()
    ch = (c > EPS_C) & mask
    dis = (c < -EPS_C) & mask
    rest = (c.abs() <= EPS_C) & mask
    # left-Riemann currents (current over the interval ending at sample i)
    c_l = torch.zeros_like(c); c_l[:, 1:] = c[:, :-1]
    ch_l = torch.zeros_like(ch); ch_l[:, 1:] = ch[:, :-1]
    dis_l = torch.zeros_like(dis); dis_l[:, 1:] = dis[:, :-1]
    Qc = _seg_integral(c_l, dt, ch_l.double() * m)
    Qd = _seg_integral(-c_l, dt, dis_l.double() * m)
    Ec = _seg_integral(c_l * V, dt, ch_l.double() * m)
    Ed = _seg_integral(-c_l * V, dt, dis_l.double() * m)
    t_ch = (dt * ch_l * m).sum(1); t_dis = (dt * dis_l * m).sum(1)
    out = {"Qd": Qd, "Qc": Qc}
    out["EE"] = Ed / Ec.clamp(min=1e-9)
    out["Vd_mean"] = Ed / Qd.clamp(min=1e-9)
    out["Vc_mean"] = Ec / Qc.clamp(min=1e-9)
    out["c_ch_eff"] = Qc / t_ch.clamp(min=1e-9)
    out["c_dis_eff"] = Qd / t_dis.clamp(min=1e-9)
    # CV fraction: charge time spent within 10 mV of the max charge voltage
    vmax_ch = torch.where(ch, V, torch.full_like(V, -9)).max(1).values
    cv = ch_l & (V >= vmax_ch[:, None] - 0.01) & mask
    out["t_cv_frac"] = (dt * cv).sum(1) / t_ch.clamp(min=1e-9)
    Tm = torch.where(mask, T, torch.full_like(T, float("nan")))
    T_first = Tm[:, 0]
    out["dT_max"] = torch.where(mask, T, torch.full_like(T, -1e9)).max(1).values - T_first
    out["T_mean_rel"] = (torch.nan_to_num(Tm) * dt * m).sum(1) / (dt * m).sum(1).clamp(min=1e-9) - T_first
    # index helpers
    idx = torch.arange(S, device=dev)[None, :].expand(B, -1)
    big = S + 10
    first_dis = torch.where(dis, idx, torch.full_like(idx, big)).min(1).values
    last_dis = torch.where(dis, idx, torch.full_like(idx, -1)).max(1).values
    last_ch = torch.where(ch & (idx < first_dis[:, None]), idx, torch.full_like(idx, -1)).max(1).values
    has_dis = first_dis < big
    gi = lambda X, i: X.gather(1, i.clamp(0, S - 1)[:, None])[:, 0]
    nan = torch.full((B,), float("nan"), device=dev, dtype=V.dtype)
    last_ch_all = torch.where(ch, idx, torch.full_like(idx, -1)).max(1).values

    def rest_run_end(k):
        """last index of the rest run that starts right after index k (bounded by the next non-rest sample), or -1.
        Order-agnostic: works whether the record starts with the charge or with the discharge."""
        nxt = torch.where(mask & ~rest & (idx > k[:, None]), idx, torch.full_like(idx, big)).min(1).values
        run = rest & (idx > k[:, None]) & (idx < nxt[:, None])
        return torch.where(run & (k[:, None] >= 0), idx, torch.full_like(idx, -1)).max(1).values

    # relaxation after charge / after discharge: V at the end of the rest that directly follows the last charge /
    # discharge sample, minus V at that sample
    last_r1 = rest_run_end(last_ch_all)
    out["relax1"] = torch.where(last_r1 >= 0, (gi(V, last_r1) - gi(V, last_ch_all)) / dVw, nan)
    last_r2 = rest_run_end(last_dis)
    out["relax2"] = torch.where(last_r2 >= 0, (gi(V, last_r2) - gi(V, last_dis)) / dVw, nan)
    # IR proxy: drop from the last valid pre-discharge sample to the discharge voltage 30 s later, per discharge C-rate.
    # (masked search: the discharge-time array is not sorted, so no searchsorted)
    i0 = torch.where(mask & (idx < first_dis[:, None]), idx, torch.full_like(idx, -1)).max(1).values
    t0 = gi(t, i0); V0 = gi(V, i0)
    t30 = t0 + 30 / 3600
    j = torch.where(dis & (t >= t30[:, None]), idx, torch.full_like(idx, big)).min(1).values
    jp = torch.where(mask & (idx < j[:, None]), idx, torch.full_like(idx, -1)).max(1).values
    ta, tb = gi(t, jp), gi(t, j); Va, Vb = gi(V, jp), gi(V, j)
    f = ((t30 - ta) / (tb - ta).clamp(min=1e-12)).clamp(0, 1)
    V30 = Va + f * (Vb - Va)
    c_d = (-gi(c, j)).clamp(min=1e-3)
    ok30 = has_dis & (i0 >= 0) & (j < S) & (jp >= 0)
    out["ir30"] = torch.where(ok30, (V0 - V30) / (c_d * dVw), nan)
    # Q(v*) curves
    vstar = (V - V_min[:, None]) / dVw[:, None]
    vg = torch.as_tensor(VGRID, device=dev, dtype=V.dtype)[None, :].expand(B, -1)
    qd = torch.cumsum(-c_l * dt * dis_l * m, 1)
    qd = qd - gi(qd, i0)[:, None]
    out["Qdis_v"] = _q_of_v(vstar, qd, dis & mask, vg, decreasing=True)
    cc = ch & mask & ~cv
    first_ch = torch.where(ch, idx, torch.full_like(idx, big)).min(1).values
    qc = torch.cumsum(c_l * dt * ch_l * m, 1)
    qc = qc - gi(qc, (first_ch - 1).clamp(min=0))[:, None]
    out["Qch_v"] = _q_of_v(vstar, qc, cc, vg, decreasing=False)
    return out


def _q_of_v(vstar, q, act, vg, decreasing):
    big = 1e9
    if decreasing:
        x = -torch.where(act, vstar, torch.full_like(vstar, big)).cummin(1).values
        tq = -vg
    else:
        x = torch.where(act, vstar, torch.full_like(vstar, -big)).cummax(1).values
        tq = vg
    q = torch.where(act, q, torch.full_like(q, float("nan")))
    q = _ffill(q)
    x = x.contiguous(); tq = tq.contiguous()
    idx = torch.searchsorted(x, tq).clamp(1, x.shape[1] - 1)
    x0, x1 = x.gather(1, idx - 1), x.gather(1, idx)
    q0, q1 = q.gather(1, idx - 1), q.gather(1, idx)
    q0 = torch.where(torch.isnan(q0), q1, q0)
    f = ((tq - x0) / (x1 - x0).clamp(min=1e-12)).clamp(0, 1)
    out = q0 + f * (q1 - q0)
    has = act.any(1, keepdim=True)
    first = x.gather(1, act.double().argmax(1, keepdim=True))
    last = x.max(1, keepdim=True).values
    out = torch.where(tq <= first, torch.zeros_like(out), out)
    out = torch.where((tq > last) | ~has, torch.full_like(out, float("nan")), out)
    return out


def _ffill(q):
    """forward-fill NaNs along dim 1 (leading NaNs become 0)."""
    B, S = q.shape
    idx = torch.arange(S, device=q.device)[None, :].expand(B, -1)
    valid = ~torch.isnan(q)
    last = torch.where(valid, idx, torch.zeros_like(idx)).cummax(1).values
    out = q.gather(1, last)
    return torch.nan_to_num(out, nan=0.0)


def soh_anchor(soh, j_h):
    """Robust current SOH at the prediction start: median of the last 3 finite observed values."""
    s = soh[: j_h + 1]
    s = s[np.isfinite(s)]
    return float(np.median(s[-3:])) if len(s) else np.nan
