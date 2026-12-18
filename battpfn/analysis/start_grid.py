"""Example of Fig 6 panel a (uncertainty and information): one manufacturing-variation query cell predicted from every
prediction start h (10, 20, 50, 100 EFC) with k = 0, 1, 2, 4, 8 reference cells.

References: cells of the query's design with an identical protocol and a record past 100 EFC; the cells that reach the
end of life (SOH 0.80) in their record first, then the others, each in numpy default_rng(0) order of the sorted names; column
k takes the first k (nested in k). The k = 0 episodes are the evaluation records of the query (checked). For every episode:
the Evaluator.episode scores, the predicted SOH quantiles (10/50/90 %) on a dense EFC grid, and the predictive distribution
of the end of life (EOL, crossing of SOH 0.80): quantiles and a smoothed density (derivative of a monotone PCHIP
interpolant of the EOL CDF through the bin borders of the output distribution, Gaussian smoothing of sd 0.03 in log EFC).

    python -m battpfn.analysis.start_grid  ->  <records>/analysis/start_grid.json
"""
import time

import numpy as np
import torch
from scipy.interpolate import PchipInterpolator

from ..data.registry import build_registry, proto_diff
from ..evaluation.decode import eol as eol_of, crossing_cdf_grid, soh_quantiles
from ..evaluation.evaluator import Evaluator, load_model
from ..evaluation.usecases import RELATION
from ..features import soh_anchor
from ..model import NL
from .common import weights, cli, out_path, setup_device, write_json, records_dir, load_record

QUERY = "MICH_MCForm27_pouch_NMC_25C_0-100_1-1C_g"
USE_CASE = "manufacturing"
KS = (0, 1, 2, 4, 8)
SEED = 0
NT, NDENS, SMOOTH = 320, 600, 0.03


def down(e, s, n=320):
    e, s = np.asarray(e, float), np.asarray(s, float)
    idx = np.where(np.isfinite(s) & np.isfinite(e))[0]
    if len(idx) > n:
        idx = np.array(sorted(set(idx[np.linspace(0, len(idx) - 1, n).round().astype(int)])))
    return [round(float(x), 2) for x in e[idx]], [round(float(x), 5) for x in s[idx]]


def dense(ev, qi, ctx, jh, tmax):
    """Predicted SOH quantiles on a dense EFC grid and the EOL predictive distribution."""
    model, bank, dev = ev.model, ev.bank, ev.device
    cy = ev.cells[qi]["cyc"]; h = float(cy["_hnom"][jh]); anchor = soh_anchor(cy["soh"], jh)
    lg = ev.predict_logits(qi, ctx, h)
    T_obs = bank.T[qi]; seen = np.isfinite(T_obs) & (T_obs <= h)
    t = np.linspace(h, tmax, NT); t[0] = h * 1.0001
    with torch.no_grad():
        tt = torch.as_tensor(np.log(t / h), device=dev, dtype=torch.float32)
        Pk = model.cdf(lg[None].expand(len(t), -1, -1), tt[:, None].expand(-1, NL)).cpu().numpy()
        Pk[:, seen] = 1.0; Pk = np.minimum.accumulate(Pk, axis=1)
        tg, Fg = crossing_cdf_grid(model, lg, h, seen)
        Q = soh_quantiles(Pk, t, h, anchor, tg, Fg, (0.1, 0.5, 0.9))
        qy = model.quantiles(lg[-1:], (0.1, 0.5, 0.9))[0].cpu().numpy()
        bt = h * np.exp(model.borders.cpu().numpy().astype(float))
        te = np.unique(np.concatenate([bt[bt < tmax * 1.5], np.linspace(h * 1.0001, tmax * 1.5, 900)]))
        ye = torch.as_tensor(np.log(np.maximum(te, h * 1.0001) / h), device=dev, dtype=torch.float32)
        Fe = model.cdf(lg[None].expand(len(te), -1, -1), ye[:, None].expand(-1, NL)).cpu().numpy()
    Fe[:, seen] = 1.0; Fe = np.minimum.accumulate(Fe, axis=1); F80 = np.maximum.accumulate(Fe[:, -1])
    kn = np.unique(np.concatenate([[h * 1.0001], bt[(bt > h) & (bt < tmax * 1.5)]]))
    P = PchipInterpolator(kn, np.maximum.accumulate(np.interp(kn, te, F80)), extrapolate=False)
    u = np.linspace(np.log(kn[0]), np.log(kn[-1]), 3000); du = u[1] - u[0]
    fu = np.nan_to_num(P(np.exp(u), 1), nan=0.0).clip(min=0) * np.exp(u)
    kx = np.arange(-int(4 * SMOOTH / du), int(4 * SMOOTH / du) + 1) * du; ker = np.exp(-0.5 * (kx / SMOOTH) ** 2); ker /= ker.sum()
    fu = np.convolve(fu, ker, mode="same")
    td = np.linspace(h, tmax, NDENS); dd = np.interp(np.log(np.maximum(td, kn[0])), u, fu, left=0, right=0) / td
    T80q = h * np.exp(qy)
    return dict(h=h, anchor=float(anchor), t=[round(float(x), 2) for x in t],
                q10=[round(float(x), 5) for x in Q[:, 0]], q50=[round(float(x), 5) for x in Q[:, 1]],
                q90=[round(float(x), 5) for x in Q[:, 2]],
                eol=dict(q10=float(T80q[0]), q50=float(T80q[1]), q90=float(T80q[2]), t=[round(float(x), 2) for x in td],
                         dens=[float(f"{x:.4e}") for x in dd], p_beyond=float(1 - np.interp(tmax, te, F80))))


def run(records, model_name="battpfn_s0", device=None, log=print):
    t0 = time.time()
    model, _ = load_model(weights(model_name), device)
    cells, info, _ = build_registry()
    ev = Evaluator(model, cells, device=device); ev.cur_rel = RELATION[USE_CASE]
    name2i = {r["name"]: r["i"] for r in info}
    qi = name2i[QUERY]; g = info[qi]["group"]; cy = cells[qi]["cyc"]
    eolof = lambda i: eol_of(cells[i]["cyc"]["efc_all"], cells[i]["cyc"]["soh_all"])
    last = lambda i: float(np.nanmax(cells[i]["cyc"]["efc_all"]))
    same = [r for r in info if r["group"] == g and r["i"] != qi and proto_diff(info[qi]["proto"], r["proto"]) == [] and last(r["i"]) > 100]
    pool = sorted(r["name"] for r in same if np.isfinite(eolof(r["i"])))
    order = [pool[i] for i in np.random.default_rng(SEED).permutation(len(pool))]
    if len(pool) < max(KS):
        rest = sorted(r["name"] for r in same if not np.isfinite(eolof(r["i"])))
        order += [rest[i] for i in np.random.default_rng(SEED).permutation(len(rest))]
    refs = [name2i[n] for n in order[:max(KS)]]
    rec = [r for r in load_record(records, "battpfn", USE_CASE) if r["q"] == QUERY and r["k"] == 0]
    stored = {int(r["jh"]): r for r in rec}
    jhs = list(ev.horizons(qi))
    tmax = 1.6 * max([last(c) for c in refs] + [last(qi)])
    eps = []
    for k in KS:
        for jh in jhs:
            ctx = refs[:k]
            m = ev.episode(qi, ctx, jh)
            if k == 0:                                     # the evaluation record of the query is reproduced
                st = stored[int(jh)]
                for c in ("pfn_mae", "cov80", "width80", "env_pfn_mae", "env_cov80"):
                    assert abs(st[c] - m[c]) < 1e-6, ("k = 0 record not reproduced", jh, c, st[c], m[c])
            d = dense(ev, qi, ctx, jh, tmax)
            eps.append(dict(k=k, jh=int(jh), ctx=[info[c]["name"] for c in ctx],
                            metrics={c: m.get(c) for c in ("pfn_mae", "env_pfn_mae", "cov80", "env_cov80", "width80", "bias",
                                                             "env_bias", "eol_ape", "eol_cov80", "npt", "env_crps_soh")}, **d))
            log(f"k {k} h {d['h']:g}: env MAE {m['env_pfn_mae']:.4f} EOL q50 {d['eol']['q50']:.0f} ({time.time() - t0:.0f} s)")
    q_e, q_s = down(cy["efc_all"], cy["soh_all"])
    E = eolof(qi)
    return dict(meta=dict(model=model_name, use_case=USE_CASE, ks=list(KS), ref_seed=SEED, tmax=tmax, device=ev.device,
                          h_rows=[float(cy["_hnom"][j]) for j in jhs]),
                design=dict(group=g, n_cells=sum(r["group"] == g for r in info), lab=info[qi]["lab"], design=info[qi]["design"],
                            family=info[qi]["family"]),
                query=dict(name=QUERY, dataset=info[qi]["dataset"], efc=q_e, soh=q_s, eol=float(E)),
                refs=[dict(name=info[c]["name"], **dict(zip(("efc", "soh"), down(cells[c]["cyc"]["efc_all"], cells[c]["cyc"]["soh_all"], 200))),
                           eol=float(eolof(c)) if np.isfinite(eolof(c)) else None) for c in refs],
                episodes=eps)


def main(argv=None):
    ap = cli(__doc__, "start_grid.json")
    ap.add_argument("--model", default="battpfn_s0")
    a = ap.parse_args(argv)
    dev = setup_device(a)
    print("wrote", write_json(run(records_dir(a.records), a.model, dev), out_path(a, "start_grid.json")))


if __name__ == "__main__":
    main()
