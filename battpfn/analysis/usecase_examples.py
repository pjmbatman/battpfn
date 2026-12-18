"""Example predictions of Fig 4 (lifetime assessment within a cell design): one query cell per use case, predicted from
the prediction start h without and with one reference cell, on a dense EFC grid.

The examples are fixed (EXAMPLES: query cell, reference cell). The episode is the query's accepted prediction start h
(default 10 EFC); k = 0 and k = 1 are run with Evaluator.episode (the scores of the evaluation records) and again on a
dense EFC grid for the predicted SOH bands (same model input, same anchor). The dense median at the scored points is
checked against the episode's SOH MAE.

    python -m battpfn.analysis.usecase_examples [--h 10] [--model battpfn_s0]  ->  <records>/analysis/usecase_examples_h10.json
"""
import time

import numpy as np
import torch

from ..data.registry import build_registry
from ..evaluation.decode import eol as eol_of, crossing_cdf_grid, soh_quantiles
from ..evaluation.evaluator import Evaluator, load_model
from ..evaluation.usecases import RELATION
from ..features import soh_anchor
from ..model import NL
from .common import weights, cli, out_path, setup_device, write_json

# use case -> (query cell, reference cell) at h = 10 EFC
EXAMPLES = {
    "manufacturing": ("Tongji2_CY25-05_1--16", "Tongji2_CY25-05_1--8"),
    "formation": ("MICH_MCForm31_pouch_NMC_45C_0-100_1-1C_a", "MICH_BLForm1_pouch_NMC_45C_0-100_1-1C_a"),
    "current": ("Tongji3_CY25-05_4--3", "Tongji3_CY25-05_1--1"),
    "temperature": ("Tongji2_CY45-05_1--28", "Tongji2_CY35-05_1--4"),
}
NGRID = 220
METRICS = ("h", "anchor", "npt", "pfn_mae", "env_pfn_mae", "cov80", "env_cov80", "width80", "bias", "env_bias", "eol_pred",
           "eol_ape", "eol_cov80", "crps_soh", "env_crps_soh")


def thin(x, y, n=260):
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y); x, y = x[ok], y[ok]
    if len(x) > n:
        i = np.unique(np.linspace(0, len(x) - 1, n).round().astype(int)); x, y = x[i], y[i]
    return [round(float(v), 3) for v in x], [round(float(v), 5) for v in y]


def dense(ev, qi, ctx, h, jh, grid):
    """SOH quantiles (10/50/90 %) on the EFC grid and the EOL quantiles; same decoding as Evaluator.episode."""
    model, bank, dev = ev.model, ev.bank, ev.device
    cy = ev.cells[qi]["cyc"]; anchor = soh_anchor(cy["soh"], jh)
    lg = ev.predict_logits(qi, ctx, h)
    with torch.no_grad():
        T_obs = bank.T[qi]; seen = np.isfinite(T_obs) & (T_obs <= h)
        tt = torch.as_tensor(np.log(np.maximum(grid, h * 1.0001) / h), device=dev, dtype=torch.float32)
        Pk = model.cdf(lg[None, :, :].expand(len(grid), -1, -1), tt[:, None].expand(-1, NL)).cpu().numpy()
        Pk[:, seen] = 1.0; Pk = np.minimum.accumulate(Pk, axis=1)
        tg, Fg = crossing_cdf_grid(model, lg, h, seen)
        Q = soh_quantiles(Pk, grid, h, anchor, tg, Fg, (0.1, 0.5, 0.9))
        qy = model.quantiles(lg[-1:], (0.1, 0.5, 0.9))[0].cpu().numpy()
    T80 = (h * np.exp(qy)).tolist() if not seen[-1] else [float(T_obs[-1])] * 3
    return Q, T80, anchor


def run(model_name="battpfn_s0", h_start=10.0, device=None, log=print):
    t0 = time.time(); torch.manual_seed(0)
    model, _ = load_model(weights(model_name), device)
    cells, info, _ = build_registry()
    idx = {r["name"]: r["i"] for r in info}
    ev = Evaluator(model, cells, device=device)
    out = dict(meta=dict(model=model_name, h=h_start, device=ev.device, grid_points=NGRID))
    for uc, (qn, rn) in EXAMPLES.items():
        qi, ci = idx[qn], idx[rn]
        cy = cells[qi]["cyc"]
        byh = {cy["_hnom"][j]: j for j in ev.horizons(qi)}
        jh = byh[h_start]
        ev.cur_rel = RELATION[uc]
        r0, rk = ev.episode(qi, [], jh), ev.episode(qi, [ci], jh)
        true_eol = eol_of(cy["efc_all"], cy["soh_all"])
        tend = 2.2 * max(true_eol if np.isfinite(true_eol) else 0.0, float(np.nanmax(cy["efc_all"])))
        grid = np.unique(np.r_[np.geomspace(h_start * 1.0005, tend, NGRID), cy["efc"][jh + 1:]]); grid = grid[grid > h_start]
        k_idx = np.arange(jh + 1, len(cy["efc"])); k_idx = k_idx[np.isfinite(cy["soh"][k_idx])]
        st, ek = cy["soh"][k_idx], cy["efc"][k_idx]
        inside = (st >= 0.8) & (~np.isfinite(true_eol) | (ek <= true_eol)); st, ek = st[inside], ek[inside]
        pr, chk = {}, {}
        for tag, cx, r_ in (("k0", [], r0), ("kK", [ci], rk)):
            Q, T80, anchor = dense(ev, qi, cx, h_start, jh, grid)
            pos = np.searchsorted(grid, ek)
            chk[tag] = abs(float(np.mean(np.abs(Q[pos, 1] - st))) - r_["pfn_mae"])
            pr[tag] = dict(t=[round(float(v), 3) for v in grid], q10=[round(float(v), 5) for v in Q[:, 0]],
                           q50=[round(float(v), 5) for v in Q[:, 1]], q90=[round(float(v), 5) for v in Q[:, 2]],
                           T80=[round(float(v), 2) for v in T80], anchor=round(float(anchor), 5))
        ex, ey = thin(cy["efc_all"], cy["soh_all"], 400)
        rc = cells[ci]["cyc"]; x2, y2 = thin(rc["efc_all"], rc["soh_all"], 300); e2 = eol_of(rc["efc_all"], rc["soh_all"])
        out[uc] = dict(episode=dict(use_case=uc, q=qn, ctx=[rn], k=1, rel=RELATION[uc], jh=int(jh), h=h_start,
                                    true_eol=None if not np.isfinite(true_eol) else round(float(true_eol), 2)),
                       k0_metrics={k: r0.get(k) for k in METRICS}, kK_metrics={k: rk.get(k) for k in METRICS},
                       query=dict(efc=ex, soh=ey, eol=None if not np.isfinite(true_eol) else round(float(true_eol), 2)),
                       refs={rn: dict(efc=x2, soh=y2, eol=None if not np.isfinite(e2) else round(float(e2), 2))},
                       k0=pr["k0"], kK=pr["kK"], check=dict(dense_vs_episode_mae=chk))
        log(f"{uc}: {qn} | {rn}  env SOH CRPS k0 {r0['env_crps_soh']:.4f} -> k1 {rk['env_crps_soh']:.4f}  "
            f"dense check {max(chk.values()):.1e} ({time.time() - t0:.0f} s)")
    return out


def main(argv=None):
    ap = cli(__doc__, "usecase_examples_h10.json")
    ap.add_argument("--h", type=float, default=10.0)
    ap.add_argument("--model", default="battpfn_s0")
    a = ap.parse_args(argv)
    dev = setup_device(a)
    print("wrote", write_json(run(a.model, a.h, dev), out_path(a, f"usecase_examples_h{a.h:g}.json")))


if __name__ == "__main__":
    main()
