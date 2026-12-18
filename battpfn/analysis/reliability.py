"""SOH reliability of BattPFN (Fig 6 panel c): observed coverage of the central predictive intervals at the nominal levels
10 %, 20 %, ..., 90 %, for the k = 2 episodes of the evaluation records at one prediction start h.

Episodes: battpfn.summary.estimator.panel_rows of the seed-0 records of manufacturing variation, formation change, current
profile change and temperature change (k grid 0, 1, 2, 4), k = 2 rows at h. Each episode is predicted again with its
recorded references (same model input and decoding as Evaluator.episode, 19 SOH quantile levels 0.05 ... 0.95) and scored
against the irreversible degradation envelope of the measured SOH; the 80 % coverage and the median error equal the record's
env_cov80 and env_pfn_mae (checked). EOL reliability needs no rerun: it comes from the stored eol_lq19 of the records.

    python -m battpfn.analysis.reliability [--h 10]  ->  <records>/analysis/reliability_soh_h10.json
"""
import time

import numpy as np
import pandas as pd
import torch

from ..data.registry import build_registry
from ..evaluation.decode import eol as eol_of, crossing_cdf_grid, soh_quantiles
from ..evaluation.evaluator import Evaluator, load_model, QL
from ..evaluation.usecases import RELATION
from ..features import soh_anchor
from ..model import NL
from ..summary.estimator import panel_rows
from .common import weights, cli, out_path, setup_device, write_json, records_dir, load_record

POOL = ("manufacturing", "formation", "current", "temperature")
K_REL, KS = 2, (0, 1, 2, 4)
NOMINAL = tuple(round(0.1 * i, 1) for i in range(1, 10))


def scored(cells, qi, jh):
    """Scored future points of an episode (as Evaluator.episode) and the envelope label at those points."""
    cy = cells[qi]["cyc"]; lbl, lbl_all = cy["soh"], cy["soh_all"]
    h = float(cy["_hnom"][jh])
    k_idx = np.arange(jh + 1, len(cy["efc"])); k_idx = k_idx[np.isfinite(lbl[k_idx])]
    true_eol = eol_of(cy["efc_all"], lbl_all)
    st, ek = lbl[k_idx], cy["efc"][k_idx]
    inside = (st >= 0.8) & (~np.isfinite(true_eol) | (ek <= true_eol))
    efc_k, st = ek[inside], st[inside]
    ea, la = np.asarray(cy["efc_all"], float), np.asarray(lbl_all, float)
    ok = np.isfinite(ea) & np.isfinite(la); ea, lm = ea[ok], np.minimum.accumulate(la[ok])
    j = np.searchsorted(ea, efc_k, side="right") - 1
    se = np.where(j >= 0, lm[np.clip(j, 0, len(lm) - 1)], st)
    return h, efc_k, st, se


def quantiles(ev, qi, ctx, h, jh, t_eval, alphas=QL, model=None):
    """SOH quantiles at the EFCs t_eval (> h): same model input and decoding as Evaluator.episode (model: e.g. a
    fine-tuned copy; default the evaluator's model)."""
    m = ev.model if model is None else model
    cy = ev.cells[qi]["cyc"]; anchor = soh_anchor(cy["soh"], jh)
    lg = ev.predict_logits(qi, ctx, h, m)
    with torch.no_grad():
        T_obs = ev.bank.T[qi]; seen = np.isfinite(T_obs) & (T_obs <= h)
        tt = torch.as_tensor(np.log(np.maximum(t_eval, h * 1.0001) / h), device=ev.device, dtype=torch.float32)
        Pk = m.cdf(lg[None, :, :].expand(len(t_eval), -1, -1), tt[:, None].expand(-1, NL)).cpu().numpy()
        Pk[:, seen] = 1.0; Pk = np.minimum.accumulate(Pk, axis=1)
        tg, Fg = crossing_cdf_grid(m, lg, h, seen)
        return soh_quantiles(Pk, t_eval, h, anchor, tg, Fg, alphas)


def coverage(Q, y):
    ia = {round(a, 2): i for i, a in enumerate(QL)}
    cov = [float(np.mean((y >= Q[:, ia[round((1 - p) / 2, 2)]]) & (y <= Q[:, ia[round((1 + p) / 2, 2)]]))) for p in NOMINAL]
    return float(np.mean(np.abs(Q[:, ia[0.5]] - y))), cov


def run(records, h_start=10.0, model_name="battpfn_s0", device=None, log=print):
    t0 = time.time()
    model, _ = load_model(weights(model_name), device)
    cells, info, _ = build_registry()
    idx = {r["name"]: r["i"] for r in info}
    ev = Evaluator(model, cells, device=device)
    rows, dmax = [], 0.0
    for uc in POOL:
        df = pd.DataFrame(load_record(records, "battpfn", uc))
        d = panel_rows(df, uc, KS); d = d[(d.k == K_REL) & (d.h.astype(float) == h_start)]
        ev.cur_rel = RELATION[uc]
        for r in d.itertuples():
            qi = idx[r.q]; ev.horizons(qi)                        # sets the nominal starts of the cell
            h, efc_k, st, se = scored(cells, qi, int(r.jh))
            Q = quantiles(ev, qi, [idx[c] for c in r.ctx], h, int(r.jh), efc_k)
            env_mae, env_cov = coverage(Q, se)
            dmax = max(dmax, abs(env_mae - r.env_pfn_mae), abs(env_cov[NOMINAL.index(0.8)] - r.env_cov80))
            rows.append(dict(case=uc, group=r.group, q=r.q, rep=int(r.rep), k=int(r.k), jh=int(r.jh), h=h, npt=int(len(st)),
                             env_mae=env_mae, env_cov=env_cov))
        log(f"{uc}: {len(d)} episodes ({time.time() - t0:.0f} s)")
    assert dmax < 1e-6, ("replay differs from the records", dmax)
    return dict(meta=dict(model=model_name, h=h_start, k=K_REL, nominal=list(NOMINAL), pool=list(POOL), device=ev.device,
                          check_vs_records=dmax), rows=rows)


def main(argv=None):
    ap = cli(__doc__, "reliability_soh_h10.json")
    ap.add_argument("--h", type=float, default=10.0)
    ap.add_argument("--model", default="battpfn_s0")
    a = ap.parse_args(argv)
    dev = setup_device(a)
    print("wrote", write_json(run(records_dir(a.records), a.h, a.model, dev), out_path(a, f"reliability_soh_h{a.h:g}.json")))


if __name__ == "__main__":
    main()
