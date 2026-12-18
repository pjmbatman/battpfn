"""Example of Fig 7 panel b (role of the physics-informed prior): one current-profile-change episode predicted by the
general PFN and by BattPFN without and with four reference cells.

The episode is fixed (query cell, prediction start h = 10 EFC, reference draw and references of the evaluation record).
For each model and k: the predicted SOH quantiles (10/50/90 %) on a dense EFC grid (same model input and decoding as
Evaluator.episode) and the SOH error and 80 % coverage against the envelope label at the scored points (19 quantile levels,
checked against the evaluation record).

    python -m battpfn.analysis.prior_example  ->  <records>/analysis/prior_example.json
"""
import time

import numpy as np

from ..data.registry import build_registry
from ..evaluation.decode import eol as eol_of
from ..evaluation.evaluator import Evaluator, load_model
from ..evaluation.usecases import RELATION
from .common import weights, cli, out_path, setup_device, write_json, records_dir, load_record
from .reliability import scored, quantiles, coverage

USE_CASE, QUERY, H = "current", "MATR_b1c14", 10.0
EPISODES = [dict(k=0, rep=0, ctx=[]), dict(k=4, rep=1, ctx=["MATR_b2c0", "MATR_b4c22", "MATR_b1c27", "MATR_b1c30"])]
MODELS = {"general_pfn": "general_pfn_s0", "battpfn": "battpfn_s0"}


def traj(cell, n=240):
    """Measured SOH (all cycles) thinned to <= n points, with its envelope (running minimum)."""
    x, y = np.asarray(cell["cyc"]["efc_all"], float), np.asarray(cell["cyc"]["soh_all"], float)
    ok = np.isfinite(x) & np.isfinite(y); x, y = x[ok], y[ok]; ye = np.minimum.accumulate(y)
    if len(x) > n:
        idx = np.unique(np.round(np.linspace(0, len(x) - 1, n)).astype(int)); x, y, ye = x[idx], y[idx], ye[idx]
    return [[round(float(a), 2), round(float(b), 5), round(float(c), 5)] for a, b, c in zip(x, y, ye)]


def run(records, device=None, log=print):
    t0 = time.time()
    cells, info, _ = build_registry()
    idx = {r["name"]: r["i"] for r in info}
    qi = idx[QUERY]; cy = cells[qi]["cyc"]
    out, runs = None, []
    for method, wname in MODELS.items():
        model, _ = load_model(weights(wname), device)
        ev = Evaluator(model, cells, device=device); ev.cur_rel = RELATION[USE_CASE]
        jh = {cy["_hnom"][j]: j for j in ev.horizons(qi)}[H]
        h, efc_k, st, se = scored(cells, qi, jh)
        refs = sorted({c for e in EPISODES for c in e["ctx"]}, key=lambda c: idx[c])
        tmax = 1.5 * max([float(np.nanmax(cy["efc_all"]))] + [float(np.nanmax(cells[idx[c]]["cyc"]["efc_all"])) for c in refs])
        t_dense = np.unique(np.concatenate([np.linspace(h * 1.001, tmax, 260), efc_k]))
        rec = {(r["k"], r["rep"]): r for r in load_record(records, method, USE_CASE) if r["q"] == QUERY and r["jh"] == jh}
        for e in EPISODES:
            ctx = [idx[c] for c in e["ctx"]]
            Qd = quantiles(ev, qi, ctx, h, jh, t_dense, (0.1, 0.5, 0.9))
            env_mae, env_cov = coverage(quantiles(ev, qi, ctx, h, jh, efc_k), se)
            r = rec[(e["k"], e["rep"])]
            assert r["ctx"] == e["ctx"] and abs(r["env_pfn_mae"] - env_mae) < 1e-4 and abs(r["env_cov80"] - env_cov[7]) < 1e-9, (method, e)
            runs.append(dict(method=method, k=e["k"], rep=e["rep"], ctx=e["ctx"],
                             dense=[[round(float(t), 2)] + [round(float(v), 5) for v in q] for t, q in zip(t_dense, Qd)],
                             env_mae=env_mae, env_cov80=env_cov[7]))
            log(f"{method} k {e['k']}: env MAE {env_mae:.4f} 80 % coverage {env_cov[7]:.3f} ({time.time() - t0:.0f} s)")
        if out is None:
            E = eol_of(cy["efc_all"], cy["soh_all"])
            out = dict(meta=dict(use_case=USE_CASE, h=h, jh=int(jh), models=MODELS, device=ev.device), q=QUERY,
                       group=info[qi]["group"], lab=info[qi]["lab"], family=info[qi]["family"], h=h, jh=int(jh),
                       eol=None if not np.isfinite(E) else float(E), record=dict(query=traj(cells[qi])))
    out["runs"] = runs
    return out


def main(argv=None):
    ap = cli(__doc__, "prior_example.json")
    a = ap.parse_args(argv)
    dev = setup_device(a)
    print("wrote", write_json(run(records_dir(a.records), dev), out_path(a, "prior_example.json")))


if __name__ == "__main__":
    main()
