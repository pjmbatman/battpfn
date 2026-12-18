"""Examples of Fig 8 panel a (in-context inference versus fine-tuning): two episodes with one reference cell at the
prediction start h = 10 EFC, predicted by BattPFN (reference in context) and by the real-data foundation model fine-tuned
on the same reference cell (fixed setting: lr 3e-4, 100 steps, batch 32; same random key as in the evaluation, so the
fine-tuned copy is the evaluated one).

For each model: the predicted SOH quantiles on a dense EFC grid (the foundation model is reported by its median only, so
only its median is kept) and a check against the evaluation record of the episode (SOH error, envelope label).

    python -m battpfn.analysis.finetune_examples  ->  <records>/analysis/finetune_examples.json
"""
import time

import numpy as np

from ..data.registry import build_registry
from ..evaluation.decode import eol as eol_of
from ..evaluation.evaluator import Evaluator, load_model
from ..evaluation.run import FT_SETTING
from ..evaluation.usecases import RELATION, _SALT
from .common import weights, cli, out_path, setup_device, write_json, records_dir, load_record
from .prior_example import traj
from .reliability import scored, quantiles, coverage

H = 10.0
EXAMPLES = [  # use case, query cell, reference cell (reference draw 0)
    ("manufacturing", "MICH_MCForm39_pouch_NMC_45C_0-100_1-1C_i", "MICH_MCForm33_pouch_NMC_45C_0-100_1-1C_c"),
    ("current", "CALCE_CS2_34", "CALCE_CS2_36"),
]


def proto_txt(p):
    """Plain protocol line: charge / discharge C-rate stages and ambient temperature."""
    if p is None: return "protocol not recorded"
    if p.get("kind") == "isu":
        return f"charge {p['c_ch_eff']:.2f}C, discharge {p['c_dis_eff']:.2f}C (effective), {p['T']:g} °C"
    st = lambda cs, es: "→".join(f"{c:g}C" for c in cs[:1 + sum(e != 9.0 for e in es)])
    return f"charge {st(p['c_ch'], p['e_ch'])}, discharge {st(p['c_dis_st'], p['e_dis'])}, {p['T']:g} °C"


def run(records, device=None, log=print):
    t0 = time.time()
    cells, info, _ = build_registry()
    idx = {r["name"]: r["i"] for r in info}
    bp, _ = load_model(weights("battpfn_s0"), device)
    ev_b = Evaluator(bp, cells, device=device)
    fm = {}
    out = []
    for uc, qn, rn in EXAMPLES:
        qi, ci = idx[qn], idx[rn]; cy = cells[qi]["cyc"]; lab = info[qi]["lab"]
        jh = {cy["_hnom"][j]: j for j in ev_b.horizons(qi)}[H]
        h, efc_k, st, se = scored(cells, qi, jh)
        last = float(np.nanmax(cy["efc_all"]))
        tmax = 1.5 * max(last, float(np.nanmax(cells[ci]["cyc"]["efc_all"])))
        t_dense = np.unique(np.concatenate([np.linspace(h * 1.001, tmax, 260), efc_k]))
        runs = []
        for method in ("foundation_model", "battpfn"):
            rec = [r for r in load_record(records, method, uc) if r["q"] == qn and r["jh"] == jh and r["k"] == 1 and r["rep"] == 0]
            assert len(rec) == 1 and rec[0]["ctx"] == [rn], (method, uc, qn, len(rec))
            r = rec[0]
            if method == "battpfn":
                ev, model, in_ctx = ev_b, bp, [ci]
            else:
                if lab not in fm:
                    m0, cfg = load_model(weights(f"foundation_model/{lab}"), device)
                    fm[lab] = Evaluator(m0, cells, mode="sup", ft=dict(FT_SETTING), device=device,
                                        q_strict_ft=bool((cfg.get("sampler") or {}).get("q_strict", False)))
                ev = fm[lab]; ev.horizons(qi)
                base = {c: r[c] for c in ("part", "group", "rep", "k", "ctx")}
                model, in_ctx = ev.model_for(base, [ci], _SALT[uc])
            ev.cur_rel = RELATION[uc]
            Qs = quantiles(ev, qi, in_ctx, h, jh, efc_k, model=model)
            env_mae, env_cov = coverage(Qs, se)
            assert abs(env_mae - r["env_pfn_mae"]) < 1e-4, (method, uc, env_mae, r["env_pfn_mae"])
            Qd = quantiles(ev, qi, in_ctx, h, jh, t_dense, (0.1, 0.5, 0.9), model=model)
            point = method == "foundation_model"
            dense = [[round(float(t), 2)] + ([round(float(q[1]), 5)] * 3 if point else [round(float(v), 5) for v in q])
                     for t, q in zip(t_dense, Qd)]
            runs.append(dict(method=method, k=1, rep=0, ctx=[rn], fine_tuned=point, dense=dense, env_mae=env_mae,
                             env_cov80=None if point else env_cov[7]))
            log(f"{uc} {method}: env MAE {env_mae:.4f} (record {r['env_pfn_mae']:.4f}) ({time.time() - t0:.0f} s)")
        E = eol_of(cy["efc_all"], cy["soh_all"])
        out.append(dict(use_case=uc, q=qn, ref=rn, family=info[qi]["family"], lab=lab, h=h, jh=int(jh),
                        eol=None if not np.isfinite(E) else float(E),
                        proto=dict(query=proto_txt(info[qi]["proto"]), ref=proto_txt(info[ci]["proto"])),
                        record=dict(query=traj(cells[qi]), ref=traj(cells[ci])), runs=runs))
    return dict(meta=dict(h=H, fine_tuning=FT_SETTING, device=ev_b.device), examples=out)


def main(argv=None):
    ap = cli(__doc__, "finetune_examples.json")
    a = ap.parse_args(argv)
    dev = setup_device(a)
    print("wrote", write_json(run(records_dir(a.records), dev), out_path(a, "finetune_examples.json")))


if __name__ == "__main__":
    main()
