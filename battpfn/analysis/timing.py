"""Time to a prediction for one new query cell (Fig 8 d): BattPFN with k reference cells in context against the real-data
foundation model fine-tuned on the same k reference cells (lr 3e-4, 100 steps, batch 32) and then run once.

Protocol: one GPU used by nothing else, batch 1, bf16 autocast, time.perf_counter around torch.cuda.synchronize, model
loading not timed. A prediction = the SOH quantiles (10/50/90 %) on 200 future EFC points and the EOL quantiles. Queries:
the 65 query cells of the bundled timing file (5 warm-up queries, not counted, then 60 timed), each at h = 100 EFC with 16
reference cells of manufacturing variation, current or temperature change, or of the same material (drawn at random once);
the first k of a query's reference cells are used, for both models. Times depend on the hardware; the bundled file is
the run of the paper (one NVIDIA B200).

    python -m battpfn.analysis.timing [--ks 1 2 4]  ->  <records>/analysis/timing.json
"""
import collections, time

import numpy as np
import torch

from ..data.registry import build_registry
from ..evaluation.evaluator import Evaluator, load_model, finetune
from ..evaluation.run import FT_SETTING
from .common import weights, cli, out_path, setup_device, write_json, records_dir
from .reliability import quantiles

NQ, WARM = 60, 5


def stats(v):
    v = np.asarray(v, float)
    return dict(n=int(len(v)), median=float(np.median(v)), q25=float(np.percentile(v, 25)), q75=float(np.percentile(v, 75)),
                mean=float(v.mean()), min=float(v.min()), max=float(v.max()))


def predict(ev, qi, ctx, jh, model):
    """Full prediction: SOH quantiles on 200 future EFC points and the EOL quantiles."""
    h = float(ev.cells[qi]["cyc"]["_hnom"][jh]); g = np.geomspace(h * 1.01, h * 40, 200)
    quantiles(ev, qi, ctx, h, jh, g, (0.1, 0.5, 0.9), model=model)
    with torch.no_grad():
        model.quantiles(ev.predict_logits(qi, ctx, h, model)[-1:], (0.1, 0.5, 0.9))


def timed(fn):
    torch.cuda.synchronize(); t0 = time.perf_counter(); fn(); torch.cuda.synchronize()
    return time.perf_counter() - t0


def bundled_queries(records):
    """Timed queries of the paper's run: [{q, jh, ctx (16 reference cells), relation}] from <records>/analysis/timing.json."""
    import json
    return json.load(open(records_dir(records) / "analysis" / "timing.json"))["meta"]["queries"]


def run(records, ks=(1, 2, 4), device="cuda", nq=NQ, log=print):
    cells, info, _ = build_registry()
    byname = {r["name"]: r for r in info}
    Q = [dict(q=x["q"], qi=byname[x["q"]]["i"], lab=byname[x["q"]]["lab"], jh=int(x["jh"]), rel=int(x["relation"]),
              ctx=[byname[c]["i"] for c in x["ctx"]], ctx_names=list(x["ctx"])) for x in bundled_queries(records)[:nq + WARM]]
    model, _ = load_model(weights("battpfn_s0"), device)
    ev = Evaluator(model, cells, device=device)
    for x in Q: ev.horizons(x["qi"])
    T = collections.defaultdict(list)
    for k in ks:
        for i, x in enumerate(Q):
            ctx = x["ctx"][:k]; ev.cur_rel = x["rel"]
            h = float(cells[x["qi"]]["cyc"]["_hnom"][x["jh"]])
            f = timed(lambda: ev.predict_logits(x["qi"], ctx, h))
            p = timed(lambda: predict(ev, x["qi"], ctx, x["jh"], model))
            if i >= WARM: T[f"battpfn_forward_k{k}"].append(f); T[f"battpfn_predict_k{k}"].append(p)
        log(f"BattPFN k = {k}: prediction median {1e3 * np.median(T[f'battpfn_predict_k{k}']):.2f} ms")
    fm = {}
    for k in ks:
        for i, x in enumerate(Q):
            if x["lab"] not in fm:
                m0, cfg = load_model(weights(f"foundation_model/{x['lab']}"), device)
                fm[x["lab"]] = Evaluator(m0, cells, mode="sup", ft=dict(FT_SETTING), device=device,
                                         q_strict_ft=bool((cfg.get("sampler") or {}).get("q_strict", False)))
            e = fm[x["lab"]]; e.horizons(x["qi"]); e.cur_rel = 0
            box = {}
            def ft():
                box["m"] = finetune(e.model, e.smp_ft, [int(c) for c in x["ctx"][:k]], np.random.default_rng([i, k]),
                                    FT_SETTING["lr"], FT_SETTING["steps"], FT_SETTING["batch"], device)
            t_ft = timed(ft)
            t_pr = timed(lambda: predict(e, x["qi"], [], x["jh"], box["m"]))
            if i >= WARM: T[f"foundation_model_total_k{k}"].append(t_ft + t_pr); T[f"foundation_model_ft_k{k}"].append(t_ft)
        log(f"foundation model k = {k}: fine-tuning + prediction median {np.median(T[f'foundation_model_total_k{k}']):.3f} s")
    return dict(meta=dict(gpu=torch.cuda.get_device_name(0), torch=torch.__version__, threads=torch.get_num_threads(),
                          n_queries=len(Q) - WARM, warmup=WARM, ks=list(ks),
                          queries=[dict(q=x["q"], jh=int(x["jh"]), ctx=x["ctx_names"], relation=x["rel"]) for x in Q]),
                times_s={k: stats(v) for k, v in T.items()})


def main(argv=None):
    ap = cli(__doc__, "timing.json")
    ap.add_argument("--ks", type=int, nargs="+", default=[1, 2, 4])
    ap.add_argument("--nq", type=int, default=NQ, help="timed query cells")
    a = ap.parse_args(argv)
    dev = setup_device(a)
    print("wrote", write_json(run(records_dir(a.records), tuple(a.ks), dev, a.nq), out_path(a, "timing.json")))


if __name__ == "__main__":
    main()
