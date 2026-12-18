"""Evaluate a checkpoint on the real cells and write an evaluation record {"meta": ..., "rec": [rows]}.

One row = one episode (query cell, use case, reference draw rep, k reference cells, prediction start h) with its scores:
SOH trajectory (pfn_mae, crps_soh, cov80, width80 and env_* against the irreversible degradation envelope) and EOL
(crps_eol, crps_eol_x, eol_ape, eol_cov80, eol_w80 = ln(EOL90 / EOL10), eol_lerr, censoring-aware fields).
"""
import json, os, time
import torch

from ..data.registry import build_registry
from .evaluator import Evaluator, load_model, H_SET, default_device
from . import usecases as U

FT_SETTING = dict(lr=3e-4, steps=100, batch=32)          # fixed fine-tuning setting of the real-data foundation model


def evaluate(ckpt, out_path, use_cases=("manufacturing",), mode="icl", ft=None, k_grid=U.K_GRID, ks=None,
             labs=None, groups=None, queries=None, shard=None, method=None, h_set=H_SET, h_keep=None, ft_seed=0,
             real_dir=None, device=None, log=print, registry=None):
    """Evaluate ckpt on the given use cases and write out_path. ks filters the k of the emitted rows (k_grid defines the
    nested draws of the random-draw use cases); labs / groups / queries filter the query cells; shard = (i, n);
    h_keep = the prediction starts evaluated (default all of h_set); ft_seed = fine-tuning seed of mode 'sup'.
    registry = build_registry() output to reuse across calls."""
    t0 = time.time()
    device = device or default_device()
    torch.manual_seed(0)
    model, cfg = load_model(ckpt, device)
    if mode == "sup":
        ft = dict(FT_SETTING, **(ft or {}))
    q_strict_ft = bool((cfg.get("sampler") or {}).get("q_strict", False))
    cells, info, excluded = registry or build_registry(real_dir)
    want = U.make_want(labs, groups, queries, ks, shard)
    log(f"checkpoint {os.path.basename(str(ckpt))} mode={mode} ft={ft} cells={len(cells)} use cases={list(use_cases)} "
        f"labs={labs} groups={groups} ks={ks} shard={shard}")
    ev = Evaluator(model, cells, mode=mode, ft=ft, want=want, q_strict_ft=q_strict_ft, h_set=h_set, h_keep=h_keep,
                   ft_seed=ft_seed, device=device)
    rec = []
    if "manufacturing" in use_cases: rec += U.run_manufacturing(ev, info, log, k_grid)
    cond = tuple(c for c in ("current", "temperature") if c in use_cases)
    if cond: rec += U.run_condition(ev, info, log, which=cond)
    cond = tuple(c for c in ("current", "temperature") if f"{c}_random" in use_cases)
    if cond: rec += U.run_condition_random(ev, info, log, k_grid, which=cond)
    if "formation" in use_cases: rec += U.run_formation(ev, info, log, k_grid)
    meta = dict(checkpoint=os.path.basename(str(ckpt)), method=method or os.path.basename(str(ckpt)).rsplit(".", 1)[0],
                mode=mode, ft=ft, ft_seed=ft_seed if mode == "sup" else None, use_cases=list(use_cases),
                h_set=list(h_set), h_keep=None if h_keep is None else list(h_keep), k_grid=list(k_grid),
                filters=dict(labs=labs, groups=groups, queries=queries, ks=ks, shard=shard),
                n_ft=ev.n_ft, t_ft=ev.t_ft, n_cells=len(cells), excluded=excluded,
                groups={r["group"]: dict(lab=r["lab"], family=r["family"]) for r in info})
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    json.dump(dict(meta=meta, rec=rec), open(out_path, "w"), default=float)
    log(f"saved {len(rec)} rows to {out_path} in {time.time() - t0:.0f}s (fine-tuned copies {ev.n_ft}, {ev.t_ft:.0f}s)")
    return rec


def dedupe(rec):
    """k = 0 rows: one per (use case, query, prediction start), the lowest rep; k > 0: unique keys."""
    best = {}
    for r in rec:
        key = (r["part"], r["qi"], r["jh"]) if r["k"] == 0 else (r["part"], r["qi"], r["rep"], r["k"], r["jh"])
        if key not in best or r["rep"] < best[key]["rep"]:
            best[key] = r
    return list(best.values())


def merge(out_path, inputs, method=None, log=print):
    """Merge shard / fold records (k = 0 rows deduplicated) into one record."""
    rec, metas = [], []
    for p in inputs:
        J = json.load(open(p)); rec += J["rec"]; metas.append(J["meta"])
    n0 = len(rec); rec = dedupe(rec)
    rec.sort(key=lambda r: (r["part"], r["group"], r["q"], r["k"], r["rep"], r["jh"]))
    m0 = metas[0]
    meta = {k: v for k, v in m0.items() if k not in ("filters", "n_ft", "t_ft", "checkpoint", "checkpoints", "inputs")}
    ck = lambda m: m["checkpoints"] if "checkpoints" in m else [m["checkpoint"]]
    fl = lambda m: m["filters"] if isinstance(m.get("filters"), list) else [m.get("filters")]
    meta.update(inputs=[os.path.basename(p) for p in inputs], checkpoints=sorted({c for m in metas for c in ck(m)}),
                filters=[f for m in metas for f in fl(m)], n_ft=sum(m.get("n_ft", 0) for m in metas),
                t_ft=sum(m.get("t_ft", 0) for m in metas))
    if method: meta["method"] = method
    json.dump(dict(meta=meta, rec=rec), open(out_path, "w"), default=float)
    log(f"merged {len(inputs)} files: {n0} rows -> {len(rec)} after k = 0 dedupe")
    return rec
