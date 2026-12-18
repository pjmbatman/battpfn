"""Real-data foundation model: the BattPFN network trained by supervised learning on real cells, query only (no
references in context). Same tokens, features, prediction starts and loss as BattPFN pretraining; only the training
data differ.

Leave-one-institution-out folds: fold <institution> is trained on the real cells of all other institutions (designs
with at least 3 cells); 15 % of these cells (fixed split, seed 1000 + seed) are held out for validation and the
checkpoint with the best validation loss is kept. Prediction start h ~ LogU(h_lo, h_hi), accepted iff the cell is still
at SOH >= 0.85 at h and its record reaches h (as for BattPFN).

The released weights were trained on the real cells WITHOUT the physical-plausibility cleaning of the evaluation
(build_registry(qc=False)); `qc` in the config keeps this setting.

Fine-tuning on reference cells (fixed setting, the same for every task and use case): battpfn.evaluation.evaluator.
finetune with battpfn.evaluation.run.FT_SETTING (lr 3e-4, 100 steps, batch 32).

Library use: ``train_fold(cfg, institution, out)``; command line: ``scripts/04_finetune_foundation_model.py``.
"""
import os
import time

import numpy as np
import torch

from ..data.registry import build_registry, INSTITUTIONS
from ..model import PFN, Bank, norm_stats, make_borders
from ..tokens import cell_table
from .train import WorldSampler, sampler_options


def fold_pool(institution, registry=None, qc=False, min_cells=3, seed=0, real_dir=None):
    """Training / validation cells of a leave-one-institution-out fold: (train cells, val cells)."""
    assert institution in INSTITUTIONS, f"institution must be one of {INSTITUTIONS}"
    cells, info, _ = registry or build_registry(real_dir, qc=qc)
    for c, r in zip(cells, info):
        c["meta"]["design_group"], c["meta"]["lab"] = r["group"], r["lab"]
    groups = {}
    for c in cells: groups.setdefault(c["meta"]["design_group"], []).append(c)
    cells = [c for g, v in groups.items() if len(v) >= min_cells for c in v]           # same design rule as the evaluation
    cells = [c for c in cells if c["meta"]["lab"] != institution]
    is_val = np.random.default_rng(1000 + seed).random(len(cells)) < 0.15
    return [c for c, v in zip(cells, is_val) if not v], [c for c, v in zip(cells, is_val) if v]


def _bank(cells):
    b = Bank([cell_table(c) for c in cells])
    b.family = np.array([str(c["meta"]["family"]) for c in cells]); b.mat = np.array([str(c["meta"]["design_group"]) for c in cells])
    return b


def train_fold(cfg, institution, out, device="cuda", registry=None, real_dir=None, log=print):
    """Pretrain the fold that leaves `institution` out. cfg: configs/train/foundation_model.yaml."""
    seed, steps, batch, lr = int(cfg["seed"]), int(cfg["steps"]), int(cfg["batch"]), float(cfg["lr"])
    every, WU = int(cfg.get("val_every", 250)), int(cfg.get("warmup", 300))
    torch.manual_seed(seed); t0 = time.time()
    tr_cells, va_cells = fold_pool(institution, registry, qc=bool(cfg.get("qc", False)), seed=seed, real_dir=real_dir)
    tr, va = _bank(tr_cells), _bank(va_cells)
    log(f"fold {institution}: train {tr.n} cells / {len(tr.groups)} designs, val {va.n} ({time.time() - t0:.0f}s)")
    opts, loss_opt = sampler_options(cfg.get("sampler"), cfg.get("loss"), tr, log)
    w = dict(cfg.get("world") or {})
    wk = dict(relations=False, h_lo=float(w.get("h_lo", 3.0)), h_hi=float(w.get("h_hi", 3000.0)))
    smp = WorldSampler(tr, device=device, seed=1 + 100 * seed, C_max=1, **wk, **opts)
    vs = WorldSampler(va, device=device, seed=2, C_max=1, **wk, **opts)
    Ys = []
    for _ in range(10):
        _, _, _, Y, K = smp.sample(1024); Ys.append(Y[K == 1].cpu().numpy())
    borders = make_borders(np.concatenate(Ys)); norm = norm_stats(tr)
    VAL = [vs.sample(256) for _ in range(int(cfg.get("val_batches", 16)))]
    model = PFN(borders, norm).to(device); model.cens_tail = loss_opt["cens_tail"]
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / WU) * 0.5 * (1 + np.cos(np.pi * min(s, steps) / steps)))
    amp = dict(device_type="cuda", dtype=torch.bfloat16, enabled=str(device).startswith("cuda"))

    @torch.no_grad()
    def val_loss():
        model.eval(); ls = []
        for tok, stat, role, Y, K in VAL:
            with torch.autocast(**amp):
                ls.append(float(model.loss(model(tok, stat, role), Y, K)))
        model.train(); return float(np.mean(ls))

    ck_cfg = dict(model="foundation_model", held_out_institution=institution, seed=seed, batch=batch, lr=lr, steps=steps,
                  world=wk, qc=bool(cfg.get("qc", False)),
                  sampler={k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in opts.items()}, **loss_opt)
    best, run, hist = (1e9, -1), 0.0, []
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    for step in range(steps):
        tok, stat, role, Y, K = smp.sample(batch)
        with torch.autocast(**amp):
            loss = model.loss(model(tok, stat, role), Y, K)
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
        run = 0.98 * run + 0.02 * float(loss.detach()) if step else float(loss.detach())
        if step % every == 0 or step == steps - 1:
            vl = val_loss(); hist.append((step, run, vl))
            if vl < best[0]:
                best = (vl, step)
                torch.save({"state": model.state_dict(), "log": hist, "step": step, "val": vl, "n_cells": tr.n, "cfg": ck_cfg}, out)
            if step % 1000 == 0 or step == steps - 1:
                log(f"step {step} train {run:.3f} val {vl:.3f} (best {best[0]:.3f}@{best[1]}) ({time.time() - t0:.0f}s)")
    ck = torch.load(out, map_location="cpu", weights_only=False); ck["log"] = hist; torch.save(ck, out)
    log(f"done: {out}, best validation loss {best[0]:.4f} at step {best[1]}")
    return best


def finetune_fold(ckpt, reference_cells, out=None, seed=0, device="cuda", ft=None, log=print):
    """Fine-tune a fold checkpoint on reference cells (cell dicts as in battpfn.cells.real_cells) with the fixed setting
    of the paper; returns the fine-tuned model (and saves it to `out` if given)."""
    from ..evaluation.evaluator import load_model, finetune
    from ..evaluation.run import FT_SETTING
    from ..model import Sampler2
    ft = dict(FT_SETTING, **(ft or {}))
    model, cfg = load_model(ckpt, device)
    bank = Bank([cell_table(c) for c in reference_cells])
    smp = Sampler2(bank, q_strict=bool((cfg.get("sampler") or {}).get("q_strict", False)))
    torch.manual_seed(seed)
    t0 = time.time()
    m = finetune(model, smp, list(range(bank.n)), np.random.default_rng(seed), ft["lr"], ft["steps"], ft["batch"], device=device)
    log(f"fine-tuned on {bank.n} reference cells ({ft}) in {time.time() - t0:.1f}s")
    if out:
        os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
        torch.save({"state": m.state_dict(), "cfg": dict(cfg, finetuned=dict(ft, n_ref=bank.n, seed=seed))}, out)
    return m
