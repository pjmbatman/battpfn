"""Training of BattPFN (physics-informed prior) and of the General PFN (generic prior) on prior tables.

Episode (one per batch row):
  query       a random cell of a random design; prediction start h ~ LogU(h_lo, h_hi), drawn independently of the cell's
              lifetime and accepted only if the cell is still at SOH >= 0.85 at h and its record reaches h (the same
              observable condition as the evaluation); rejected (cell, h) pairs are re-drawn as a pair.
  references  k = 0 (share p_zero) or 1..C-1 reference cells. Episode types (shares `episodes`):
                0 general: per-slot relations from Dirichlet(alpha) weights over {1 same design, 2 same material other
                  design, 3 other chemistry}
                1 same design, same protocol (manufacturing variation)
                2 same design, only the current profile differs
                3 same design, only the ambient temperature differs
                4 same material, other design, same protocol
                5 same material, other design, any protocol
                6 other chemistry only
              Rows whose query has no eligible reference are re-drawn (up to 15 rounds), then fall back to type 0.
              Relation labels are given to the model (known at deployment).
  truncation  references are cut at an episode test duration E ~ LogU(E_lo, E_hi) (x U(0.7, 1) per reference),
              independent of their lifetimes; with probability p_complete they are complete records.
General PFN (generic prior): relations off (all references from the query's task, no labels) and the same-design
protocol mix `ep_mix` (any / same / different protocol by static protocol distance) instead of the episode types.

Library use: ``train(cfg, out)``; command line: ``scripts/03_train.py``.
"""
import glob
import os
import re
import time

import numpy as np
import torch

from ..model import PFN, Bank, GPUSampler, norm_stats, make_borders, col_drop_rates
from ..paths import PRIOR
from ..tokens import LV, NF, FEAT_NAMES

I85 = int(np.argmin(np.abs(LV - 0.85)))
f_ = lambda a, d: torch.as_tensor(np.asarray(a), device=d, dtype=torch.float32)


# ------------------------------------------------------------------------------------------------ options
def sampler_options(sampler, loss, bank, log=print):
    """GPUSampler keyword arguments and loss options from the `sampler` / `loss` config sections.

    sampler: p_zero (share of k = 0 episodes), p_cut, p_fdrop (task-level feature dropout), q_strict (no crossing or
             feature information after h in the query row), ep_mix / p_tol_same / p_tol_diff / p_dod_w (same-design
             protocol mix), fdrop_target {feature: token missing rate to reach}, fdrop_col {feature: extra dropout},
             fdrop_static (column dropout also blanks the static counterpart)
    loss:    cens_tail (censored targets beyond the support -> last bin as open tail), border_top (minimum last bin edge)
    """
    s = dict(sampler or {})
    o = dict(p_zero=float(s.get("p_zero", 0.15)), p_cut=float(s.get("p_cut", 0.5)), p_fdrop=float(s.get("p_fdrop", 0.15)),
             q_strict=bool(s.get("q_strict", False)))
    if s.get("ep_mix"):
        o.update(ep_mix=[float(x) for x in s["ep_mix"]], p_tol_same=float(s.get("p_tol_same", 0.08)),
                 p_tol_diff=float(s.get("p_tol_diff", 0.25)), p_dod_w=float(s.get("p_dod_w", 0.0)))
    tgt = {k: float(v) for k, v in (s.get("fdrop_target") or {}).items()}
    col = {k: float(v) for k, v in (s.get("fdrop_col") or {}).items()}
    if tgt or col:
        p = np.zeros(NF, np.float32)
        if tgt:
            p, nat = col_drop_rates(bank, tgt, o["p_fdrop"])
            log(f"column dropout: natural missing rate {({k: round(float(nat[FEAT_NAMES.index(k)]), 3) for k in tgt})} "
                f"-> extra p {({k: round(float(p[FEAT_NAMES.index(k)]), 3) for k in tgt})}")
        for k, v in col.items():
            j = FEAT_NAMES.index(k); p[j] = 1 - (1 - p[j]) * (1 - v)
        o.update(p_fdrop_col=p, fdrop_static=bool(s.get("fdrop_static", True)))
    lo = dict(loss or {})
    return o, dict(cens_tail=bool(lo.get("cens_tail", False)), border_top=float(lo.get("border_top", 9.0)),
                   fdrop_target=tgt, fdrop_col=col)


# ------------------------------------------------------------------------------------------------ sampler
class WorldSampler(GPUSampler):
    """Episodes drawn from the prior's hierarchy (see the module docstring)."""
    def __init__(self, bank, device="cuda", seed=0, C_max=25, alpha=0.5, relations=True, h_lo=3.0, h_hi=3000.0,
                 E_lo=10.0, E_hi=3000.0, p_complete=0.4, episodes=None, **opts):
        super().__init__(bank, device=device, seed=seed, C_max=C_max, **opts)
        d = device
        self.alpha, self.rel_on = float(alpha), bool(relations)
        self.h_lo, self.h_hi, self.E_lo, self.E_hi, self.p_complete = h_lo, h_hi, E_lo, E_hi, p_complete
        first = np.array([g[0] for g in bank.groups])
        _, fam_g = np.unique(np.array([str(bank.family[i]) for i in first]), return_inverse=True)
        _, mat_g = np.unique(np.array([str(bank.mat[i]) for i in first]), return_inverse=True)
        self.fam_g = torch.as_tensor(fam_g, device=d); self.mat_g = torch.as_tensor(mat_g, device=d)
        M = [np.flatnonzero(mat_g == m) for m in range(mat_g.max() + 1)]
        Mt = np.full((len(M), max(len(m) for m in M)), -1, np.int64)
        for k, m in enumerate(M): Mt[k, :len(m)] = m
        self.M = torch.as_tensor(Mt, device=d); self.msz = torch.as_tensor([len(m) for m in M], device=d)
        self.stats = {}; self.last_rel = None
        self.ep = None
        if episodes is not None:
            assert bank.PK, "episode types need physics-prior tables (pid / pcur / ptmp / pwin / pwin0)"
            assert self.mix is None, "episode types replace ep_mix"
            w = np.asarray(episodes, float); self.ep = f_(np.cumsum(w / w.sum()), d)
            cell_g = np.full(bank.n, -1, np.int64)
            for k, g in enumerate(bank.groups): cell_g[g] = k
            self.cell_g = torch.as_tensor(cell_g, device=d)
            for k in bank.PK: setattr(self, "c_" + k, torch.as_tensor(getattr(bank, k), device=d))
            MC = [np.concatenate([bank.groups[gk] for gk in m]) for m in M]        # cells of each material
            Mc = np.full((len(MC), max(len(m) for m in MC)), -1, np.int64)
            for k, m in enumerate(MC): Mc[k, :len(m)] = m
            self.MC = torch.as_tensor(Mc, device=d)

    def _dirichlet(self, B):
        # Gamma(alpha) draws: alpha = 1 -> exponential; else sums of squared normals (alpha = n/2)
        if abs(self.alpha - 1.0) < 1e-9:
            g = -torch.log(self._rand(B, 3).clamp(min=1e-12))
        else:
            n2 = max(1, int(round(2 * self.alpha)))
            g = 0.5 * (torch.randn(B, 3, n2, generator=self.g, device=self.dev) ** 2).sum(-1)
        return g / g.sum(1, keepdim=True)

    def _cell_of(self, groups):
        slot = torch.minimum((self._rand(*groups.shape) * self.gs[groups].float()).long(), self.gs[groups] - 1)
        return self.G[groups, slot]

    def _query_h(self, B):
        """(gi, perm, q, h, gsz) with h independent of the query's lifetime, accepted iff SOH(h) >= 0.85 and h < end."""
        out = None
        for _ in range(60):
            gi, perm, q, _, gsz = self._draw(B)
            h = torch.exp(np.log(self.h_lo) + self._rand(B) * (np.log(self.h_hi) - np.log(self.h_lo)))
            T85 = self.T[q, I85]; end = self.end[q]
            ok = (h < 0.999 * end) & (~torch.isfinite(T85) | (h < T85))
            if out is None:
                out = [gi, perm, q, h, gsz, ok]
            else:
                take = ok & ~out[5]
                for k, v in enumerate((gi, perm, q, h, gsz)):
                    out[k] = torch.where(take[:, None] if v.dim() == 2 else take, v, out[k])
                out[5] = out[5] | ok
            if bool(out[5].all()): break
        gi, perm, q, h, gsz, ok = out
        if not bool(ok.all()):                         # (practically never) keep the row, h inside the observed window
            h = torch.where(ok, h, torch.clamp(0.5 * torch.minimum(self.end[q], torch.nan_to_num(self.T[q, I85], nan=1e9)), min=3.0))
        return gi, perm, q, h, gsz

    def _other_chemistry(self, B, gi):
        """One random cell of a random design of another chemistry per slot (-1 if none found)."""
        C = self.C
        NG = len(self.gs); og = (self._rand(B, C - 1) * NG).long().clamp(max=NG - 1)
        for _ in range(10):
            bad = self.fam_g[og] == self.fam_g[gi][:, None]
            if not bad.any(): break
            og = torch.where(bad, (self._rand(B, C - 1) * NG).long().clamp(max=NG - 1), og)
        return torch.where(self.fam_g[og] != self.fam_g[gi][:, None], self._cell_of(og), torch.full_like(og, -1))

    def _typed_ctx(self, typ, gi, perm, q):
        """References (B, C-1) and relation labels for episode types 1-6 (-1 = no reference); n eligible (B,)."""
        B, C = len(q), self.C
        def take(cand, elig):
            keys = self._rand(*cand.shape); keys[~elig] = 2.0
            o = keys.argsort(1); c = cand.gather(1, o); e = elig.gather(1, o)
            c = torch.where(e, c, torch.full_like(c, -1))
            if c.shape[1] < C - 1: c = torch.cat([c, torch.full((B, C - 1 - c.shape[1]), -1, device=self.dev, dtype=torch.long)], 1)
            return c[:, :C - 1], elig.sum(1)
        # same design (types 1-3): members of the query's design, protocol differences by protocol-component ids
        mem = self.G[gi]; ok = mem >= 0; mc = mem.clamp(min=0)
        same_pid = self.c_pid[mc] == self.c_pid[q][:, None]
        same_cur = self.c_pcur[mc] == self.c_pcur[q][:, None]
        same_T = (self.c_ptmp[mc] - self.c_ptmp[q][:, None]).abs() < 1e-3
        same_win = self.c_pwin[mc] == self.c_pwin[q][:, None]
        notq = mem != q[:, None]
        e1 = ok & notq & same_pid
        e2 = ok & notq & ~same_pid & ~same_cur & same_T & same_win
        e3 = ok & notq & ~same_pid & same_cur & ~same_T & same_win
        es = torch.where((typ == 1)[:, None], e1, torch.where((typ == 2)[:, None], e2, e3))
        c_same, n_same = take(mem, es)
        # same material, other design (types 4-5)
        m = self.mat_g[gi]; mcl = self.MC[m]; okm = mcl >= 0; mcc = mcl.clamp(min=0)
        other = okm & (self.cell_g[mcc] != gi[:, None])
        same_proto = (self.c_pcur[mcc] == self.c_pcur[q][:, None]) & ((self.c_ptmp[mcc] - self.c_ptmp[q][:, None]).abs() < 1e-3) \
                     & (self.c_pwin0[mcc] == self.c_pwin0[q][:, None])
        em = torch.where((typ == 4)[:, None], other & same_proto, other)
        c_mat, n_mat = take(mcl, em)
        # other chemistry (type 6)
        c_oth = self._other_chemistry(B, gi)
        n_oth = (c_oth >= 0).sum(1)
        is_s, is_m = (typ <= 3)[:, None], (typ <= 5)[:, None]
        ctx = torch.where(is_s, c_same, torch.where(is_m, c_mat, c_oth))
        r = torch.where(is_s, torch.ones_like(ctx), torch.where(is_m, torch.full_like(ctx, 2), torch.full_like(ctx, 3)))
        n = torch.where(typ <= 3, n_same, torch.where(typ <= 5, n_mat, n_oth))
        return ctx, r, n

    def _general_ctx(self, B, gi, perm, q):
        """Type-0 references: per-slot relations from a Dirichlet mix (same design / same material / other chemistry)."""
        dev, C = self.dev, self.C
        if self.rel_on:
            w = self._dirichlet(B); u = self._rand(B, C - 1)
            r = 1 + (u > w[:, :1]).long() + (u > (w[:, 0] + w[:, 1])[:, None]).long()
        else:
            r = torch.ones(B, C - 1, device=dev, dtype=torch.long)
        # same design: the members after the query in (protocol-mix) order, assigned to the r == 1 slots in order
        same = perm[:, 1:]
        if same.shape[1] < C - 1:
            same = torch.cat([same, torch.full((B, C - 1 - same.shape[1]), -1, device=dev, dtype=torch.long)], 1)
        same = same[:, :C - 1]
        rank1 = torch.cumsum((r == 1).long(), 1) - 1
        c1 = same.gather(1, rank1.clamp(min=0, max=C - 2))
        # same material, other design: random design of the query's material cluster (not the query's design)
        m = self.mat_g[gi]; ms = self.msz[m]
        pick = torch.minimum((self._rand(B, C - 1) * (ms[:, None] - 1).clamp(min=1).float()).long(), (ms[:, None] - 2).clamp(min=0))
        own = (self.M[m] == gi[:, None]).float().argmax(1)
        pick = pick + (pick >= own[:, None]).long()
        g2 = self.M[m].gather(1, pick.clamp(max=self.M.shape[1] - 1))
        c2 = torch.where((ms[:, None] >= 2) & (g2 >= 0), self._cell_of(g2.clamp(min=0)), torch.full_like(g2, -1))
        c3 = self._other_chemistry(B, gi)
        return torch.where(r == 1, c1, torch.where(r == 2, c2, c3)), r

    def sample(self, B):
        """(tok, stat, role, y, kind) of B episodes; relation labels of the last batch in self.last_rel."""
        if self.ep is not None:
            return self._sample_typed(B)
        gi, perm, q, h, gsz = self._query_h(B)
        ctx, r = self._general_ctx(B, gi, perm, q)
        out = self._assemble(B, ctx, r, q, h)
        rel = self.last_rel; role = out[2]
        self.stats.update(k0=int((role == 1).sum(1).eq(0).sum()), r1=int((rel == 1).sum()), r2=int((rel == 2).sum()), r3=int((rel == 3).sum()))
        return out

    def _sample_typed(self, B):
        typ = torch.searchsorted(self.ep, self._rand(B)).clamp(max=6)
        gi, perm, q, h, gsz = self._query_h(B)
        for _ in range(15):
            ctx_t, r_t, n_t = self._typed_ctx(typ, gi, perm, q)
            bad = (typ > 0) & (n_t == 0)
            if not bad.any(): break
            g2, p2, q2, h2, s2 = self._query_h(B)
            gi, q, h, gsz = torch.where(bad, g2, gi), torch.where(bad, q2, q), torch.where(bad, h2, h), torch.where(bad, s2, gsz)
            perm = torch.where(bad[:, None], p2, perm)
        fb = (typ > 0) & (n_t == 0)
        typ = torch.where(fb, torch.zeros_like(typ), typ)
        ctx0, r0 = self._general_ctx(B, gi, perm, q)
        ctx = torch.where((typ == 0)[:, None], ctx0, ctx_t); r = torch.where((typ == 0)[:, None], r0, r_t)
        tok, stat, role, y, kind = self._assemble(B, ctx, r, q, h)
        k0 = (role == 1).sum(1).eq(0)
        self.stats = dict(k0=int(k0.sum()), fallback=int(fb.sum()), **{f"t{t}": int(((typ == t) & ~k0).sum()) for t in range(7)})
        return tok, stat, role, y, kind

    def _assemble(self, B, ctx, r, q, h):
        dev, C = self.dev, self.C
        ar = torch.arange(C - 1, device=dev)[None]
        valid = ctx >= 0                               # valid slots first (no empty slot inside the used context)
        o = (~valid).long().argsort(dim=1, stable=True)
        ctx, r, valid = ctx.gather(1, o), r.gather(1, o), valid.gather(1, o)
        nval = valid.sum(1)
        n_ctx = torch.minimum(1 + (self._rand(B) * (C - 1)).long(), torch.full_like(nval, C - 1))
        n_ctx = torch.minimum(n_ctx, nval)
        idx = torch.cat([q[:, None], torch.where(valid, ctx, torch.full_like(ctx, -1))], 1)
        per_cell = ((r != 1) & (ar < n_ctx[:, None])).any(1)
        tok, stat, role, y, kind = self._finish_world(B, idx, n_ctx, h, per_cell)
        rel = torch.zeros(B, C, device=dev, dtype=torch.long)
        if self.rel_on:
            rel[:, 1:] = r
        rel = torch.where(role == 1, rel, torch.zeros_like(rel))
        self.last_rel = rel
        return tok, stat, role, y, kind

    def _finish_world(self, B, idx_raw, n_ctx, h, per_cell):
        """As GPUSampler._finish, but the references are truncated at an outcome-independent episode test duration."""
        dev, C = self.dev, self.C
        n_ctx = torch.where(self._rand(B) < self.p0, torch.zeros_like(n_ctx), n_ctx)
        cols = torch.arange(C, device=dev)[None]
        valid = (cols == 0) | ((cols <= n_ctx[:, None]) & (idx_raw >= 0))
        idx = torch.where(valid & (idx_raw >= 0), idx_raw, idx_raw[:, :1].expand(-1, C))
        endc = self.end[idx]
        E = torch.exp(np.log(self.E_lo) + self._rand(B) * (np.log(self.E_hi) - np.log(self.E_lo)))
        cutc = torch.minimum(endc, E[:, None] * (0.7 + 0.3 * self._rand(B, C)))
        complete = self._rand(B) < self.p_complete
        cutc = torch.where(complete[:, None], endc, cutc)
        cut = torch.where(cols == 0, endc, cutc)
        is_q = (cols == 0).expand(B, C)
        lim = torch.where(is_q, h[:, None].expand(B, C), cut)
        tok, y, kind = self._rows(idx, lim, is_q, h, cut)
        drop = (self._rand(B, NF) < self.pdrop) & (self._rand(B, 1) < 0.5)
        tok[..., :NF] = torch.where(drop[:, None, None, :], torch.full_like(tok[..., :NF], float("nan")), tok[..., :NF])
        role = torch.where(cols == 0, 2, torch.where(valid, 1, 0)).expand(B, C).clone()
        tok[role == 0] = 0.0; tok[..., :NF][role == 0] = float("nan")
        stat = self.S[idx].clone(); stat[role == 0] = float("nan")
        if self.pcol is not None:
            tok, stat = self._col_drop(tok, stat, per_cell)
            tok[..., :NF][role == 0] = float("nan"); stat[role == 0] = float("nan")
        return tok, stat, role, y, kind


def world_options(world):
    w = dict(world or {})
    return dict(alpha=float(w.get("alpha", 0.5)), relations=bool(w.get("relations", True)), h_lo=float(w.get("h_lo", 3.0)),
                h_hi=float(w.get("h_hi", 3000.0)), E_lo=float(w.get("E_lo", 10.0)), E_hi=float(w.get("E_hi", 3000.0)),
                p_complete=float(w.get("p_complete", 0.4)))


# ------------------------------------------------------------------------------------------------ tables
def table_files(spec, root=PRIOR):
    """Table paths from a config entry: a file, a folder (its tab<k>.npz in numeric order) or a glob, relative to root."""
    out = []
    for s in ([spec] if isinstance(spec, str) else spec):
        p = s if os.path.isabs(s) else os.path.join(str(root), s)
        if os.path.isdir(p):
            fs = glob.glob(os.path.join(p, "tab*.npz"))
            fs = [f for f in fs if re.fullmatch(r"tab\d+\.npz", os.path.basename(f))]
            out += sorted(fs, key=lambda f: int(re.findall(r"\d+", os.path.basename(f))[0]))
        elif any(ch in p for ch in "*?["):
            out += sorted(glob.glob(p))
        else:
            out.append(p)
    missing = [f for f in out if not os.path.exists(f)]
    if missing or not out:
        raise FileNotFoundError(f"prior tables not found: {missing or spec} (generate them with scripts/02_generate_prior.py)")
    return out


# ------------------------------------------------------------------------------------------------ training
def train(cfg, out, device="cuda", prior_root=PRIOR, log=print):
    """Train a BattPFN-format network on prior tables. cfg: the training config (configs/train/*.yaml) with `seed`.
    Saves the checkpoint with the best validation loss to `out` ({'state', 'cfg', 'log', 'step', 'val', 'n_cells'})."""
    seed, steps, batch, cmax, lr = int(cfg["seed"]), int(cfg["steps"]), int(cfg["batch"]), int(cfg["cmax"]), float(cfg["lr"])
    stop = min(steps, int(cfg.get("stop_after") or steps))     # optional early stop; the schedule still spans `steps`
    d, L, every = int(cfg.get("d", 192)), int(cfg.get("L", 8)), int(cfg.get("val_every", 1000))
    n_val_batches = int(cfg.get("val_batches", 24))
    files = table_files(cfg["tables"]["train"], prior_root); val = table_files(cfg["tables"]["val"], prior_root)[0]
    wk = world_options(cfg.get("world"))
    if cfg.get("episodes"):
        wk["episodes"] = [float(x) for x in cfg["episodes"]]
    torch.manual_seed(seed); t0 = time.time()
    bank = Bank.from_files(files); vbank = Bank.from_files([val])
    opts, loss_opt = sampler_options(cfg.get("sampler"), cfg.get("loss"), bank, log)
    log(f"NF {NF} train cells {bank.n}, designs {len(bank.groups)}, materials {len(np.unique(bank.mat))} | val cells {vbank.n} | "
        f"batch {batch} cmax {cmax} {wk} ({time.time() - t0:.0f}s)")
    log(f"sampler options {opts} {loss_opt}")
    smp = WorldSampler(bank, device=device, seed=1 + 100 * seed, C_max=cmax, **wk, **opts)
    vsm = WorldSampler(vbank, device=device, seed=2, C_max=cmax, **wk, **opts)
    Ys = []
    for _ in range(10):
        _, _, _, Y, K = smp.sample(1024); Ys.append(Y[K == 1].cpu().numpy())
    borders = make_borders(np.concatenate(Ys), top=loss_opt["border_top"]); norm = norm_stats(bank)
    VAL = []
    for _ in range(n_val_batches):
        b = vsm.sample(256); VAL.append((*b, vsm.last_rel.clone()))
    n_rel = 4 if wk["relations"] else 0
    model = PFN(borders, norm, d=d, L=L, n_rel=n_rel).to(device); model.cens_tail = loss_opt["cens_tail"]
    log(f"params {sum(p.numel() for p in model.parameters()) / 1e6:.2f} M")
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    WU = int(cfg.get("warmup", 500))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / WU) * 0.5 * (1 + np.cos(np.pi * min(s, steps) / steps)))
    amp = dict(device_type="cuda", dtype=torch.bfloat16, enabled=str(device).startswith("cuda"))

    @torch.no_grad()
    def val_loss():
        model.eval(); ls = []
        for tok, stat, role, Y, K, rel in VAL:
            with torch.autocast(**amp):
                lg = model(tok, stat, role, rel if n_rel else None)
            ls.append(float(model.loss(lg, Y, K)))
        model.train(); return float(np.mean(ls))

    rel_name = lambda f: os.path.relpath(f, str(prior_root)) if not os.path.relpath(f, str(prior_root)).startswith("..") else os.path.basename(f)
    ck_cfg = dict(model=cfg.get("model"), seed=seed, batch=batch, cmax=cmax, lr=lr, d=d, L=L, steps=steps, n_rel=n_rel, nf=NF,
                  world=wk, tables=dict(train=[rel_name(f) for f in files], val=rel_name(val)),
                  sampler={k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in opts.items()}, **loss_opt)
    best, run, hist = (1e9, -1), 0.0, []
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    for step in range(stop):
        tok, stat, role, Y, K = smp.sample(batch)
        with torch.autocast(**amp):
            lg = model(tok, stat, role, smp.last_rel if n_rel else None)
        loss = model.loss(lg, Y, K)
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
        run = 0.98 * run + 0.02 * float(loss.detach()) if step else float(loss.detach())
        if step % every == 0 or step == steps - 1:
            vl = val_loss(); hist.append((step, run, vl))
            if vl < best[0]:
                best = (vl, step)
                torch.save({"state": model.state_dict(), "log": hist, "step": step, "val": vl, "n_cells": bank.n, "cfg": ck_cfg}, out)
            mem = torch.cuda.max_memory_allocated() / 2 ** 30 if torch.cuda.is_available() else 0.0
            log(f"step {step:5d} train {run:.3f} val {vl:.3f} best {best[0]:.3f}@{best[1]} mem {mem:.1f}G {smp.stats} "
                f"({time.time() - t0:.0f}s)")
    ck = torch.load(out, map_location="cpu", weights_only=False); ck["log"] = hist; torch.save(ck, out)
    log(f"done: {out}, best validation loss {best[0]:.4f} at step {best[1]}")
    return best
