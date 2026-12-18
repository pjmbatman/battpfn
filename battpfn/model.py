"""BattPFN network and task samplers. Rows = cells, tokens = (static, 3 early-cycle snapshots, 20 SOH-level crossings, now).

Each layer: attention among the tokens of one cell (within-cell), then attention across cells at the same token position
(across-cell; the query cell reads the reference cells' value at the same SOH level; reference rows never see the query).
Output: for each SOH level the query has not reached, a bar distribution over y = log(T_s / h) (>= 0), where T_s is the
EFC at which SOH first reaches level s and h the prediction start. Censored targets (level not reached before the end of
the record) use -log P(y > y_c).
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from .tokens import LV, TIMES, NF, NS

NL, NT = len(LV), len(TIMES)
P_TOK = 1 + NT + NL + 1                # static, snapshots, levels, now
TOKD = 2 * NF + 1 + 4                 # features, nan flags, log1p(EFC), state one-hot (obs, cens, unk, missing)
NB = 64
OBS, CENS, UNK, MISS = 0, 1, 2, 3


def make_borders(y, nb=NB, top=9.0):
    """Bin borders of the output distribution: quantiles of the targets y; top = minimum value of the last bin edge."""
    y = np.asarray(y, float); y = y[np.isfinite(y)]
    q = np.quantile(y, np.linspace(0, 1, nb + 1))
    q[0] = 0.0; q[-1] = max(q[-1], top)
    q = np.maximum.accumulate(q + np.arange(nb + 1) * 1e-6)
    return torch.tensor(q, dtype=torch.float32)


class Attn(nn.Module):
    def __init__(self, d, h):
        super().__init__(); self.h = h; self.ln = nn.LayerNorm(d); self.qkv = nn.Linear(d, 3 * d); self.o = nn.Linear(d, d)

    def forward(self, x, mask):
        B, N, D = x.shape
        q, k, v = self.qkv(self.ln(x)).view(B, N, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return x + self.o(a.transpose(1, 2).reshape(B, N, D))


class Layer(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.within, self.across = Attn(d, h), Attn(d, h)
        self.ln = nn.LayerNorm(d); self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x, cell_mask):
        B, C, P, D = x.shape
        x = self.within(x.reshape(B * C, P, D), None).view(B, C, P, D)
        xa = x.permute(0, 2, 1, 3).reshape(B * P, C, D)
        xa = self.across(xa, cell_mask.repeat_interleave(P, 0))
        x = xa.view(B, P, C, D).permute(0, 2, 1, 3)
        return x + self.mlp(self.ln(x))


class PFN(nn.Module):
    def __init__(self, borders, norm, d=192, L=8, H=6, n_rel=0):
        super().__init__()
        self.register_buffer("borders", borders.clone())
        for k, v in norm.items():
            self.register_buffer(k, torch.as_tensor(v, dtype=torch.float32))
        self.tok = nn.Sequential(nn.Linear(TOKD, d), nn.GELU(), nn.Linear(d, d))
        self.stat = nn.Sequential(nn.Linear(2 * NS, d), nn.GELU(), nn.Linear(d, d))
        self.pos = nn.Parameter(torch.randn(P_TOK, d) * 0.02)
        self.role = nn.Embedding(3, d)
        # relation of each reference cell to the query (0 unknown / 1 same design / 2 same material, other design /
        # 3 other chemistry); n_rel = 0 for a model without relation labels (General PFN, real-data foundation model)
        self.rel = nn.Embedding(n_rel, d) if n_rel else None
        self.layers = nn.ModuleList([Layer(d, H) for _ in range(L)])
        self.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, len(borders) - 1))
        # plain attribute (not in the state_dict): censored targets beyond the support use the last bin as an open tail,
        # i.e. y_c is clipped to the lower edge of the last bin (else -log(1 - cdf) hits the 1e-6 floor)
        self.cens_tail = False

    def _feat(self, X, med, iqr):
        Z = ((X - med) / iqr).clamp(-8, 8); m = torch.isnan(Z)
        return torch.nan_to_num(Z, nan=0.0), m.float()

    def forward(self, tok, stat, role, rel=None):
        """tok (B,C,P-1,NF+1+4) raw [features, log1p EFC, state onehot]; stat (B,C,NS); role (B,C) 0 pad / 1 ctx / 2 query (row 0)."""
        f, fm = self._feat(tok[..., :NF], self.f_med, self.f_iqr)
        le = ((tok[..., NF:NF + 1] - self.e_med) / self.e_iqr).nan_to_num(0.0)
        t = self.tok(torch.cat([f, fm, le, tok[..., NF + 1:]], -1))
        s, sm = self._feat(stat, self.s_med, self.s_iqr)
        x = torch.cat([self.stat(torch.cat([s, sm], -1))[:, :, None], t], 2) + self.pos + self.role(role)[:, :, None]
        if self.rel is not None:
            r = rel if rel is not None else torch.zeros_like(role)
            x = x + (self.rel(r) * (role == 1)[..., None].to(x.dtype))[:, :, None]
        B, C = role.shape
        ctx = role == 1
        eye = torch.eye(C, dtype=torch.bool, device=role.device)[None]
        cell_mask = (ctx[:, None, :] | eye)[:, None]                 # (B,1,C,C): key j visible if context or self
        for l in self.layers:
            x = l(x, cell_mask)
        return self.out(x[:, 0, 1 + NT:1 + NT + NL])                 # (B, NL, NB) for the query row

    def cdf(self, logits, y):
        p = logits.float().softmax(-1); e = self.borders
        frac = ((y[..., None] - e[:-1]) / (e[1:] - e[:-1])).clamp(0, 1)
        return (p * frac).sum(-1)

    def loss(self, logits, y, kind):
        """kind: 1 exact target, 2 censored (y is the lower bound), 0 no target."""
        lp = logits.float().log_softmax(-1)
        b = (torch.bucketize(y.clamp(min=0), self.borders) - 1).clamp(0, len(self.borders) - 2)
        ex = -lp.gather(-1, b[..., None])[..., 0]
        yc = torch.minimum(y, self.borders[-2]) if self.cens_tail else y
        ce = -torch.log((1 - self.cdf(logits, yc)).clamp(min=1e-6))
        L = torch.where(kind == 1, ex, torch.where(kind == 2, ce, torch.zeros_like(ex)))
        return L.sum() / (kind > 0).sum().clamp(min=1)

    def quantiles(self, logits, qs):
        p = logits.float().softmax(-1); cdf = p.cumsum(-1); e = self.borders; w = e[1:] - e[:-1]
        out = []
        for q in qs:
            i = (cdf < q).sum(-1).clamp(max=len(w) - 1)
            c0 = torch.where(i > 0, cdf.gather(-1, (i - 1).clamp(min=0)[..., None])[..., 0], torch.zeros_like(cdf[..., 0]))
            pi = p.gather(-1, i[..., None])[..., 0].clamp(min=1e-9)
            out.append(e[i] + ((q - c0) / pi).clamp(0, 1) * w[i])
        return torch.stack(out, -1)


# ------------------------------------------------------------------ bank + task sampler
class Bank:
    @classmethod
    def from_files(cls, files):
        """Bank of the cell tables written by battpfn.prior.generate (or battpfn.cells.cell_table for real cells)."""
        self = cls.__new__(cls)
        D = [dict(np.load(f)) for f in files]
        for k, d in enumerate(D):          # group ids are only unique within a file
            d["group"] = np.char.add(f"f{k}/", d["group"].astype(str))
        self.lw = None
        cat = lambda k: np.concatenate([d[k] for d in D])
        self.T, self.end, self.FL, self.FT, self.S = cat("T"), cat("end"), cat("FL"), cat("FT"), cat("S")
        if self.S.shape[1] > NS:           # tables may carry extra static columns; the model reads the first NS
            self.S = np.ascontiguousarray(self.S[:, :NS])
        lens = cat("lens"); self.off = np.r_[0, np.cumsum(lens)]
        self.FC, self.EC = cat("FC"), cat("EC")
        grp = cat("group"); self.family = cat("family")
        # material cluster of each cell (physics-prior tables carry 'mat'; otherwise every design is its own material)
        self.mat = np.concatenate([np.char.add(f"f{k}/", (d["mat"] if "mat" in d else d["group"]).astype(str)) for k, d in enumerate(D)])
        # protocol id within the design and protocol-component ids (battpfn.prior.generate.proto_components); ids are
        # file-local, so they are offset per file (comparisons are within a design / material, i.e. within one file)
        self.PK = ("pid", "pcur", "ptmp", "pwin", "pwin0")
        if all(all(k in d for k in self.PK) for d in D):
            for k in self.PK:
                self.__dict__[k] = np.concatenate([d[k].astype(np.float64) + (0 if k == "ptmp" else 1e6 * j) for j, d in enumerate(D)])
        else:
            self.PK = ()
        _, inv = np.unique(grp, return_inverse=True)
        order = np.argsort(inv, kind="stable"); bounds = np.searchsorted(inv[order], np.arange(inv.max() + 2))
        self.groups = [order[bounds[k]:bounds[k + 1]] for k in range(inv.max() + 1) if bounds[k + 1] - bounds[k] >= 2]
        self.n = len(self.end)
        return self

    def __init__(self, tables):
        n = len(tables)
        self.T = np.stack([t["T"] for t in tables]); self.end = np.array([t["end"] for t in tables], np.float32)
        self.FL = np.stack([t["FL"] for t in tables]).astype(np.float16); self.FT = np.stack([t["FT"] for t in tables]).astype(np.float16)
        self.S = np.stack([t["S"] for t in tables])
        lens = np.array([len(t["efc_c"]) for t in tables]); self.off = np.r_[0, np.cumsum(lens)]
        self.FC = np.concatenate([t["FC"] for t in tables]).astype(np.float16); self.EC = np.concatenate([t["efc_c"] for t in tables])
        g = {}
        for i, t in enumerate(tables):
            g.setdefault(t["group"], []).append(i)
        self.groups = [np.array(v) for v in g.values() if len(v) >= 2]
        self.n = n

    def feat_at(self, i, h):
        a, b = self.off[i], self.off[i + 1]
        k = np.searchsorted(self.EC[a:b], h * 1.0001) - 1
        return self.FC[a + k].astype(np.float32) if k >= 0 else np.full(NF, np.nan, np.float32)


def norm_stats(bank):
    def mi(X):
        X = np.asarray(X, np.float64).reshape(-1, X.shape[-1])
        med = np.nanmedian(X, 0); iqr = np.nanpercentile(X, 75, 0) - np.nanpercentile(X, 25, 0)
        return np.where(np.isfinite(med), med, 0), np.where(np.isfinite(iqr) & (iqr > 1e-4), iqr, 1.0)
    sel = np.random.default_rng(0).choice(bank.n, min(bank.n, 20000), replace=False)
    fm, fi = mi(np.concatenate([bank.FL[sel].reshape(-1, NF), bank.FT[sel].reshape(-1, NF)]).astype(np.float32))
    sm, si = mi(bank.S[sel])
    le = np.log1p(bank.T[sel][np.isfinite(bank.T[sel])])
    return dict(f_med=fm, f_iqr=fi, s_med=sm, s_iqr=si, e_med=np.array([np.median(le)]), e_iqr=np.array([np.subtract(*np.percentile(le, [75, 25]))]))


def onehot(k):
    v = np.zeros(4, np.float32); v[k] = 1; return v


# ------------------------------------------------------------------ helpers (protocol identity, per-column missingness)
FEAT2STAT = {1: 8, 4: 12, 5: 9, 6: 10, 7: 11, 8: 13}   # per-cycle feature column -> static column holding its j0 value


def proto_vec(S, dod_w=0.0):
    """Protocol vector from the static vector: [log c_ch, log c_dis, (T_amb - 298.15)/10, V_max - V_min] (+ dod_w * DoD).
    L1 distance < 0.08 = same protocol, >= 0.25 = different protocol (training episode mix).
    S cols: 0 V_min, 1 V_max, 2 log c_ch, 3 log c_dis, 4 dod, 5 1000/T."""
    S = np.asarray(S, np.float64)
    P = np.stack([S[:, 2], S[:, 3], (1000.0 / S[:, 5] - 298.15) / 10.0, S[:, 1] - S[:, 0], dod_w * S[:, 4]], 1)
    return np.nan_to_num(P, nan=0.0).astype(np.float32)


def col_drop_rates(bank, target, p_fdrop=0.15):
    """Per-column EXTRA dropout probabilities so that the token-level missing rate of each listed column reaches
    target[name] (e.g. the real-data rate): 1 - (1 - target) / ((1 - natural) * (1 - p_fdrop / 2)), clipped to [0, 1).
    natural = NaN rate of the column over reached level tokens of the bank; p_fdrop/2 = generic task-level dropout."""
    from .tokens import FEAT_NAMES
    sel = np.random.default_rng(0).choice(bank.n, min(bank.n, 20000), replace=False)
    fl = bank.FL[sel].astype(np.float32)[np.isfinite(bank.T[sel])]
    nat = np.isnan(fl).mean(0); p = np.zeros(NF, np.float32)
    for name, t in target.items():
        k = FEAT_NAMES.index(name)
        p[k] = np.clip(1 - (1 - t) / max((1 - nat[k]) * (1 - p_fdrop / 2), 1e-6), 0.0, 0.99)
    return p, nat


class Sampler2:
    def __init__(self, bank, seed=0, C_max=7, p_zero=0.15, p_cut=0.5, p_fdrop=0.15, q_strict=False):
        """q_strict: for the QUERY row a level counts as reached only if the stored cycle
        that establishes the crossing (first stored cycle with EFC >= T_s) is <= h, and the features of reached levels
        come from the stored cycle nearest in log-EFC among cycles <= h. Context rows and stored tables are unchanged."""
        self.b, self.rng, self.C, self.p0, self.pcut, self.pdrop = bank, np.random.default_rng(seed), C_max, p_zero, p_cut, p_fdrop
        self.qstrict = bool(q_strict)

    def _strict_q(self, i, h):
        """(reached mask, level features) of query cell i at h under q_strict (see __init__)."""
        b = self.b; a = b.off[i]; EC = b.EC[a:b.off[i + 1]].astype(np.float64)
        kh = np.searchsorted(EC, h * 1.0001) - 1
        T = b.T[i].astype(np.float64); fl = b.FL[i].astype(np.float32).copy()
        if kh < 0:
            return np.zeros(NL, bool), fl
        reach = np.isfinite(T) & (T <= h) & (T <= EC[kh])
        for k in np.flatnonzero(reach):
            j = min(int(np.searchsorted(EC, T[k])), kh); j0 = max(j - 1, 0)
            src = j0 if abs(np.log1p(EC[j0]) - np.log1p(T[k])) <= abs(np.log1p(EC[j]) - np.log1p(T[k])) else j
            fl[k] = b.FC[a + src].astype(np.float32)
        return reach, fl

    def row(self, i, cut, h=None, drop=None):
        """Token array (P-1, NF+5) and targets for one cell. cut = end of record; h = observation point (query)."""
        b = self.b; tok = np.zeros((P_TOK - 1, NF + 5), np.float32)
        lim = h if h is not None else cut
        strict = self.qstrict and h is not None
        if strict:
            reach, flq = self._strict_q(i, h)
        for k, e in enumerate(TIMES):
            if e <= lim:
                tok[k, :NF] = b.FT[i, k]; tok[k, NF] = np.log1p(e); tok[k, NF + 1:] = onehot(OBS)
            else:
                tok[k, :NF] = np.nan; tok[k, NF + 1:] = onehot(MISS)
        y = np.zeros(NL, np.float32); kind = np.zeros(NL, np.int64)
        for k in range(NL):
            r = NT + k; T = b.T[i, k]
            if strict and reach[k]:
                tok[r, :NF] = flq[k]; tok[r, NF] = np.log1p(T); tok[r, NF + 1:] = onehot(OBS)
            elif not strict and np.isfinite(T) and T <= lim:
                tok[r, :NF] = b.FL[i, k]; tok[r, NF] = np.log1p(T); tok[r, NF + 1:] = onehot(OBS)
            elif h is None:                                           # context: censored at end of its record
                tok[r, :NF] = np.nan; tok[r, NF] = np.log1p(lim); tok[r, NF + 1:] = onehot(CENS)
            else:                                                     # query: unknown -> target
                tok[r, :NF] = np.nan; tok[r, NF] = 0.0; tok[r, NF + 1:] = onehot(UNK)
                if np.isfinite(T) and T <= cut:
                    y[k], kind[k] = (max(np.log(T / h), 0.0) if strict else np.log(T / h)), 1
                else:
                    y[k], kind[k] = np.log(max(cut, h * 1.0001) / h), 2
        n = P_TOK - 2
        if h is not None:
            tok[n, :NF] = b.feat_at(i, h); tok[n, NF] = np.log1p(h); tok[n, NF + 1:] = onehot(OBS)
        else:
            tok[n, :NF] = np.nan; tok[n, NF + 1:] = onehot(MISS)
        if drop is not None:
            tok[:, :NF][:, drop] = np.nan
        return tok, y, kind

    def sample(self, B):
        b, r = self.b, self.rng
        tok = np.zeros((B, self.C, P_TOK - 1, NF + 5), np.float32); tok[..., :NF] = np.nan
        stat = np.full((B, self.C, NS), np.nan, np.float32); role = np.zeros((B, self.C), np.int64)
        Y = np.zeros((B, NL), np.float32); K = np.zeros((B, NL), np.int64)
        for j in range(B):
            while True:
                g = b.groups[r.integers(len(b.groups))]; cs = r.permutation(g)
                q = cs[0]; T80 = b.T[q, -1]; end = b.end[q]
                hmax = 0.95 * min(T80 if np.isfinite(T80) else end, end)
                if hmax > 4: break
            h = float(np.exp(r.uniform(np.log(3.0), np.log(hmax))))
            drop = np.where(r.random(NF) < self.pdrop)[0] if r.random() < 0.5 else None
            n_ctx = 0 if r.random() < self.p0 else int(r.integers(1, min(self.C - 1, len(cs) - 1) + 1))
            t, y, k = self.row(q, end, h, drop)
            tok[j, 0], Y[j], K[j], stat[j, 0], role[j, 0] = t, y, k, b.S[q], 2
            for m, c in enumerate(cs[1:1 + n_ctx]):
                cut = b.end[c]
                if r.random() < self.pcut:
                    T80c = b.T[c, -1]; cut = min(cut, (T80c if np.isfinite(T80c) else cut) * r.uniform(0.4, 1.2))
                tok[j, 1 + m] = self.row(c, cut, None, drop)[0]; stat[j, 1 + m] = b.S[c]; role[j, 1 + m] = 1
        return tok, stat, role, Y, K


# ------------------------------------------------------------------ GPU task sampler (same distribution as Sampler2)
class GPUSampler:
    """Vectorised Sampler2 on the GPU: whole batches of (query + up to C_max-1 context cells) built with tensor ops,
    so large batches are not limited by Python / CPU. Same task distribution as Sampler2.sample.

    Options (the defaults give the plain sampler):
      q_strict     strict query row, identical to Sampler2(q_strict=True).row (see Sampler2.__init__).
      ep_mix       (p_any, p_same, p_diff) mix of same-design episodes: unrestricted context / context only from cells of
                   the task with the query's protocol (L1 protocol distance < p_tol_same) / only cells with
                   a different protocol (distance >= p_tol_diff). Restricted episodes whose drawn task has
                   no eligible context cell are re-drawn (new group / query, max 20 rounds), else run unrestricted.
                   None or (1, 0, 0) = unrestricted. p_dod_w adds |dDoD| to the distance (proto_vec).
      p_fdrop_col  (NF,) extra per-column dropout probability (whole column of a cell, all tokens), drawn per task (all
                   cells of a task lose the same columns, like a lab that does not log the quantity); per cell in
                   cross-design episodes. fdrop_static also blanks the static counterpart (FEAT2STAT).
    """
    def __init__(self, bank, device="cuda", seed=0, C_max=7, p_zero=0.15, p_cut=0.5, p_fdrop=0.15,
                 q_strict=False, ep_mix=None, p_tol_same=0.08, p_tol_diff=0.25, p_dod_w=0.0, p_fdrop_col=None,
                 fdrop_static=True, cut_lo=0.4, cut_hi=1.2):
        d = device; f = lambda a, dt=torch.float32: torch.as_tensor(np.asarray(a), device=d, dtype=dt)
        self.cut_lo, self.cut_hi = float(cut_lo), float(cut_hi)
        # task sampling weights: exp(mean cell outcome log-weight of the task), clipped; uniform without bank.lw
        lw = getattr(bank, "lw", None)
        gw = np.ones(len(bank.groups)) if lw is None else np.clip(np.exp([float(np.mean(lw[g])) for g in bank.groups]), 0.05, 20.0)
        self.gw = f(gw / gw.sum())
        self.dev, self.C, self.p0, self.pcut, self.pdrop = d, C_max, p_zero, p_cut, p_fdrop
        self.g = torch.Generator(device=d).manual_seed(seed)
        self.T = f(bank.T); self.end = f(bank.end); self.FL = f(bank.FL, torch.float16); self.FT = f(bank.FT, torch.float16); self.S = f(bank.S)
        self.FC = f(bank.FC, torch.float16); self.off = f(bank.off, torch.long)
        cell_of = np.repeat(np.arange(len(bank.off) - 1), np.diff(bank.off))
        self.key = f(cell_of.astype(np.float64) * 1e6 + np.asarray(bank.EC, np.float64), torch.float64)
        sizes = np.array([len(g) for g in bank.groups]); gmax = sizes.max()
        G = np.full((len(bank.groups), gmax), -1, np.int64)
        for k, g in enumerate(bank.groups): G[k, :len(g)] = g
        self.G, self.gs = f(G, torch.long), f(sizes, torch.long)
        self.times = f(np.log1p(np.array(TIMES, np.float32))); self.TIMES = f(np.array(TIMES, np.float32))
        # ---- options
        self.qstrict = bool(q_strict)
        if self.qstrict:
            self.EC = f(bank.EC)
        self.mix = None
        if ep_mix is not None:
            m = np.asarray(ep_mix, float); m = m / m.sum()
            if not np.allclose(m, [1.0, 0.0, 0.0]):
                self.mix = (float(m[0]), float(m[0] + m[1]))
                self.P = f(proto_vec(bank.S, p_dod_w)); self.tol_s, self.tol_d = float(p_tol_same), float(p_tol_diff)
        self.pcol = None if p_fdrop_col is None or not np.any(np.asarray(p_fdrop_col) > 0) else f(p_fdrop_col)
        self.fdrop_static = bool(fdrop_static)
        self.stats = {}                                     # realised episode-mode counts of the last batch

    def _rand(self, *s): return torch.rand(*s, generator=self.g, device=self.dev)

    def _feat_at(self, i, h):
        k = torch.searchsorted(self.key, i.double() * 1e6 + h.double() * 1.0001) - 1
        ok = k >= self.off[i]
        out = self.FC[k.clamp(min=0)].float(); out[~ok] = float("nan"); return out

    def _strict_q(self, i, h):
        """q_strict for query cells i (B,) at h (B,): reached (B,NL) and level features (B,NL,NF); = Sampler2._strict_q."""
        T = self.T[i].double(); hd = h.double(); lo = self.off[i]; n = len(self.key)
        k = torch.searchsorted(self.key, i.double() * 1e6 + hd * 1.0001) - 1            # last stored cycle <= h
        ok = k >= lo
        e_last = torch.where(ok, self.EC[k.clamp(min=0)].double(), torch.full_like(hd, -1.0))
        reach = ok[:, None] & torch.isfinite(T) & (T <= hd[:, None]) & (T <= e_last[:, None])
        Tz = T.nan_to_num(0.0); EC = lambda j: self.EC[j.clamp(0, n - 1)].double()
        j = torch.searchsorted(self.key, i.double()[:, None] * 1e6 + Tz)                  # first stored cycle >= T
        j = torch.where((j - 1 >= lo[:, None]) & (EC(j - 1) >= Tz), j - 1, j)             # exact float32 correction of
        j = torch.where((EC(j) < Tz) & (j + 1 <= k[:, None]), j + 1, j)                   # the float64 key rounding
        j = torch.minimum(j, k[:, None]).clamp(min=0)
        j0 = torch.maximum(j - 1, lo[:, None])
        lt = torch.log1p(Tz)
        src = torch.where((torch.log1p(EC(j0)) - lt).abs() <= (torch.log1p(EC(j)) - lt).abs(), j0, j)
        return reach, self.FC[src.clamp(0, n - 1)].float()

    def _rows(self, idx, lim, is_q, h, cut):
        """idx (B,C) cells; lim (B,C) observation limit; is_q (B,C) bool; h (B,) query time; cut (B,C) end of record."""
        B, C = idx.shape; dev = self.dev
        tok = torch.zeros(B, C, P_TOK - 1, NF + 5, device=dev)
        oh = lambda k: torch.nn.functional.one_hot(torch.as_tensor(k, device=dev), 4).float()
        # time snapshots
        seen_t = self.TIMES[None, None, :] <= lim[..., None]                                   # (B,C,NT)
        ft = self.FT[idx].float()
        tok[:, :, :NT, :NF] = torch.where(seen_t[..., None], ft, torch.full_like(ft, float("nan")))
        tok[:, :, :NT, NF] = torch.where(seen_t, self.times.expand(B, C, NT), torch.zeros(1, device=dev))
        tok[:, :, :NT, NF + 1:] = torch.where(seen_t[..., None], oh(OBS), oh(MISS))
        # level tokens
        T = self.T[idx]                                                                       # (B,C,NL)
        obs = torch.isfinite(T) & (T <= lim[..., None])
        fl = self.FL[idx].float()
        if self.qstrict:                                                                      # query row (column 0)
            reach, flq = self._strict_q(idx[:, 0], h)
            obs[:, 0] = reach
            fl[:, 0] = torch.where(reach[..., None], flq, fl[:, 0])
        tok[:, :, NT:NT + NL, :NF] = torch.where(obs[..., None], fl, torch.full_like(fl, float("nan")))
        cens_e = torch.log1p(lim)[..., None].expand_as(T)
        tok[:, :, NT:NT + NL, NF] = torch.where(obs, torch.log1p(T.nan_to_num(0)), torch.where(is_q[..., None], torch.zeros_like(T), cens_e))
        st = torch.where(obs, OBS, torch.where(is_q[..., None], UNK, CENS))
        tok[:, :, NT:NT + NL, NF + 1:] = torch.nn.functional.one_hot(st, 4).float()
        # now token (query only)
        n = P_TOK - 2
        fa = self._feat_at(idx[:, 0], h)
        tok[:, :, n, :NF] = float("nan"); tok[:, :, n, NF + 1:] = oh(MISS)
        tok[:, 0, n, :NF] = fa; tok[:, 0, n, NF] = torch.log1p(h); tok[:, 0, n, NF + 1:] = oh(OBS)
        # targets for the query row
        Tq = T[:, 0]; cq = cut[:, 0]
        unk = ~obs[:, 0]
        exact = unk & torch.isfinite(Tq) & (Tq <= cq[:, None])
        y = torch.where(exact, torch.log(Tq.nan_to_num(1.0) / h[:, None]), torch.log(torch.maximum(cq, h * 1.0001) / h)[:, None].expand_as(Tq))
        if self.qstrict:                                    # crossed in (last stored cycle, h]: target 0
            y = y.clamp(min=0)
        kind = torch.where(exact, 1, torch.where(unk, 2, 0))
        y = torch.where(unk, y, torch.zeros_like(y))
        return tok, y, kind

    # ---- episode construction
    def _elig(self, perm, mode):
        """(B,gmax) members usable as context under the episode mode (0 any, 1 same protocol, 2 different protocol)."""
        P = self.P[perm.clamp(min=0)]; dist = (P - P[:, :1]).abs().sum(-1)
        e = torch.where(mode[:, None] == 1, dist < self.tol_s, torch.where(mode[:, None] == 2, dist >= self.tol_d, torch.ones_like(dist, dtype=torch.bool)))
        e = e & (perm >= 0); e[:, 0] = False
        return e

    def _draw(self, B, exempt=None):
        """Group gi, member order perm (query = perm[:,0]), query horizon cap hmax and the usable group size gsz.
        With ep_mix: restricted episodes keep only eligible members (others -> -1, eligible first)."""
        mode = None
        if self.mix is not None:
            u = self._rand(B); mode = (u >= self.mix[0]).long() + (u >= self.mix[1]).long()
            if exempt is not None:
                mode = torch.where(exempt, torch.zeros_like(mode), mode)
        gi = torch.multinomial(self.gw, B, replacement=True, generator=self.g)
        for _ in range(20):
            keys = self._rand(B, self.G.shape[1]); keys[self.G[gi] < 0] = 2.0
            perm = self.G[gi].gather(1, keys.argsort(1))
            q = perm[:, 0]; T80 = self.T[q, -1]; end = self.end[q]
            hmax = 0.95 * torch.minimum(torch.where(torch.isfinite(T80), T80, end), end)
            bad = ~(hmax > 4)
            if mode is not None:
                elig = self._elig(perm, mode); bad = bad | ((mode > 0) & ~elig.any(1))
            if not bad.any(): break
            gi = torch.where(bad, torch.multinomial(self.gw, B, replacement=True, generator=self.g), gi)
        gsz = self.gs[gi]
        if mode is not None:
            req = mode.clone()
            none = (mode > 0) & ~elig.any(1)
            mode = torch.where(none, torch.zeros_like(mode), mode)
            elig = self._elig(perm, mode)
            rank = torch.where(elig, 1, 2); rank[:, 0] = 0
            o = rank.argsort(dim=1, stable=True)
            perm = torch.where(rank.gather(1, o) < 2, perm.gather(1, o), torch.full_like(perm, -1))
            gsz = torch.where(mode > 0, 1 + elig.sum(1), gsz)
            self.stats = dict(any=int((mode == 0).sum()), same=int((mode == 1).sum()), diff=int((mode == 2).sum()),
                              fallback=int(none.sum()), requested_same=int((req == 1).sum()), requested_diff=int((req == 2).sum()))
        return gi, perm, perm[:, 0], hmax, gsz

    def _col_drop(self, tok, stat, per_cell=None):
        B, C = tok.shape[:2]
        dc = self._rand(B, C, NF) < self.pcol
        task = dc[:, :1].expand(B, C, NF)
        dc = task if per_cell is None else torch.where(per_cell[:, None, None], dc, task)
        tok[..., :NF] = torch.where(dc[:, :, None, :], torch.full_like(tok[..., :NF], float("nan")), tok[..., :NF])
        if self.fdrop_static:
            for fc, sc in FEAT2STAT.items():
                stat[..., sc] = torch.where(dc[..., fc], torch.full_like(stat[..., sc], float("nan")), stat[..., sc])
        return tok, stat

    def _finish(self, B, idx_raw, n_ctx, h, per_cell=None):
        """Zero-context draw, truncation of context records, rows, feature dropout, roles and padding."""
        dev, C = self.dev, self.C
        n_ctx = torch.where(self._rand(B) < self.p0, torch.zeros_like(n_ctx), n_ctx)
        cols = torch.arange(C, device=dev)[None]
        valid = (cols == 0) | (cols <= n_ctx[:, None])
        idx = torch.where(valid & (idx_raw >= 0), idx_raw, idx_raw[:, :1].expand(-1, C))     # pads point at the query (masked below)
        endc = self.end[idx]; T80c = self.T[idx, -1]
        cutc = torch.where(self._rand(B, C) < self.pcut,
                           torch.minimum(endc, torch.where(torch.isfinite(T80c), T80c, endc) * (self.cut_lo + (self.cut_hi - self.cut_lo) * self._rand(B, C))), endc)
        cut = torch.where(cols == 0, endc, cutc)
        is_q = (cols == 0).expand(B, C)
        lim = torch.where(is_q, h[:, None].expand(B, C), cut)
        tok, y, kind = self._rows(idx, lim, is_q, h, cut)
        # feature dropout (same columns for all cells of a task, half of the tasks)
        drop = (self._rand(B, NF) < self.pdrop) & (self._rand(B, 1) < 0.5)
        tok[..., :NF] = torch.where(drop[:, None, None, :], torch.full_like(tok[..., :NF], float("nan")), tok[..., :NF])
        role = torch.where(cols == 0, 2, torch.where(valid, 1, 0)).expand(B, C).clone()
        tok[role == 0] = 0.0; tok[..., :NF][role == 0] = float("nan")
        stat = self.S[idx].clone(); stat[role == 0] = float("nan")
        if self.pcol is not None:
            tok, stat = self._col_drop(tok, stat, per_cell)
            tok[..., :NF][role == 0] = float("nan"); stat[role == 0] = float("nan")
        return tok, stat, role, y, kind

    def sample(self, B):
        dev = self.dev; C = self.C
        # group + random member order, rejection on the query's usable horizon
        gi, perm, q, hmax, gsz = self._draw(B)
        hmax = hmax.clamp(min=4.0001)
        h = torch.exp(np.log(3.0) + self._rand(B) * (torch.log(hmax) - np.log(3.0)))
        nmax = torch.minimum(torch.full_like(gsz, C - 1), gsz - 1)
        n_ctx = 1 + (self._rand(B) * nmax).long()
        n_ctx = torch.minimum(n_ctx, nmax)
        idx = perm[:, :C] if perm.shape[1] >= C else torch.cat([perm, torch.full((B, C - perm.shape[1]), -1, device=dev, dtype=torch.long)], 1)
        return self._finish(B, idx, n_ctx, h)
