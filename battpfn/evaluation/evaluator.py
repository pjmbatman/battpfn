"""One evaluation episode: a query cell observed up to the prediction start h, with k reference cells.

mode "icl"  BattPFN and the General PFN: the k reference cells are read in context, no retraining.
mode "sup"  real-data foundation model: k = 0 -> the pretrained model as is; k > 0 -> a copy fine-tuned on the k
            reference cells (fixed setting), then the query is predicted without context.
The episodes (query cells, prediction starts, reference cells, scored points) are identical for every model.
"""
import contextlib, copy, os, time, zlib
import numpy as np
import torch

from ..cells import horizons_hset
from ..features import soh_anchor
from ..model import PFN, Bank, Sampler2, NL, P_TOK
from ..tokens import NF, NS, cell_table
from .decode import eol, crossing_cdf_grid, soh_quantiles, crps_bar, crps_bar_cens

H_SET = (10.0, 20.0, 50.0, 100.0)          # fixed prediction starts (EFC), the same for every cell
QL = tuple(np.round(np.arange(0.05, 0.951, 0.05), 2))   # 19 quantile levels for the CRPS


def default_device():
    return os.environ.get("BATTPFN_DEVICE", "cuda" if torch.cuda.is_available() else "cpu")


def load_model(path, device=None):
    """Load a BattPFN-format checkpoint ({'state', 'cfg', ...}); returns (model, cfg)."""
    device = device or default_device()
    ck = torch.load(path, map_location=device, weights_only=False)
    st = ck["state"]
    norm = {k: st[k] for k in ("f_med", "f_iqr", "s_med", "s_iqr", "e_med", "e_iqr")}
    n_rel = st["rel.weight"].shape[0] if "rel.weight" in st else 0
    d = st["role.weight"].shape[1]; L = len({k.split(".")[1] for k in st if k.startswith("layers.")})
    m = PFN(st["borders"], norm, d=d, L=L, n_rel=n_rel).to(device); m.load_state_dict(st); m.eval()
    cfg = ck.get("cfg", {}) or {}
    m.cens_tail = bool(cfg.get("cens_tail", False))          # fine-tuning loss = the model's training loss
    return m, cfg


def eval_horizons(cell, h_set=H_SET):
    """Accepted prediction starts of a cell (indices of the last stored cycle with EFC <= h); stores the nominal h."""
    cv = {"efc": cell["cyc"]["efc"], "soh": cell["cyc"]["soh"], "qc_ok": cell["cyc"].get("qc_ok"),
          "soh_base": cell["cyc"].get("soh_base")}
    hs = horizons_hset({"cyc": cv}, h_set)
    cell["cyc"]["_hnom"] = {j: e for e, j in hs}
    return [j for _, j in hs]


def finetune(model0, smp, ctx, rng, lr, steps, batch=32, device=None):
    """Supervised fine-tuning of a copy of model0 on the reference cells ctx: each task is one reference cell observed at
    h ~ logU(3, 0.95 min(T80, end)) with its later record as targets; feature dropout as in pretraining (half of the
    tasks, 15 % of the columns). AdamW, weight decay 0.01, gradient clipping 1.0."""
    device = device or default_device()
    b = smp.b
    hmax = {c: 0.95 * min(b.T[c, -1] if np.isfinite(b.T[c, -1]) else b.end[c], b.end[c]) for c in ctx}
    usable = [c for c in ctx if hmax[c] > 4]
    if not usable or steps <= 0:
        return model0
    m = copy.deepcopy(model0); m.train()
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=0.01)
    for _ in range(steps):
        tok = np.zeros((batch, 1, P_TOK - 1, NF + 5), np.float32); stat = np.zeros((batch, 1, NS), np.float32)
        Y = np.zeros((batch, NL), np.float32); K = np.zeros((batch, NL), np.int64)
        for j in range(batch):
            q = usable[rng.integers(len(usable))]
            h = float(np.exp(rng.uniform(np.log(3.0), np.log(hmax[q]))))
            t, y, k = smp.row(q, b.end[q], h)
            if rng.random() < 0.5:
                drop = np.where(rng.random(NF) < 0.15)[0]; t[:, :NF][..., drop] = np.nan
            tok[j, 0], stat[j, 0], Y[j], K[j] = t, b.S[q], y, k
        T_ = lambda a: torch.as_tensor(a, device=device)
        role = torch.full((batch, 1), 2, dtype=torch.long, device=device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
            lg = m(T_(tok), T_(stat), role)
        loss = m.loss(lg, T_(Y), T_(K))
        opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
    m.eval()
    return m


class Evaluator:
    def __init__(self, model, cells, mode="icl", ft=None, want=None, q_strict_ft=False, h_set=H_SET, h_keep=None,
                 ft_seed=0, device=None):
        """mode 'icl' (references in context) or 'sup' (k = 0 as is, k > 0 fine-tuned copy, no context).
        ft = dict(lr, steps, batch) for mode 'sup'. want(base) -> bool selects the episodes to evaluate.
        h_set: the prediction starts that define the accepted starts of a cell (always the paper's four); h_keep: the
        starts evaluated (None = all of h_set). ft_seed: fine-tuning seed (0 = the paper's main runs; 1, 2 = the
        repeated fine-tuning of the instability check)."""
        self.model, self.cells, self.h_set = model, cells, tuple(h_set)
        self.h_keep = None if h_keep is None else {float(h) for h in h_keep}
        self.ft_seed = int(ft_seed)
        self.device = device or default_device()
        self.bank = Bank([cell_table(c) for c in cells]); self.smp = Sampler2(self.bank)
        self.smp_ft = Sampler2(self.bank, q_strict=q_strict_ft)
        self.mode, self.ft = mode, ft or {}
        self.want = want or (lambda base: True)
        self.cur_rel = 0
        self._ft_key, self._ft_model, self.n_ft, self.t_ft = None, None, 0, 0.0

    def horizons(self, qi):
        js = eval_horizons(self.cells[qi], self.h_set)
        if self.h_keep is None: return js
        return [j for j in js if float(self.cells[qi]["cyc"]["_hnom"][j]) in self.h_keep]

    def model_for(self, base, ctx, salt):
        """(model, in-context reference indices) for one episode. salt: the use case's fixed RNG tag."""
        if self.mode == "icl" or len(ctx) == 0:
            return self.model, (list(ctx) if self.mode == "icl" else [])
        key = (base["part"], base["group"], base["rep"], base["k"], tuple(int(c) for c in ctx))
        if key != self._ft_key:                  # one fine-tuned copy per (group, rep, k) and reference set
            s = zlib.crc32(f"{salt}|{key[1]}|{'|'.join(base['ctx'])}".encode())
            rng = np.random.default_rng([s, int(base["rep"]), int(base["k"])] + ([self.ft_seed] if self.ft_seed else []))
            if self.ft_seed:
                torch.manual_seed(self.ft_seed * 100003 + s % 100003)
            t0 = time.time()
            self._ft_model = finetune(self.model, self.smp_ft, [int(c) for c in ctx], rng,
                                      self.ft["lr"], self.ft["steps"], self.ft.get("batch", 32), self.device)
            self._ft_key = key; self.n_ft += 1; self.t_ft += time.time() - t0
        return self._ft_model, []

    def predict_logits(self, qi, ctx, h, model=None):
        """Logits (NL, NB) of the query qi observed up to h with the reference cells ctx in context."""
        bank, smp, dev = self.bank, self.smp, self.device
        model = self.model if model is None else model
        C = 1 + len(ctx)
        tq = smp.row(qi, bank.end[qi], h)[0]
        tok = np.zeros((1, C, *tq.shape), np.float32); stat = np.zeros((1, C, bank.S.shape[1]), np.float32)
        role = np.zeros((1, C), np.int64)
        tok[0, 0], stat[0, 0], role[0, 0] = tq, bank.S[qi], 2
        for m_, c in enumerate(ctx):
            tok[0, 1 + m_] = smp.row(c, bank.end[c], None)[0]; stat[0, 1 + m_] = bank.S[c]; role[0, 1 + m_] = 1
        ac = torch.autocast("cuda", dtype=torch.bfloat16) if dev == "cuda" else contextlib.nullcontext()
        with torch.no_grad(), ac:
            rel = None
            if getattr(model, "rel", None) is not None:
                rel = torch.where(torch.as_tensor(role, device=dev) == 1, int(self.cur_rel), 0)
            lg = model(*(torch.as_tensor(a, device=dev) for a in (tok, stat, role)), rel)[0].float()
        return lg

    def episode(self, qi, ctx, jh, model=None, in_ctx=None):
        """Scores of one (query, references, prediction start) episode; None if not scorable.
        ctx = the episode's reference cells; in_ctx = the cells given in context (default ctx)."""
        cells, bank, dev = self.cells, self.bank, self.device
        model = self.model if model is None else model
        ctx = ctx if in_ctx is None else in_ctx
        q = cells[qi]; cy = q["cyc"]; lbl, lbl_all = cy["soh"], cy["soh_all"]
        h = float(cy["_hnom"][jh])
        if not h > 0: return None
        k_idx = np.arange(jh + 1, len(cy["efc"])); k_idx = k_idx[np.isfinite(lbl[k_idx])]
        if not len(k_idx): return None
        true_eol = eol(cy["efc_all"], lbl_all)
        anchor = soh_anchor(cy["soh"], jh)
        st_all = lbl[k_idx]; efc_all_k = cy["efc"][k_idx]
        inside = (st_all >= 0.8) & (~np.isfinite(true_eol) | (efc_all_k <= true_eol))
        if not inside.any(): return None
        st = st_all[inside]; efc_k = efc_all_k[inside]
        lg = self.predict_logits(qi, ctx, h, model)
        with torch.no_grad():
            T_obs = bank.T[qi]; seen = np.isfinite(T_obs) & (T_obs <= h)
            tt = torch.as_tensor(np.log(np.maximum(efc_k, h * 1.0001) / h), device=dev, dtype=torch.float32)
            Pk = model.cdf(lg[None, :, :].expand(len(efc_k), -1, -1), tt[:, None].expand(-1, NL)).cpu().numpy()
            Pk[:, seen] = 1.0
            Pk = np.minimum.accumulate(Pk, axis=1)
            tg, Fg = crossing_cdf_grid(model, lg, h, seen)
            q4 = soh_quantiles(Pk, efc_k, h, anchor, tg, Fg, (0.1, 0.5, 0.9))
            qy = model.quantiles(lg[-1:], (0.1, 0.5, 0.9))[0].cpu().numpy()
            Q19 = soh_quantiles(Pk, efc_k, h, anchor, tg, Fg, QL)
            eq19 = model.quantiles(lg[-1:], QL)[0].cpu().numpy()
        T80q = h * np.exp(qy) if not seen[-1] else np.array([T_obs[-1]] * 3)
        above = st > anchor
        r = dict(h=h, anchor=anchor, npt=int(len(st)), n_above=int(above.sum()))
        lo, med, hi = q4[:, 0], q4[:, 1], q4[:, 2]
        err = med - st; cov = (st >= lo) & (st <= hi)
        r["pfn_mae"] = float(np.mean(np.abs(err))); r["bias"] = float(np.mean(err))
        r["cov80"] = float(np.mean(cov)); r["width80"] = float(np.mean(hi - lo))
        r["sae_above"] = float(np.sum(np.abs(err)[above])); r["sae_below"] = float(np.sum(np.abs(err)[~above]))
        r["ncov_above"] = int(cov[above].sum()); r["ncov_below"] = int(cov[~above].sum())
        r["eol_pred"] = float(T80q[1]) if np.isfinite(T80q[1]) else None
        # SOH CRPS: quantile-score approximation (19 levels) averaged over the scored future points; PIT histogram
        al = np.asarray(QL)[None, :]; Qs = Q19
        u = st[:, None] - Qs
        r["crps_soh"] = float(np.mean(2 * np.mean(np.maximum(al * u, (al - 1) * u), 1)))
        # irreversible degradation envelope label: running minimum of the label from the start of the record, read at the
        # same scored points (the quantity the model is trained to predict); fields env_*
        ea, la = np.asarray(cy["efc_all"], float), np.asarray(lbl_all, float)
        ok = np.isfinite(ea) & np.isfinite(la); ea, lm = ea[ok], np.minimum.accumulate(la[ok])
        j = np.searchsorted(ea, efc_k, side="right") - 1
        se = np.where(j >= 0, lm[np.clip(j, 0, len(lm) - 1)], st)
        ee = q4[:, 1] - se; ecov = (se >= q4[:, 0]) & (se <= q4[:, 2]); eab = se > anchor
        r["env_pfn_mae"] = float(np.mean(np.abs(ee))); r["env_bias"] = float(np.mean(ee))
        r["env_cov80"] = float(np.mean(ecov)); r["env_width80"] = r["width80"]
        r["env_sae_above"] = float(np.sum(np.abs(ee)[eab])); r["env_sae_below"] = float(np.sum(np.abs(ee)[~eab]))
        r["env_n_above"] = int(eab.sum()); r["env_lbl_gap"] = float(np.mean(st - se))
        ue = se[:, None] - Qs
        r["env_crps_soh"] = float(np.mean(2 * np.mean(np.maximum(al * ue, (al - 1) * ue), 1)))
        pit = np.clip((Qs < st[:, None]).mean(1) + 0.025, 0, 0.999)
        r["pit_soh"] = np.bincount((pit * 10).astype(int), minlength=10).tolist()
        eol_ok = bool(np.isfinite(true_eol) and true_eol > h)
        r["crps_eol"] = r["pit_eol"] = None
        if eol_ok and not seen[-1]:                          # log-EOL CRPS (quantile score) and PIT from the model CDF
            y = np.log(true_eol / h); u = y - eq19
            r["crps_eol"] = float(2 * np.mean(np.maximum(np.asarray(QL) * u, (np.asarray(QL) - 1) * u)))
            with torch.no_grad():
                r["pit_eol"] = float(model.cdf(lg[-1:], torch.tensor([y], device=dev, dtype=torch.float32))[0])
        r["true_eol"] = float(true_eol) if np.isfinite(true_eol) else None
        r["eol_ape"] = float(abs(T80q[1] - true_eol) / true_eol) if eol_ok else None
        r["eol_cov80"] = float(T80q[0] <= true_eol <= T80q[2]) if eol_ok else None
        r["eol_w80"] = float(np.log(T80q[2] / T80q[0])) if np.all(np.isfinite(T80q)) and T80q[0] > 0 else None
        r["eol_lerr"] = float(np.log(true_eol / T80q[1])) if eol_ok and T80q[1] > 0 else None
        # censoring-aware EOL fields, y = log(T80 / h):
        #   eol_lq19       19 quantiles (0.05 ... 0.95) of y
        #   crps_eol_x     exact CRPS of y from the model's bar CDF (labelled rows)
        #   eol_c, eol_Fc  censored rows (record ends above SOH 0.8 at c > h): c and F(log(c / h))
        #   crps_eol_cens  censored CRPS int_{-inf}^{log(c/h)} F(z)^2 dz
        r["eol_lq19"] = r["crps_eol_x"] = r["eol_c"] = r["eol_Fc"] = r["crps_eol_cens"] = None
        if not seen[-1] and getattr(model, "borders", None) is not None:
            r["eol_lq19"] = [round(float(v), 5) for v in eq19]
            pe = lg[-1].float().softmax(-1).cpu().numpy(); be = model.borders.float().cpu().numpy()
            if eol_ok:
                r["crps_eol_x"] = crps_bar(be, pe, float(np.log(true_eol / h)))
            elif not np.isfinite(true_eol):
                fin = np.isfinite(lbl_all) & np.isfinite(cy["efc_all"])
                c_end = float(np.asarray(cy["efc_all"])[fin][-1]) if fin.any() else np.nan
                if c_end > h:
                    yc = float(np.log(c_end / h))
                    with torch.no_grad():
                        r["eol_Fc"] = float(model.cdf(lg[-1:], torch.tensor([yc], device=dev, dtype=torch.float32))[0])
                    r["eol_c"] = c_end
                    r["crps_eol_cens"] = crps_bar_cens(be, pe, yc)
        return r
