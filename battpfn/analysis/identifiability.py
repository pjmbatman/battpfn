"""Is the forecast width identifiability? The three measures of Fig 8 c and ESI Figs S5 and S6, from the evaluation records.

Reference configurations (classes), assigned from the test conditions only, never from outcomes:
  query_only       k = 0
  one_other        the references share one test condition, different from the query's (formation change: the references
                   are always cells of the other formation process)
  one_sided        two or more reference conditions, none at the query's, all on one side of it on at least one axis
  bracketing       two or more reference conditions, none at the query's, on both sides of it
  same_condition   at least one reference at the query's condition (manufacturing variation: always)
Conditions as the model reads them (its static inputs, after the C-rate input correction): temperatures differing by
more than 0.5 K; current: charge or discharge C-rate differing beyond 8 % + 0.03 C. The theory order of the remaining
width is query_only > one_other > one_sided > bracketing >= same_condition (Table 3).

Rows: current and temperature change from the random draws of eligible references (records current_random /
temperature_random; query cells with at least four eligible references, k = 0, 1, 2, 4), manufacturing variation and
formation change from their records (same panel). Instability uses the identifiable reference sets (records current /
temperature, k = 2 and 4), the repeated draws of manufacturing variation and formation change, and the foundation model
fine-tuned with fine-tuning seeds 0, 1 and 2.

Measures (eqn 7 of the paper):
  (i)   information response: 80 % lifetime range ln(EOL90 / EOL10) per class (design-balanced mean), its Spearman rank
        correlation with the theory order and the ratio query_only / narrowest class
  (ii)  overconfidence: zeta = |ln(EOL50 / EOL_meas)| / (ln(EOL90 / EOL10) / 2); shares zeta > 1 (0.20 for an honest
        interval) and zeta > 2
  (iii) instability: psi = SD(ln EOL50) / (ln(EOL90 / EOL10) / 2) over choices that carry no information (another equally
        eligible reference set, another fine-tuning seed); per task (query, start, k), weighted median over tasks
Estimators: design-balanced mean with the two-stage cluster bootstrap (B = 2,000, seed 0); pooled over use cases = mean of
the use-case estimates with the mean of their bootstrap draws; medians = weighted medians with design-balanced weights,
equal weight per use case, and the same bootstrap.

    python -m battpfn.analysis.identifiability [--records data/records] [--h 10]   ->  <out>/identifiability_h10.json
"""
import argparse, glob, json, os

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from .. import paths
from ..data.registry import build_registry, _close
from ..summary.estimator import boot_draws, panel_rows, B_BOOT

MODELS = ("battpfn", "general_pfn", "foundation_model")
CASES = ("manufacturing", "formation", "current", "temperature")
CLASSES = ("query_only", "one_other", "one_sided", "bracketing", "same_condition")
RANK = {c: r for c, r in zip(CLASSES, (5, 4, 3, 2, 1))}       # theory order of the remaining width
NUM = ("env_crps_soh", "crps_eol", "eol_cov80", "eol_w80", "eol_lerr", "eol_pred", "h", "kmax", "k", "rep", "jh")


# ------------------------------------------------------------------------------------------------ classes
def _distinct(vals, eq):
    reps = []
    for v in vals:
        if not any(eq(v, r) for r in reps): reps.append(v)
    return reps


def reference_class(meta, case, q, ctx):
    """Class of the reference set ctx (cell names) of query q; meta = {name: cell meta} after the C-rate correction."""
    if not len(ctx): return "query_only"
    if case == "manufacturing": return "same_condition"
    if case == "formation": return "one_other"
    if case == "temperature":
        tq = meta[q]["T_amb_K"] - 273.15; tr = [meta[c]["T_amb_K"] - 273.15 for c in ctx]
        reps = _distinct(tr, lambda a, b: abs(a - b) <= 0.5)
        if any(abs(t - tq) <= 0.5 for t in tr): return "same_condition"
        dist = [t for t in reps if abs(t - tq) > 0.5]
        if len(dist) == 1: return "one_other"
        return "bracketing" if min(dist) < tq < max(dist) else "one_sided"
    q2 = (meta[q]["c_ch"], meta[q]["c_dis"])
    r2 = [(meta[c]["c_ch"], meta[c]["c_dis"]) for c in ctx]
    eq2 = lambda a, b: _close(a[0], b[0]) and _close(a[1], b[1])
    if any(eq2(r, q2) for r in r2): return "same_condition"
    dist = [r for r in _distinct(r2, eq2) if not eq2(r, q2)]
    if len(dist) == 1: return "one_other"
    axes = []
    for a in (0, 1):
        lo = any(r[a] < q2[a] and not _close(r[a], q2[a]) for r in dist)
        hi = any(r[a] > q2[a] and not _close(r[a], q2[a]) for r in dist)
        axes.append("br" if (lo and hi) else ("one" if (lo or hi) else "eq"))
    return "one_sided" if "one" in axes else "bracketing"


# ------------------------------------------------------------------------------------------------ rows
def load(path):
    d = pd.DataFrame(json.load(open(path))["rec"])
    for c in NUM:
        if c in d: d[c] = pd.to_numeric(d[c], errors="coerce")
    d["z"] = d.eol_lerr.abs() / (d.eol_w80 / 2)
    ok = d.crps_eol.notna() & d.z.notna()
    d["z1"] = np.where(ok, (d.z > 1).astype(float), np.nan)
    d["z2"] = np.where(ok, (d.z > 2).astype(float), np.nan)
    d["soh_crps"] = d.env_crps_soh
    return d


def class_rows(records, model, case, h, meta):
    """Panel rows (>= 4 eligible references, k = 0, 1, 2, 4) of one use case at start h with their class."""
    f = case if case in ("manufacturing", "formation") else f"{case}_random"
    d = load(os.path.join(records, "eval", f"{model}_s0", f"{f}.json"))
    d = d[d.h == h]
    d["case"] = case
    d = panel_rows(d, case, (0, 1, 2, 4))
    d["cls"] = [reference_class(meta, case, q, ctx) if k > 0 else "query_only" for q, ctx, k in zip(d.q, d.ctx, d.k)]
    return d


def _est(x, col):
    xx = x[np.isfinite(x[col].astype(float))]
    e, dr = boot_draws(x, col, B_BOOT)
    lo, hi = (float(np.percentile(dr, 2.5)), float(np.percentile(dr, 97.5))) if dr is not None else (np.nan, np.nan)
    return dict(est=e, lo=lo, hi=hi, nq=int(xx.q.nunique()), nd=int(xx.group.nunique()), nr=int(len(xx)), draws=dr)


def _strip(e):
    return {k: v for k, v in e.items() if k != "draws"}


def info_response(rows):
    """(i) and (ii) per model and use case, and pooled over the use cases that have each class (Fig 8 c)."""
    per, pooled, rank = {}, [], {}
    for m in MODELS:
        parts = {c: {} for c in CLASSES}
        for case in CASES:
            D = rows[(m, case)]; r = {}
            for cls in CLASSES:
                x = D[D.cls == cls]
                if cls == "query_only": x = x.drop_duplicates(["q", "jh"])
                if not len(x): continue
                r[cls] = {c: _est(x, c) for c in ("eol_w80", "z1", "z2", "eol_cov80")}
                parts[cls][case] = r[cls]
            cl = [c for c in CLASSES if c in r]
            w = [r[c]["eol_w80"]["est"] for c in cl]
            per[f"{m}|{case}"] = dict(
                classes={c: {k: _strip(v) for k, v in r[c].items()} for c in cl},
                rank_corr=float(spearmanr([RANK[c] for c in cl], w).correlation) if len(cl) >= 3 else None,
                ratio=float(np.exp(r["query_only"]["eol_w80"]["est"] - min(w))) if "query_only" in r else None)
        for cls in CLASSES:
            P = parts[cls]
            if not P: continue
            pl = {}
            for c in ("eol_w80", "z1", "z2", "eol_cov80"):
                dr = np.mean([P[k][c]["draws"] for k in P], axis=0)
                pl[c] = dict(est=float(np.mean([P[k][c]["est"] for k in P])), lo=float(np.percentile(dr, 2.5)),
                             hi=float(np.percentile(dr, 97.5)))
            pooled.append(dict(model=m, cls=cls, cases=list(P), range=float(np.exp(pl["eol_w80"]["est"])),
                               range_lo=float(np.exp(pl["eol_w80"]["lo"])), range_hi=float(np.exp(pl["eol_w80"]["hi"])),
                               log_range=pl["eol_w80"], zeta_gt_1=pl["z1"], zeta_gt_2=pl["z2"], eol_cov80=pl["eol_cov80"],
                               n_cells=sum(P[k]["eol_w80"]["nq"] for k in P), n_designs=sum(P[k]["eol_w80"]["nd"] for k in P),
                               n_rows=sum(P[k]["eol_w80"]["nr"] for k in P), n_eol_cells=sum(P[k]["z1"]["nq"] for k in P)))
        rs = [r for r in pooled if r["model"] == m]
        cl = [r["cls"] for r in rs]; wl = [r["log_range"]["est"] for r in rs]
        rank[m] = dict(rank_corr=float(spearmanr([RANK[c] for c in cl], wl).correlation),
                       ratio=float(np.exp(wl[cl.index("query_only")] - min(wl))), narrowest=cl[int(np.argmin(wl))])
    return per, pooled, rank


# ------------------------------------------------------------------------------------------------ instability
def bal_weights(x, B=B_BOOT, seed=0):
    """Design-balanced row weights (row -> query cell -> design -> mean over designs) and B two-stage cluster bootstrap
    weight vectors (designs resampled, then query cells within each design)."""
    x = x.reset_index(drop=True)
    G = list(dict.fromkeys(x.group)); nd = len(G)
    w0 = np.zeros(len(x)); W = np.zeros((B, len(x)))
    rng = np.random.default_rng(seed)
    gi = rng.integers(0, nd, (B, nd)); gc = np.stack([np.bincount(r, minlength=nd) for r in gi])
    gidx = x.groupby("group", sort=False).indices
    for j, g in enumerate(G):
        ig = gidx[g]; qv = x.q.values[ig]; Q = list(dict.fromkeys(qv)); nq = len(Q)
        qs = rng.integers(0, nq, (B, nq)); qc = np.stack([np.bincount(r, minlength=nq) for r in qs])
        for l, q in enumerate(Q):
            idx = ig[qv == q]; nr = len(idx)
            w0[idx] = 1.0 / (nd * nq * nr)
            W[:, idx] = (gc[:, j] / nd * qc[:, l] / nq / nr)[:, None]
    return w0, W


def _wmed(v, w):
    o = np.argsort(v); c = np.cumsum(w[o]); return float(v[o][np.searchsorted(c, 0.5 * c[-1])])


def weighted_medians(Ts, B=B_BOOT):
    """Weighted medians of s (median movement), hw (claimed half-width) and r = s / hw over the task tables Ts (one per
    use case, equal weight per use case, design-balanced within), with 95 % CIs; share of tasks with r > 1."""
    vals = {c: np.concatenate([T[c].values for T in Ts]) for c in ("s", "hw", "r")}
    w0, W = [], []
    for T in Ts:
        a, b = bal_weights(T.reset_index(drop=True), B, 0); w0.append(a / len(Ts)); W.append(b / len(Ts))
    w0 = np.concatenate(w0); W = np.concatenate(W, axis=1)
    out = {}
    for c, v in vals.items():
        dr = np.array([_wmed(v, W[b]) for b in range(B)])
        out[c] = dict(est=_wmed(v, w0), lo=float(np.percentile(dr, 2.5)), hi=float(np.percentile(dr, 97.5)))
    out["share_r_gt_1"] = float(w0 @ (vals["r"] > 1))
    out["tasks"] = int(sum(len(T) for T in Ts)); out["designs"] = int(sum(T.group.nunique() for T in Ts))
    return out


def _tasks(D, keys, n=None):
    """Per task (keys): s = SD of ln EOL50 over its rows (n rows required if given, else >= 2), hw = mean claimed
    half-width, r = s / hw. Reference swap: rows with a finite range only; seed test: every row with a median."""
    D = D[np.isfinite(D.eol_pred) & (D.eol_pred > 0) & (np.isfinite(D.eol_w80) if not n else True)]
    g = D.groupby(keys)
    sd = (lambda v: np.std(np.log(v), ddof=1) if len(v) == n else np.nan) if n else \
         (lambda v: np.std(np.log(v), ddof=1) if len(v) > 1 else np.nan)
    T = pd.DataFrame(dict(s=g.eol_pred.apply(sd), hw=g.eol_w80.mean() / 2)).reset_index().dropna()
    T["r"] = T.s / T.hw; T["r1"] = (T.r > 1).astype(float)
    return T


def swap_tasks(records, model, h, rows):
    """Reference swap: per (query, start, k) the spread of ln EOL50 over repetitions with equally qualified references."""
    out = {}
    for case in CASES:
        if case in ("manufacturing", "formation"):
            D = rows[(model, case)]
        else:
            D = load(os.path.join(records, "eval", f"{model}_s0", f"{case}.json")); D = D[D.h == h]
        out[case] = _tasks(D[D.k > 0], ["q", "jh", "k", "group"])
    return out


def seed_rows(records, case):
    paths_ = {0: [os.path.join(records, "eval", "foundation_model_s0", f"{case}.json")],
              1: [os.path.join(records, "finetune_seeds", "seed1", f"{case}.json")],
              2: [os.path.join(records, "finetune_seeds", "seed2", f"{case}.json")]}
    X = []
    for s, ps in paths_.items():
        d = pd.concat([load(p) for p in ps], ignore_index=True); d["seed"] = s
        X.append(d[(d.h == 10.0) & (d.k > 0) & (d.kmax == 4)])
    return pd.concat(X, ignore_index=True)


def instability(records, h, rows):
    res, swap = [], {}
    for m in MODELS:
        TT = swap_tasks(records, m, h, rows)
        for case in CASES:
            T = TT[case]
            swap[f"{m}|{case}"] = dict(tasks=int(len(T)), median_s=float(T.s.median()), median_hw=float(T.hw.median()),
                                       median_r=float(T.r.median()), share_r_gt_1=float(T.r1.mean()))
        for key, cs in [("pooled", CASES)] + [(c, (c,)) for c in CASES]:
            o = weighted_medians([TT[c] for c in cs])
            res.append(dict(kind="reference_swap", case=key, model=m, cases=list(cs),
                            per_case_tasks={c: int(len(TT[c])) for c in cs}, **o))
    seeds = {}
    if h == 10.0:
        ST, XA = {}, []
        for case in ("current", "temperature"):
            X = seed_rows(records, case)
            for k in (2, 4):
                x = X[X.k == k]
                T = _tasks(x, ["case", "q", "rep", "k", "jh", "group"], n=3); ST[(case, k)] = T
                sc = {s: (_strip(_est(x[x.seed == s], "soh_crps")), _strip(_est(x[x.seed == s], "crps_eol"))) for s in (0, 1, 2)}
                seeds[f"{case}|k{k}"] = dict(tasks=int(len(T)), median_s=float(T.s.median()), median_hw=float(T.hw.median()),
                                             median_r=float(T.r.median()), share_r_gt_1=float(T.r1.mean()),
                                             soh_crps={s: v[0] for s, v in sc.items()}, log_eol_crps={s: v[1] for s, v in sc.items()})
            XA.append(X)
        XA = pd.concat(XA, ignore_index=True)
        w = XA.pivot_table(index=["case", "q", "rep", "k", "jh", "group"], columns="seed", values="eol_pred")
        seeds["share_identical_medians"] = float((np.isclose(w[0], w[1]) & np.isclose(w[0], w[2])).mean())
        for k in (2, 4):
            for key, cs in [("pooled", ("current", "temperature")), ("current", ("current",)), ("temperature", ("temperature",))]:
                o = weighted_medians([ST[(c, k)] for c in cs])
                res.append(dict(kind="finetune_seed", case=key, k=k, model="foundation_model", cases=list(cs),
                                per_case_tasks={c: int(len(ST[(c, k)])) for c in cs}, **o))
    return res, swap, seeds


def run(records=None, h=10.0, real=None, log=print):
    records = str(records or paths.RECORDS)
    cells, info, _ = build_registry(real, rate_fix=True)
    meta = {c["meta"]["name"]: c["meta"] for c in cells}
    rows = {(m, c): class_rows(records, m, c, h, meta) for m in MODELS for c in CASES}
    per, pooled, rank = info_response(rows)
    inst, swap, seeds = instability(records, h, rows)
    log(f"h = {h:g}: {len(pooled)} pooled rows, {len(inst)} instability rows")
    return dict(h=h, per_use_case=per, pooled=pooled, rank=rank, reference_swap=swap, instability=inst,
                finetune_seed=seeds)


def main():
    ap = argparse.ArgumentParser(description="Identifiability measures (Fig 8 c, ESI Figs S5 and S6)")
    ap.add_argument("--records", default=str(paths.RECORDS))
    ap.add_argument("--real", default=None)
    ap.add_argument("--h", type=float, nargs="+", default=[10.0, 100.0])
    ap.add_argument("--out", default=str(paths.OUTPUTS / "analysis"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for h in a.h:
        J = run(a.records, h, a.real)
        p = os.path.join(a.out, f"identifiability_h{h:g}.json")
        json.dump(J, open(p, "w"), indent=1, default=float); print("wrote", p)


if __name__ == "__main__":
    main()
