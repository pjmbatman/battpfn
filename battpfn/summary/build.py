"""Summary of the evaluation records: every method on identical episodes, per use case and number of reference cells.

Input: evaluation records (battpfn.evaluation.run) of one or more methods and training seeds. For each panel (use case,
k grid) the episodes common to every method and seed are kept, the per-episode scores are averaged over seeds, and each
score is reported as a design-balanced mean with its 95 % CI (two-stage cluster bootstrap), together with the per-seed
estimates and the paired differences BattPFN - comparator on the same episodes. Every model is scored with its full
predictive distribution. The pooled panel weights the four use cases manufacturing variation, formation change, current
profile change and temperature change equally (mean of the four estimates; CI from the mean of their bootstrap draws),
at k = 0, 2, 4 (the identifiable reference sets of the current and temperature changes have no k = 1).

SOH label: 'env' (default, the paper) scores the SOH trajectory against the irreversible degradation envelope (running
minimum of the measured SOH from the start of the record, the quantity the model predicts); 'raw' against the measured
SOH. Interval width and all EOL scores do not depend on the label.
"""
import warnings
warnings.filterwarnings("ignore", message="Degrees of freedom <= 0")   # per-seed SD where a cell has one seed
import json, os, time
import numpy as np
import pandas as pd

from .estimator import (B_BOOT, boot, boot_draws, boot_median_draws, gb_mean, gb_median, panel_rows, add_derived)

METHODS = {  # id -> (label at k = 0, label at k > 0)
    "battpfn": ("BattPFN", "BattPFN"),
    "general_pfn": ("General PFN", "General PFN"),
    "foundation_model": ("Real-data foundation model (pretrained)", "Real-data foundation model (fine-tuned)"),
}
USE_CASES = ("manufacturing", "formation", "current", "temperature")
POOLED = USE_CASES
POOLED_KS = (0, 2, 4)
# panels: k <= 4 = query cells with a set of four reference cells (main table); k <= 2 = query cells with at least two
# eligible reference cells (Fig 4, bottom row)
PANELS = {"manufacturing": ((0, 1, 2), (0, 1, 2, 4)), "formation": ((0, 1, 2), (0, 1, 2, 4)),
          "current": ((0, 2), (0, 2, 4)), "temperature": ((0, 2), (0, 2, 4))}
PAIRED = (("d_crps_soh", "crps_soh"), ("d_crps_eol", "crps_eol"), ("d_mae", "pfn_mae"))
COLS = ["part", "case", "group", "family", "lab", "q", "rep", "k", "kmax", "jh", "h", "anchor",
        "pfn_mae", "cov80", "width80", "bias", "eol_ape", "crps_soh", "crps_eol", "eol_cov80", "eol_w80",
        "eol_lerr", "crps_eol_x", "crps_eol_cens", "eol_c", "eol_Fc"]
NUM = COLS[12:]
ENV_SWAP = ("pfn_mae", "bias", "cov80", "crps_soh")
METRICS = ["pfn_mae", "cov80", "width80", "bias", "pess", "eol_ape", "gain", "crps_soh", "crps_eol", "eol_cov80", "eol_w80",
           "eol_alerr", "crps_eol_x", "crps_eol_cens", "crps_eol_ca", "eol_cov_cens", "eol_cov_ca", "eol_cens_share",
           "eol_cens_beyond_q90"]
DERIVED = ["eol_alerr", "crps_eol_ca", "eol_cov_cens", "eol_cov_ca", "eol_cens_share", "eol_cens_beyond_q90"]
MEDIANS = (("eol_alerr_med", "eol_alerr"), ("eol_ape_med", "eol_ape"))


def frame(rec, soh_label="env", h=None):
    """DataFrame of record rows (optionally only prediction start h) with the scored SOH label."""
    df = pd.DataFrame(rec)
    if not len(df): return df
    if h is not None:
        df = df[df.h.astype(float) == float(h)].reset_index(drop=True)
    if soh_label == "env" and len(df):
        for c in ENV_SWAP:
            assert f"env_{c}" in df.columns and df[f"env_{c}"].notna().all(), f"records without env_{c}"
            df[c] = df[f"env_{c}"]
    df = df[[c for c in COLS if c in df]].copy()
    for c in NUM:
        if c in df: df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def load_runs(records_dir, methods, seeds, h=None, soh_label="env", log=print):
    """{method: {seed: DataFrame}} from the record files <records_dir>/<method>_s<seed>/<use case>.json of the use cases
    of the summary (manufacturing, formation, current, temperature)."""
    runs = {}
    for m in methods:
        for s in seeds:
            d = os.path.join(records_dir, f"{m}_s{s}")
            if not os.path.isdir(d): continue
            parts = []
            for f in USE_CASES:
                p = os.path.join(d, f"{f}.json")
                if os.path.exists(p):
                    x = frame(json.load(open(p))["rec"], soh_label, h)
                    if len(x): parts.append(x[x.case.isin(USE_CASES)])
            if parts:
                runs.setdefault(m, {})[s] = pd.concat(parts, ignore_index=True)
                log(f"  {m} seed {s}: {len(runs[m][s])} episodes")
    return runs


def seed_avg(ds):
    """Average the per-episode scores over seeds (episodes matched by k and key)."""
    if len(ds) == 1: return ds[0]
    a = pd.concat(ds, ignore_index=True)
    first = a.groupby(["k", "key"])[["part", "case", "group", "family", "lab", "q", "rep", "jh", "h", "anchor"]].first()
    mean = a.groupby(["k", "key"])[[c for c in NUM + ["pess", "gain"] + DERIVED if c in a and all(c in d for d in ds)]].mean()
    return first.join(mean).reset_index()


def _nanmean(v):
    v = np.asarray(v, float)
    return float(np.mean(v[np.isfinite(v)])) if np.isfinite(v).any() else np.nan


def _entry(x, col, per_seed, k, B):
    sv = [gb_mean(ps[ps.k == k], col) for ps in per_seed]
    b = boot(x, col, B=B)
    return dict(est=b["est"], lo=b["lo"], hi=b["hi"], seed_mean=_nanmean(sv),
                seed_sd=float(np.nanstd(sv, ddof=1)) if len(sv) > 1 else None, per_seed=sv)


def _median_entry(x, col, per_seed, B):
    est, dr = boot_median_draws(x, col, B)
    sv = [gb_median(ps, col) for ps in per_seed]
    lo, hi = (float(np.percentile(dr, 2.5)), float(np.percentile(dr, 97.5))) if dr is not None else (np.nan, np.nan)
    return dict(est=est, lo=lo, hi=hi, seed_mean=_nanmean(sv),
                seed_sd=float(np.nanstd(sv, ddof=1)) if len(sv) > 1 else None, per_seed=sv)


def panel(runs, use_case, ks, B=B_BOOT):
    """One panel: common episodes, seed-averaged scores, estimates per method and k. Returns (summary, avg, per_seed)."""
    P = {}
    for m, by_seed in runs.items():
        ds = [(s, d) for s, d in ((s, panel_rows(df, use_case, ks)) for s, df in sorted(by_seed.items())) if len(d)]
        if ds: P[m] = ds
    if not P: return None, {}, {}
    common = {}
    for k in ks:
        sets = [x for x in (set(d[d.k == k].key) for ds in P.values() for _, d in ds) if x]
        if sets: common[k] = set.intersection(*sets)
    n_drop = {m: {int(k): int(sum((d.k == k).sum() for _, d in ds) / len(ds) - len(common.get(k, ()))) for k in ks}
              for m, ds in P.items()}
    out = dict(ks=list(ks), n_rows={int(k): len(v) for k, v in common.items()}, rows_not_common=n_drop, methods={})
    AVG, PS = {}, {}
    for m, ds in P.items():
        per_seed = [add_derived(d[[key in common.get(k, ()) for k, key in zip(d.k, d.key)]]) for _, d in ds]
        A = seed_avg(per_seed); AVG[m], PS[m] = A, per_seed
        R = {}
        for k in ks:
            x = A[A.k == k]
            if not len(x): continue
            r = dict(label=METHODS[m][0 if k == 0 else 1], n_rows=int(len(x)), n_groups=int(x.group.nunique()),
                     n_cells=int(x.q.nunique()), n_eol_cells=int(x[np.isfinite(x.crps_eol.astype(float))].q.nunique()),
                     seeds=[s for s, _ in ds])
            for col in METRICS:
                if col == "gain" and k == 0: continue
                r[col] = _entry(x, col, per_seed, k, B) if col in x else None
            for mcol, col in MEDIANS:
                r[mcol] = _median_entry(x, col, [ps[ps.k == k] for ps in per_seed], B) if col in x else None
            R[int(k)] = r
        out["methods"][m] = R
    if "battpfn" in AVG:                                  # paired differences BattPFN - comparator on the same episodes
        out["paired_vs_battpfn"] = {}
        Aref = AVG["battpfn"].set_index(["k", "key"])
        for m, A in AVG.items():
            if m == "battpfn": continue
            J = A.set_index(["k", "key"]).join(Aref[[c for _, c in PAIRED]], rsuffix="_ref", how="inner").reset_index()
            D = {}
            for k in ks:
                x = J[J.k == k].copy()
                if not len(x): continue
                for dc, c in PAIRED:
                    x[dc] = x[f"{c}_ref"] - x[c]
                D[int(k)] = {dc: boot(x, dc, B=B) for dc, _ in PAIRED}
            out["paired_vs_battpfn"][m] = D
    return out, AVG, PS


def pooled(AVG, PS, ks=POOLED_KS, parts=POOLED, B=B_BOOT):
    """Equal-weight mean of the use cases' design-balanced estimates; CI from the mean of their bootstrap draws."""
    out = dict(ks=list(ks), parts=list(parts), methods={})
    ms = [m for m in AVG[parts[0]] if all(m in AVG[p] for p in parts)]
    for m in ms:
        R = {}
        for k in ks:
            r = dict(label=METHODS[m][0 if k == 0 else 1])
            for col, med in [(c, False) for c in METRICS] + [(c, True) for _, c in MEDIANS]:
                key = dict((c, mc) for mc, c in MEDIANS)[col] if med else col
                if col == "gain" and k == 0 and not med: continue
                if any(col not in AVG[p][m] for p in parts):
                    r[key] = None; continue
                ests, draws, seeds = [], [], []
                for p in parts:
                    x = AVG[p][m]; x = x[x.k == k]
                    e, dr = (boot_median_draws if med else boot_draws)(x, col, B)
                    ests.append(e); draws.append(dr)
                    seeds.append([(gb_median if med else gb_mean)(ps[ps.k == k], col) for ps in PS[p][m]])
                if any(dr is None for dr in draws): continue
                bs = np.mean(draws, 0); sv = list(np.mean(seeds, 0))
                r[key] = dict(est=float(np.mean(ests)), lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)),
                              per_case=[float(e) for e in ests], seed_mean=_nanmean(sv),
                              seed_sd=float(np.nanstd(sv, ddof=1)) if len(sv) > 1 else None, per_seed=sv)
            R[int(k)] = r
        out["methods"][m] = R
    if "battpfn" in ms:                                   # paired differences, pooled: mean of the use cases' draws
        out["paired_vs_battpfn"] = {}
        for m in ms:
            if m == "battpfn": continue
            D = {}
            for k in ks:
                r = {}
                for dc, c in PAIRED:
                    ests, draws = [], []
                    for p in parts:
                        A, Aref = AVG[p][m], AVG[p]["battpfn"]
                        J = (A[A.k == k].set_index("key")[["group", "q", c]]
                             .join(Aref[Aref.k == k].set_index("key")[[c]], rsuffix="_ref", how="inner"))
                        J[dc] = J[f"{c}_ref"] - J[c]
                        e, dr = boot_draws(J, dc, B); ests.append(e); draws.append(dr)
                    if any(dr is None for dr in draws): continue
                    bs = np.mean(draws, 0)
                    r[dc] = dict(est=float(np.mean(ests)), lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)),
                                 per_case=[float(e) for e in ests])
                D[int(k)] = r
            out["paired_vs_battpfn"][m] = D
    return out


def build_summary(runs, B=B_BOOT, soh_label="env", h=None, log=print):
    """Summary dict: meta + panels '<use case>|k<=2', '<use case>|k<=4' and 'pooled|k<=4'."""
    t0 = time.time()
    S = dict(meta=dict(bootstrap=B, soh_label=soh_label, h_filter=h, pooled=list(POOLED),
                       methods={m: dict(label=METHODS[m], seeds=sorted(runs[m])) for m in runs}), panels={})
    AVG, PS = {}, {}
    for uc in USE_CASES:
        for ks in PANELS[uc]:
            key = f"{uc}|k<={max(ks)}"
            out, avg, ps = panel(runs, uc, ks, B)
            if out is None: continue
            S["panels"][key] = out
            if max(ks) == 4: AVG[uc], PS[uc] = avg, ps
            log(f"  {key}: {len(out['methods'])} methods, episodes {out['n_rows']} ({time.time() - t0:.0f}s)")
    if all(p in AVG for p in POOLED):
        S["panels"]["pooled|k<=4"] = pooled(AVG, PS)
    return S
