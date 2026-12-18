"""Fig 7 panel a (role of the physics-informed prior): what each prior generates, next to real cells.

  physics-informed prior   held-out virtual cells of the BattPFN prior (generated with a seed disjoint from the training
                           tables; default data/prior/battpfn/heldout/tab*.npz)
  generic prior            the tables the General PFN was trained on (default data/prior/general_pfn/set*/tab*.npz)
  real cells               every evaluated real cell (battpfn.data.registry)

Drawn: 40 cells per prior, uniformly at random without replacement (numpy default_rng(0)); 40 real cells, round robin over
the designs (registry order). Per cell: the first-crossing EFC T at each SOH level (0.99 ... 0.80) and the log variance of
dQ(V) at the crossings. Plausibility, on 5,000 cells per prior (default_rng(1)) and all real cells:
  monotone      share of cells whose crossing EFCs do not decrease over the SOH levels (a valid SOH path);
  feat_in_real  share of the per-level feature values inside the 1-99 % range of the real cells.

    python -m battpfn.analysis.prior_samples [--physics FILES] [--general FILES]  ->  <records>/analysis/prior_samples.json
"""
import collections, glob, time

import numpy as np

from .. import paths
from ..data.registry import build_registry
from ..tokens import FEAT_NAMES, LV, cell_table
from .common import cli, out_path, write_json

FEAT = "dQ_logvar"
N_DRAW, N_REAL, N_STATS, SEED = 40, 40, 5000, 0
FI = FEAT_NAMES.index(FEAT)
r2 = lambda a: [None if not np.isfinite(v) else round(float(v), 2) for v in np.asarray(a, float)]


def sample(files, n, seed):
    sizes = [len(np.load(f)["end"]) for f in files]
    off = np.r_[0, np.cumsum(sizes)]
    idx = np.sort(np.random.default_rng(seed).choice(off[-1], n, replace=False))
    T, F = [], []
    for k, f in enumerate(files):
        sel = idx[(idx >= off[k]) & (idx < off[k + 1])] - off[k]
        if not len(sel): continue
        z = np.load(f)
        T.append(z["T"][sel]); F.append(z["FL"][sel][:, :, FI].astype(np.float32))
    return np.concatenate(T), np.concatenate(F), int(off[-1])


def run(physics, general, log=print):
    t0 = time.time()
    cells, info, _ = build_registry()
    G = collections.OrderedDict()
    for r in info: G.setdefault(r["group"], []).append(r["i"])
    pick, ptr = [], {g: 0 for g in G}
    while len(pick) < N_REAL and any(ptr[g] < len(G[g]) for g in G):
        for g in G:
            if len(pick) < N_REAL and ptr[g] < len(G[g]): pick.append(G[g][ptr[g]]); ptr[g] += 1
    tabs = [cell_table(c) for c in cells]
    RT = np.stack([t["T"] for t in tabs]); RF = np.stack([t["FL"][:, FI] for t in tabs])
    lo_r, hi_r = np.nanpercentile(RF, [1, 99])

    def plaus(T, F):
        mono = np.mean([np.all(np.diff(t[np.isfinite(t)]) >= 0) for t in T])
        v = F[np.isfinite(F)]
        return dict(monotone=round(float(mono), 4), feat_in_real=round(float(np.mean((v >= lo_r) & (v <= hi_r))), 4))

    out = dict(meta=dict(feat=FEAT, levels=[round(float(v), 2) for v in LV], n_draw=N_DRAW, n_stats=N_STATS, seed=SEED,
                         real_range=[round(float(lo_r), 4), round(float(hi_r), 4)]), prior={})
    for key, files in (("physics", physics), ("general", general)):
        T, F, ntot = sample(files, N_DRAW, SEED)
        Ts, Fs, _ = sample(files, N_STATS, SEED + 1)
        out["prior"][key] = dict(n_total=ntot, stats=dict(n=N_STATS, **plaus(Ts, Fs)), cells=[dict(T=r2(t), f=r2(x)) for t, x in zip(T, F)])
        log(f"{key}: {ntot} cells {out['prior'][key]['stats']} ({time.time() - t0:.0f} s)")
    out["real"] = dict(n_cells=len(cells), n_designs=len(G), stats=dict(n=len(cells), **plaus(RT, RF)),
                       cells=[dict(name=info[i]["name"], T=r2(tabs[i]["T"]), f=r2(tabs[i]["FL"][:, FI])) for i in pick])
    log(f"real: {out['real']['stats']}")
    return out


def main(argv=None):
    ap = cli(__doc__, "prior_samples.json")
    ap.add_argument("--physics", nargs="+", default=None, help="held-out tables of the physics-informed prior")
    ap.add_argument("--general", nargs="+", default=None, help="training tables of the General PFN")
    a = ap.parse_args(argv)
    phys = a.physics or sorted(glob.glob(str(paths.PRIOR / "battpfn" / "heldout" / "tab*.npz")))
    gen = a.general or sorted(glob.glob(str(paths.PRIOR / "general_pfn" / "set*" / "tab*.npz")))
    assert phys and gen, "prior tables not found (scripts/02_generate_prior.py), or pass --physics / --general"
    print("wrote", write_json(run(phys, gen), out_path(a, "prior_samples.json")))


if __name__ == "__main__":
    main()
