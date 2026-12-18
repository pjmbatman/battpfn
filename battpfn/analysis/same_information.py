"""Same information, several lifetimes (Fig 6 d and ESI Fig S3): cells whose early records are indistinguishable to the
model can still reach very different lifetimes, and BattPFN's interval from the query alone (k = 0, h = 10 EFC) has to
cover that spread.

Real cells (command 'real'; outputs real_cells.json, real_pairs.json, real_groups.json, real_example.json,
real_temperature.json). The rule for 'nearly identical first 10 EFC' is fixed before any lifetime is looked at:
  eligible cell : design with known formation, the h = 10 EFC start of the evaluation (quality rules), >= 4 stored
                  feature cycles with EFC <= 20 (noise estimate), a measured end of life (SOH 0.8) after 10 EFC.
  candidate pair: same design and the same cycling protocol (proto_diff == [], the manufacturing-variation rule).
  noise         : per cell and per input feature, the cycle-to-cycle noise sigma = sqrt(pi/2) * mean|first difference|
                  / sqrt(2) over the stored cycles with EFC <= 20 (per-cycle features: tokens.cycle_features; first-cycle
                  static fields: tokens.static_vector evaluated on each of those cycles).
  input distance: z_f = |x_a,f - x_b,f| / sqrt(sigma_a,f^2 + sigma_b,f^2) over the model's query input at h = 10 EFC:
                  the 32 per-cycle features of the 'now' token and the 15 first-cycle static fields (the 6 protocol
                  static fields are equal within a protocol class and are not scored); D_in = RMS of z_f.
  SOH trace     : D_soh = max over a common EFC grid (first common EFC .. 10, 41 points) of |SOH_a - SOH_b| /
                  sqrt(s_a^2 + s_b^2), s = the SOH cycle-to-cycle noise as above (linear interpolation).
  near-identical: D_in <= 2 and D_soh <= 3.
  groups        : maximal sets of cells in which every pair is near-identical (cliques).
  selection     : the clearest group = the one with the largest ratio of measured lifetimes (max / min); groups of >= 3
                  cells first.
BattPFN: Evaluator.episode with no references (one forward pass); dense SOH quantiles of the selected group with the same
model input and decoding. Temperature response: per design, cells whose protocols differ only in temperature; median
measured EOL per temperature.

Side check (command 'group_refs'; output real_group_refs.json, not drawn): the selected group with k = 4 reference cells
of the same design and protocol (cells of the protocol class outside the group with a measured EOL; 3 draws, numpy
default_rng([20261213, draw])); relation input 'same design'. Per draw: each group cell's 80 % EOL interval and whether it
contains every lifetime of the group.

Synthetic twins from the prior simulator (commands 'bases', 'run', 'summary', 'example'). Twin set of one base cell (one
prior design, one protocol, one cell):
  replicates : N_REP copies of the base cell (identical parameters), simulated with independent measurement noise -> the
               spread of the model's input at h = 10 EFC that measurement noise alone produces.
  candidates : N_CAND copies of the base cell whose ageing law is redrawn from the prior: every design- and cell-level
               ageing parameter (AGE: lifetime level L_ref, mechanism weights and exponents, rate / swing / potential
               stress, temperature law T*, E_cold, E_hot, kappa_T, plating phi_pl / w_pl / k_pl, pore clogging,
               electrolyte dry-out, impedance growth, ageing-rate drift) is copied from a prior draw of the same cathode
               family (donor pool: sample_batch(N_DONOR, 1, DONOR_SEED)); the cell build (electrodes, capacity,
               resistances, kinetics, thermal), the protocol, the formation / activation parameters and the measurement
               layer stay those of the base cell. E_cold is carried as its multiple of (Ea_Dn + Ea_Rn).
  input      : the query input of BattPFN at h = 10 EFC: the 32 per-cycle features of the now token, the 15 first-cycle
               static fields (the 6 protocol static fields are identical by construction) and the SOH levels reached by
               10 EFC.
  twins      : candidates whose input lies within the replicates' noise: D = RMS over features of (x - mean_rep) / sd_rep
               <= the 95th percentile of D over the replicates themselves, and the same set of SOH levels reached by 10
               EFC as the majority of the replicates. Two stages: a pilot simulated to E_PILOT throughput selects the
               candidates (at most MAX_TWIN, draw order); the full-life simulation of the replicates and the kept
               candidates (new noise draws) re-applies the same rule; twins = kept candidates that pass again.
Per base: twin lifetimes (SOH 0.8 crossing of the simulated label), the BattPFN k = 0 interval of the replicates (the
shared input up to noise) and of every twin (its own input). Bases: the prior designs of sample_batch(N_BASE_TASKS, 1,
BASE_SEED) (no formation siblings) whose cell is admissible, has the h = 10 EFC start and an end of life after 10 EFC; a
base is used if >= 90 % of its replicates are admissible, >= 20 candidates pass the pilot and >= 20 twins have an end of
life (the first M_BASES such bases).

    python -m battpfn.analysis.same_information real                -> <out>/real_*.json (except real_group_refs.json)
    python -m battpfn.analysis.same_information group_refs          -> <out>/real_group_refs.json
    python -m battpfn.analysis.same_information bases               -> <out>/syn_bases.json, <out>/cache_donors.npz
    python -m battpfn.analysis.same_information run I0 I1           -> <out>/syn_twins_<i>.json, syn_traj_<i>.json
    python -m battpfn.analysis.same_information summary             -> <out>/syn_summary.json
    python -m battpfn.analysis.same_information example             -> <out>/syn_example.json
'run' takes about 6-10 min per base on one GPU; bases are independent (run shards in parallel, one GPU each).
"""
import argparse, collections, glob, itertools, json, os, time, zlib
from pathlib import Path

import numpy as np
import torch

from .. import paths
from ..data.registry import build_registry, proto_diff
from ..evaluation.decode import eol as _eol
from ..evaluation.evaluator import Evaluator, load_model, eval_horizons, default_device
from ..evaluation.usecases import RELATION
from ..features import soh_anchor
from ..model import NL, NT, P_TOK
from ..tokens import NF, cycle_features, static_vector
from .reliability import quantiles

H = 10.0                                         # prediction start (EFC)
REL_SAME_DESIGN = RELATION["manufacturing"]      # relation input of references of the same design and protocol
# real cells
D_IN_MAX, D_SOH_MAX = 2.0, 3.0
NOISE_EFC, MIN_NOISE_CYC = 20.0, 4
STAT_PROTO = 6                                   # static slots 0-5: V_min, V_max, log c_ch, log c_dis, dod, 1000/T
REF_SEED, K_REF, N_DRAW = 20261213, 4, 3         # side check with references
# synthetic twins
BASE_SEED, N_BASE_TASKS, M_BASES = 20261213, 200, 30
DONOR_SEED, N_DONOR = 20261214, 12000
N_REP, N_CAND = 200, 20000
E_PILOT, CHUNK, MAX_TWIN = 25.0, 10100, 400
AGE = ["L_ref", "w_cal", "w_cyc", "w_lamn", "w_lamp", "n_sei", "z_cyc", "z_lam", "Ea_sei", "Ea_cyc", "b_ne", "b_pe", "beta", "beta_p",
       "gamma", "gamma_c", "gamma_d", "T_star", "E_cold", "E_hot", "kap_T", "kappa_n", "k_si", "f_lith_n", "f_lith_p", "phi_pl",
       "w_pl", "k_pl", "d_clog", "base_frac", "a_sei0", "a_sei1", "a_lam1", "a_lam2", "a_tau", "a_el", "L_el_mult", "c_se", "a_tau1",
       "a_H", "eps_a", "eps_ph1", "eps_ph2"]


# ------------------------------------------------------------------------------------------------ shared
def eol_of(efc, soh):
    return _eol(np.asarray(efc, float), np.asarray(soh, float))


def h_start(cell):
    """Index of the h = 10 EFC prediction start of a cell (None if the cell has none)."""
    j = [x for x in eval_horizons(cell) if abs(cell["cyc"]["_hnom"][x] - H) < 1e-9]
    return j[0] if j else None


def interval(r):
    """EOL quantiles 10 / 50 / 90 % (EFC) from an episode's stored log-EOL quantiles; None if absent."""
    lq = np.asarray(r["eol_lq19"]) if r and r.get("eol_lq19") else None
    return None if lq is None else [float(H * np.exp(lq[1])), float(H * np.exp(lq[9])), float(H * np.exp(lq[17]))]


def dense_band(ev, qi, jh, t_dense):
    """Predicted SOH quantiles 10 / 50 / 90 % on t_dense (k = 0, same model input and decoding as Evaluator.episode)."""
    return quantiles(ev, qi, [], H, jh, t_dense, (0.1, 0.5, 0.9)), soh_anchor(ev.cells[qi]["cyc"]["soh"], jh)


def setup(a):
    if a.device:
        os.environ["BATTPFN_DEVICE"] = a.device
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    torch.manual_seed(0)
    return default_device()


def dump(obj, path, indent=1):
    with open(path, "w") as f:
        json.dump(obj, f, indent=indent, default=float)


# ------------------------------------------------------------------------------------------------ real cells
def sig(x):
    """Cycle-to-cycle noise from successive differences (mean absolute difference, normal scale)."""
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    if len(x) < MIN_NOISE_CYC: return np.nan
    return float(np.sqrt(np.pi / 2) * np.mean(np.abs(np.diff(x))) / np.sqrt(2))


def cell_inputs(ev, qi):
    """Query input at h (now-token features + first-cycle static fields), their noise, the SOH trace to h."""
    c = ev.cells[qi]; cy, meta = c["cyc"], c["meta"]
    tq = ev.smp.row(qi, ev.bank.end[qi], H)[0]
    now = tq[P_TOK - 2, :NF].astype(float)                           # the last token is 'now'
    lev = tq[NT:NT + NL]                                             # level tokens (after the NT snapshot tokens)
    reached = [float(np.expm1(r[NF])) for r in lev if r[NF + 1:].argmax() == 0 and np.isfinite(r[0])]
    stat = ev.bank.S[qi].astype(float)
    F, j0 = cycle_features(cy, meta["V_max"] - meta["V_min"])
    efc = np.asarray(cy["efc"], float)
    early = np.where(np.isfinite(efc) & (efc <= NOISE_EFC * 1.0001) & np.isfinite(F[:, 0]))[0]
    s_now = np.array([sig(F[early, f]) for f in range(NF)])
    SV = []
    for j in early:
        if np.isfinite(np.asarray(cy["Qdis_v"][j], float)).sum() > 40:
            try: SV.append(static_vector(cy, meta, F, int(j)))
            except Exception: pass
    SV = np.array(SV) if len(SV) else np.full((0, len(stat)), np.nan)
    s_stat = np.array([sig(SV[:, f]) if len(SV) else np.nan for f in range(len(stat))])
    ea, la = np.asarray(cy["efc_all"], float), np.asarray(cy["soh_all"], float)
    ok = np.isfinite(ea) & np.isfinite(la)
    m = ok & (ea <= NOISE_EFC * 1.0001)
    s_soh = sig(la[m])
    w = ok & (ea <= H * 1.0001)
    return dict(now=now, s_now=s_now, stat=stat, s_stat=s_stat, n_early=int(len(early)), reached=reached,
                soh_e=ea[w], soh_v=la[w], s_soh=s_soh)


def pair_dist(a, b):
    xa = np.r_[a["now"], a["stat"][STAT_PROTO:]]; xb = np.r_[b["now"], b["stat"][STAT_PROTO:]]
    sa = np.r_[a["s_now"], a["s_stat"][STAT_PROTO:]]; sb = np.r_[b["s_now"], b["s_stat"][STAT_PROTO:]]
    s = np.sqrt(sa ** 2 + sb ** 2)
    ok = np.isfinite(xa) & np.isfinite(xb) & np.isfinite(s)
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.where(s[ok] > 0, np.abs(xa[ok] - xb[ok]) / s[ok], np.where(np.abs(xa[ok] - xb[ok]) > 0, np.inf, 0.0))
    d_in = float(np.sqrt(np.mean(z ** 2))) if ok.any() else np.inf
    e0 = max(a["soh_e"][0], b["soh_e"][0]); g = np.linspace(e0, H, 41)
    if len(a["soh_e"]) < 2 or len(b["soh_e"]) < 2 or e0 >= H:
        d_soh = np.inf; dmax = np.nan
    else:
        dv = np.abs(np.interp(g, a["soh_e"], a["soh_v"]) - np.interp(g, b["soh_e"], b["soh_v"]))
        ss = np.sqrt(a["s_soh"] ** 2 + b["s_soh"] ** 2)
        d_soh = float(dv.max() / ss) if ss > 0 else np.inf; dmax = float(dv.max())
    proto_dmax = float(np.max(np.abs(a["stat"][:STAT_PROTO] - b["stat"][:STAT_PROTO])))
    return dict(d_in=d_in, n_feat=int(ok.sum()), z_med=float(np.median(z)) if ok.any() else None,
                z_max=float(np.max(z)) if ok.any() else None, d_soh=d_soh, dsoh_max=dmax, proto_dmax=proto_dmax,
                reached_same=a["reached"] == b["reached"])


def traj(x, y, n, efc_keep=12.0):
    """Measured trajectory, thinned to about n points (every point up to efc_keep EFC kept)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y); x, y = x[ok], y[ok]
    if len(x) > n:
        idx = np.unique(np.r_[np.where(x <= efc_keep)[0], np.round(np.linspace(0, len(x) - 1, n)).astype(int)]); x, y = x[idx], y[idx]
    return [[round(float(a), 2), round(float(b), 5)] for a, b in zip(x, y)]


def maximal_cliques(nodes, adj):
    """Bron-Kerbosch (small graphs)."""
    out = []
    def bk(Rs, P, X):
        if not P and not X: out.append(sorted(Rs)); return
        for v in list(P):
            bk(Rs | {v}, P & adj[v], X & adj[v]); P = P - {v}; X = X | {v}
    bk(set(), set(nodes), set())
    return out


def temperature_response(cells, info):
    """Per design: cells whose protocols differ only in temperature; median measured EOL per temperature."""
    G = collections.defaultdict(list)
    for r in info: G[r["group"]].append(r["i"])
    out = []
    for g, ms in sorted(G.items()):
        eol = {}
        for i in ms:
            e = eol_of(cells[i]["cyc"]["efc_all"], cells[i]["cyc"]["soh_all"])
            if np.isfinite(e) and info[i]["proto"] is not None: eol[i] = float(e)
        ms = [i for i in ms if i in eol]
        # temperature families: connected sets under (same protocol) or (differs only in temperature)
        par = {i: i for i in ms}
        def fnd(i):
            while par[i] != i: par[i] = par[par[i]]; i = par[i]
            return i
        for a, b in itertools.combinations(ms, 2):
            d = proto_diff(info[a]["proto"], info[b]["proto"])
            if d is not None and set(d) <= {"temperature"}: par[fnd(a)] = fnd(b)
        fam = collections.defaultdict(list)
        for i in ms: fam[fnd(i)].append(i)
        for f, mem in fam.items():
            byT = collections.defaultdict(list); d10 = collections.defaultdict(list)
            for i in mem:
                byT[round(info[i]["proto"]["T"])].append(eol[i])
                ea, la = np.asarray(cells[i]["cyc"]["efc_all"], float), np.asarray(cells[i]["cyc"]["soh_all"], float)
                ok = np.isfinite(ea) & np.isfinite(la)
                if ok.sum() > 3 and ea[ok][0] <= 2 and ea[ok][-1] > 10:        # SOH loss over the first 10 EFC (early record)
                    d10[round(info[i]["proto"]["T"])].append(float(np.median(la[ok][:3]) - np.interp(10.0, ea[ok], la[ok])))
            if len(byT) < 2: continue
            Ts = sorted(byT)
            med = {T: float(np.median(byT[T])) for T in Ts}
            out.append(dict(group=g, design=info[mem[0]]["design"], family=info[mem[0]]["family"], lab=info[mem[0]]["lab"],
                            example=info[mem[0]]["name"], T=Ts, n=[len(byT[T]) for T in Ts], eol_med=[med[T] for T in Ts],
                            eol_all={str(T): sorted(byT[T]) for T in Ts},
                            soh_loss_10efc_med=[float(np.median(d10[T])) if d10[T] else None for T in Ts],
                            ratio_hot_cold=med[Ts[-1]] / med[Ts[0]],
                            slope_per_10K=float(np.polyfit(Ts, np.log([med[T] for T in Ts]), 1)[0] * 10)))
    return out


def check_k0(recs, info, records, log=print):
    """The k = 0 intervals equal the k = 0 rows at h = 10 EFC of the BattPFN evaluation records (if present)."""
    files = sorted(glob.glob(os.path.join(str(records), "eval", "battpfn_s0", "*.json")))
    name2i = {r["name"]: r["i"] for r in info}; seen, dmax = set(), 0.0
    for fn in files:
        for row in json.load(open(fn))["rec"]:
            i = name2i.get(row["q"])
            if row["k"] == 0 and abs(float(row["h"]) - H) < 1e-9 and row.get("eol_lq19") and i in recs and i not in seen:
                d = float(np.max(np.abs(np.asarray(recs[i]["eol_lq19"]) - np.asarray(row["eol_lq19"]))))
                assert d < 2e-3, ("k = 0 interval differs from the evaluation records", row["q"], d)
                seen.add(i); dmax = max(dmax, d)
    log(f"checked {len(seen)} cells against the k = 0 evaluation records in {records}/eval/battpfn_s0 (max |diff| {dmax:.2g})"
        if files else f"no evaluation records in {records}/eval/battpfn_s0: k = 0 check skipped")


def cmd_real(a, log=print):
    t0 = time.time()
    device = setup(a); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    cells, info, _ = build_registry(a.real)
    model, _ = load_model(a.weights, device)
    ev = Evaluator(model, cells, device=device); ev.cur_rel = REL_SAME_DESIGN
    # ---- eligible cells
    elig = {}
    for r in info:
        i = r["i"]
        if not r["formation_known"] or r["proto"] is None: continue
        jh = h_start(cells[i])
        if jh is None: continue
        eol = eol_of(cells[i]["cyc"]["efc_all"], cells[i]["cyc"]["soh_all"])
        if not (np.isfinite(eol) and eol > H): continue
        x = cell_inputs(ev, i)
        if x["n_early"] < MIN_NOISE_CYC or not np.isfinite(x["s_soh"]): continue
        elig[i] = dict(jh=int(jh), eol=float(eol), x=x)
    log(f"eligible cells {len(elig)} ({time.time() - t0:.0f}s)")
    # ---- BattPFN k = 0, h = 10 for every eligible cell
    recs = {}
    for i, e in elig.items():
        r = ev.episode(i, [], e["jh"])
        iv = interval(r)
        recs[i] = dict(q10=iv[0] if iv else None, q50=iv[1] if iv else None, q90=iv[2] if iv else None,
                       eol_cov80=r.get("eol_cov80") if r else None, eol_lq19=r.get("eol_lq19") if r else None,
                       crps_eol=r.get("crps_eol") if r else None, anchor=r.get("anchor") if r else None)
    check_k0(recs, info, a.records, log)
    # ---- pairs (same design, same protocol)
    pairs = []
    G = collections.defaultdict(list)
    for i in elig: G[info[i]["group"]].append(i)
    for g, ms in sorted(G.items()):
        for ia, ib in itertools.combinations(sorted(ms), 2):
            if proto_diff(info[ia]["proto"], info[ib]["proto"]) != []: continue
            d = pair_dist(elig[ia]["x"], elig[ib]["x"])
            d.update(group=g, a=info[ia]["name"], b=info[ib]["name"], ia=ia, ib=ib,
                     near=bool(d["d_in"] <= D_IN_MAX and d["d_soh"] <= D_SOH_MAX))
            pairs.append(d)
    near = [p for p in pairs if p["near"]]
    log(f"candidate pairs {len(pairs)}, near-identical {len(near)} ({time.time() - t0:.0f}s)")
    # ---- lifetimes enter only here
    for p in pairs:
        ea, eb = elig[p["ia"]]["eol"], elig[p["ib"]]["eol"]
        p["eol_a"], p["eol_b"] = ea, eb; p["eol_ratio"] = max(ea, eb) / min(ea, eb)
    adj = collections.defaultdict(set)
    for p in near: adj[p["ia"]].add(p["ib"]); adj[p["ib"]].add(p["ia"])
    groups = []
    for g, ms in sorted(G.items()):
        nodes = [i for i in ms if i in adj]
        if not nodes: continue
        sub = {i: adj[i] & set(nodes) for i in nodes}
        for cl in maximal_cliques(nodes, sub):
            if len(cl) < 2: continue
            e = [elig[i]["eol"] for i in cl]
            pr = [p for p in near if p["ia"] in cl and p["ib"] in cl]
            groups.append(dict(group=g, design=info[cl[0]]["design"], family=info[cl[0]]["family"], lab=info[cl[0]]["lab"],
                               cells=[info[i]["name"] for i in cl], idx=cl, eol=e, eol_ratio=max(e) / min(e),
                               d_in_max=max(p["d_in"] for p in pr), d_soh_max=max(p["d_soh"] for p in pr),
                               dsoh_abs_max=max(p["dsoh_max"] for p in pr),
                               pfn=[recs[i] for i in cl],
                               contained=[bool(recs[i]["q10"] is not None and all(recs[i]["q10"] <= x <= recs[i]["q90"] for x in e)) for i in cl]))
    groups.sort(key=lambda d: (len(d["cells"]) < 3, -d["eol_ratio"]))
    # population summary of near-identical pairs
    rat = np.array([p["eol_ratio"] for p in near])
    summ = dict(n_eligible=len(elig), n_pairs=len(pairs), n_near=len(near),
                n_designs_near=len({p["group"] for p in near}),
                near_ratio_quantiles={q: float(np.quantile(rat, q)) for q in (0.1, 0.25, 0.5, 0.75, 0.9)} if len(rat) else None,
                share_near_ratio_ge_1_2=float(np.mean(rat >= 1.2)) if len(rat) else None,
                share_near_ratio_ge_1_5=float(np.mean(rat >= 1.5)) if len(rat) else None,
                rule=dict(D_IN_MAX=D_IN_MAX, D_SOH_MAX=D_SOH_MAX, NOISE_EFC=NOISE_EFC, MIN_NOISE_CYC=MIN_NOISE_CYC, H=H))
    # both lifetimes of a near-identical pair inside the BattPFN 80 % interval of each cell
    inside = [all(recs[i]["q10"] <= x <= recs[i]["q90"] for x in (p["eol_a"], p["eol_b"])) for p in near for i in (p["ia"], p["ib"])
              if recs[i]["q10"] is not None]
    summ["share_pair_lifetimes_inside_each_interval"] = float(np.mean(inside)) if inside else None
    dump(dict(rule=summ["rule"], cells={info[i]["name"]: dict(design=info[i]["design"], group=info[i]["group"], eol=e["eol"],
              jh=e["jh"], n_early=e["x"]["n_early"], s_soh=e["x"]["s_soh"], pfn=recs[i]) for i, e in elig.items()}),
         out / "real_cells.json")
    dump(dict(summary=summ, pairs=pairs), out / "real_pairs.json")
    dump(dict(summary=summ, groups=groups), out / "real_groups.json")
    log(json.dumps(summ, indent=1, default=float))
    for gr in groups[:12]:
        log(gr["design"], len(gr["cells"]), [round(x) for x in gr["eol"]], f"ratio {gr['eol_ratio']:.2f} d_in<= {gr['d_in_max']:.2f} "
            f"d_soh<= {gr['d_soh_max']:.2f} |dSOH|<= {gr['dsoh_abs_max']:.4f}",
            [(round(p["q10"]), round(p["q50"]), round(p["q90"])) for p in gr["pfn"]], gr["contained"])
    # ---- temperature response
    tr = temperature_response(cells, info)
    dump(tr, out / "real_temperature.json")
    for t in tr:
        log("T-response", t["design"], t["T"], t["n"], [round(x) for x in t["eol_med"]], f"hot/cold {t['ratio_hot_cold']:.2f}",
            "SOH loss 0-10 EFC", [None if v is None else round(v, 4) for v in t["soh_loss_10efc_med"]])
    # ---- example: the selected group (first entry), traces + dense SOH quantiles
    if groups:
        gsel = groups[0]
        ex = dict(group=gsel, cells=[])
        for i in gsel["idx"]:
            c = cells[i]; e = elig[i]
            last = float(np.nanmax(c["cyc"]["efc_all"]))
            t_dense = np.linspace(H * 1.001, max(2.0 * max(gsel["eol"]), last), 240)
            Q, anchor = dense_band(ev, i, e["jh"], t_dense)
            ex["cells"].append(dict(name=info[i]["name"], eol=e["eol"], traj=traj(c["cyc"]["efc_all"], c["cyc"]["soh_all"], 300),
                                    anchor=float(anchor), pfn=recs[i],
                                    dense=[[round(float(t), 2)] + [round(float(v), 5) for v in r] for t, r in zip(t_dense, Q)]))
        dump(ex, out / "real_example.json", indent=None)
    log(f"done ({time.time() - t0:.0f}s)")


def cmd_group_refs(a, log=print):
    device = setup(a); out = Path(a.out)
    g = json.load(open(out / "real_groups.json"))["groups"][0]
    cells, info, _ = build_registry(a.real)
    idx = {r["name"]: r["i"] for r in info}
    model, _ = load_model(a.weights, device)
    ev = Evaluator(model, cells, device=device); ev.cur_rel = REL_SAME_DESIGN
    q0 = idx[g["cells"][0]]
    cls = [r["i"] for r in info if r["group"] == info[q0]["group"] and proto_diff(info[q0]["proto"], r["proto"]) == []]
    pool = [i for i in cls if info[i]["name"] not in g["cells"]
            and np.isfinite(eol_of(cells[i]["cyc"]["efc_all"], cells[i]["cyc"]["soh_all"]))]
    res = dict(group=g["cells"], eol=g["eol"], pool=[info[i]["name"] for i in pool], draws=[])
    for rep in range(N_DRAW):
        ctx = list(np.random.default_rng([REF_SEED, rep]).choice(pool, K_REF, replace=False))
        rows = []
        for n in g["cells"]:
            qi = idx[n]
            r = ev.episode(qi, [int(c) for c in ctx], h_start(cells[qi]))
            iv = interval(r)
            rows.append(dict(q=n, pfn=iv, contains_all=bool(all(iv[0] <= e <= iv[2] for e in g["eol"])), cov_own=r["eol_cov80"]))
        res["draws"].append(dict(rep=rep, ctx=[info[c]["name"] for c in ctx], rows=rows))
        log(rep, [info[c]["name"][-3:] for c in ctx], [(round(x["pfn"][0]), round(x["pfn"][2]), x["contains_all"]) for x in rows])
    allrows = [x for d in res["draws"] for x in d["rows"]]
    res["summary"] = dict(share_contains_all=float(np.mean([x["contains_all"] for x in allrows])),
                          share_own_covered=float(np.mean([x["cov_own"] for x in allrows])),
                          median_ratio=float(np.median([x["pfn"][2] / x["pfn"][0] for x in allrows])),
                          q10_range=[min(x["pfn"][0] for x in allrows), max(x["pfn"][0] for x in allrows)],
                          q90_range=[min(x["pfn"][2] for x in allrows), max(x["pfn"][2] for x in allrows)])
    dump(res, out / "real_group_refs.json")
    log(json.dumps(res["summary"], indent=1))


# ------------------------------------------------------------------------------------------------ synthetic twins
def sample_batch(n_tasks, cells_per_task, seed):
    """Prior draw with a fresh coordinate map (battpfn.prior.sampler keeps the map of its first call for the lifetime
    of the process; every draw here is made as the first draw of a new process)."""
    from ..prior import sampler
    sampler._COORD_INDEX.clear()
    return sampler.sample_batch(n_tasks, cells_per_task, seed=seed)


def take(P, idx):
    return {k: (v[idx] if isinstance(v, np.ndarray) and len(v) == len(P["L_ref"]) else v) for k, v in P.items()}


def base_designs():
    """The base designs: one cell per prior design, formation siblings removed."""
    P = sample_batch(N_BASE_TASKS, 1, BASE_SEED)
    return take(P, np.where(P["form_sib"] < 0.5)[0]) if "form_sib" in P else P


def sim_cells(P, seed, device, E_max=20000.0):
    """Prior cell arrays -> simulate -> admissible cells in the real-cell format (efc_all / soh_all = the label)."""
    from ..prior.simulator import simulate
    from ..prior.generate import synth_cells
    P = dict(P); P["kind_code"] = (P["kind"] == "multistep").astype(np.float64)
    out = simulate(P, seed=seed, device=device, E_max=E_max)
    z = dict(out); z.update({f"P_{k}": v for k, v in P.items() if k not in ("U_pe", "U_ne")})
    reasons = {}
    cells = synth_cells(z, np.random.default_rng(0), reasons, p_drop_T=0.0)
    for c in cells:
        cy = c["cyc"]; cy["efc_all"] = cy["efc"]; cy["soh_all"] = cy["soh"]
        c["meta"]["name"] = f"syn{c['meta']['raw_i']}"; c["meta"]["dataset"] = "SYN"
    return cells, reasons, len(P["L_ref"])


def donors(out):
    """Donor pool of ageing laws (cached as <out>/cache_donors.npz)."""
    fn = Path(out) / "cache_donors.npz"
    if fn.exists():
        z = np.load(fn, allow_pickle=True); return {k: z[k] for k in z.files}
    D = sample_batch(N_DONOR, 1, DONOR_SEED)
    D = {k: v for k, v in D.items() if k in AGE + ["pe_family", "Ea_Dn", "Ea_Rn"]}
    np.savez(fn, **D); return D


def cmd_bases(a, log=print):
    device = setup(a); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    P = base_designs()
    cells, reasons, n = sim_cells(P, BASE_SEED, device)
    ok = []
    for c in cells:
        e = eol_of(c["cyc"]["efc_all"], c["cyc"]["soh_all"])
        if h_start(c) is not None and np.isfinite(e) and e > H: ok.append(dict(raw_i=int(c["meta"]["raw_i"]), eol=e, family=c["meta"]["family"]))
    dump(dict(seed=BASE_SEED, n_tasks=N_BASE_TASKS, n_sim=n, reasons=reasons, bases=ok), out / "syn_bases.json")
    donors(out)
    log(f"{len(ok)} base candidates of {n}; reasons {reasons}")


def query_input(ev, i):
    """BattPFN query input at h: now-token features + the non-protocol static fields, and the SOH levels reached."""
    tq = ev.smp.row(i, ev.bank.end[i], H)[0]
    lev = tq[NT:NT + NL]
    reached = tuple(int(k) for k, r in enumerate(lev) if r[NF + 1:].argmax() == 0)
    x = np.r_[tq[P_TOK - 2, :NF].astype(float), ev.bank.S[i][STAT_PROTO:].astype(float)]
    return x, reached


def base_P(bi, base_rec, D):
    """Replicates (rows 0 .. N_REP-1) and candidates (rows N_REP ..) of base bi (prior cell arrays)."""
    P0 = base_designs()
    b = base_rec["raw_i"]; fam = str(P0["pe_family"][b])
    n = N_REP + N_CAND
    P = {k: (np.repeat(v[b:b + 1], n, axis=0) if isinstance(v, np.ndarray) and len(v) == len(P0["L_ref"]) else v) for k, v in P0.items()}
    rng = np.random.default_rng([BASE_SEED, bi])
    pool = np.where(D["pe_family"] == fam)[0]
    pick = rng.choice(pool, N_CAND, replace=len(pool) < N_CAND)
    sl = slice(N_REP, n)
    for k in AGE:
        if k == "E_cold":
            m = D["E_cold"][pick] / (D["Ea_Dn"][pick] + D["Ea_Rn"][pick])
            P[k][sl] = m * (P0["Ea_Dn"][b] + P0["Ea_Rn"][b])
        else:
            P[k][sl] = D[k][pick]
    P["task_id"] = np.zeros(n, int); P["mat_id"] = np.zeros(n, int)
    return P, P0, b, fam


def match(cells, ev, is_rep):
    """Inputs at h = 10 EFC of every cell; D (RMS z against the replicates), threshold and the replicates' level set."""
    X, RCH, JH = [], [], []
    for i in range(len(cells)):
        x, rc = query_input(ev, i); X.append(x); RCH.append(rc); JH.append(h_start(cells[i]))
    X = np.array(X); rep = np.where(is_rep)[0]
    Xr = X[rep]; mu = np.nanmean(Xr, 0); sd = np.nanstd(Xr, 0)
    use = np.isfinite(mu) & (sd > 0) & (np.mean(np.isfinite(Xr), 0) > 0.9)
    Dm = np.sqrt(np.nanmean(((X[:, use] - mu[use]) / sd[use]) ** 2, 1))
    rc0 = collections.Counter(RCH[i] for i in rep).most_common(1)[0][0]
    thr = float(np.nanquantile(Dm[rep], 0.95))
    ok = np.array([(JH[i] is not None) and Dm[i] <= thr and RCH[i] == rc0 for i in range(len(cells))])
    return dict(D=Dm, thr=thr, rc0=rc0, ok=ok, JH=JH, n_feat=int(use.sum()))


def run_base(bi, model, base_rec, D, device):
    """Stage 1 (pilot): replicates + N_CAND candidates simulated to E_PILOT throughput only (the input at 10 EFC; chunks
    of CHUNK cells); candidates within the replicates' noise are kept (at most MAX_TWIN, in draw order). Stage 2 (full):
    the replicates and the kept candidates simulated over the whole life (new noise draws); twins = kept candidates that
    pass the same input rule against the stage-2 replicates. Lifetimes and BattPFN intervals from stage 2."""
    t0 = time.time()
    P, P0, b, fam = base_P(bi, base_rec, D)
    n = len(P["L_ref"])
    seed = int(zlib.crc32(f"twins{bi}".encode()))
    cells1, reasons1 = [], {}
    for c0 in range(0, n, CHUNK):
        idx = np.arange(c0, min(n, c0 + CHUNK))
        cs, rs, _ = sim_cells(take(P, idx), seed + c0, device, E_max=E_PILOT)
        for c in cs: c["meta"]["raw_i"] = int(idx[c["meta"]["raw_i"]])
        cells1 += cs
        for k, v in rs.items(): reasons1[k] = reasons1.get(k, 0) + v
    raw1 = np.array([c["meta"]["raw_i"] for c in cells1])
    ev1 = Evaluator(model, cells1, device=device)
    m1 = match(cells1, ev1, raw1 < N_REP)
    keep = [int(raw1[i]) for i in range(len(cells1)) if raw1[i] >= N_REP and m1["ok"][i]][:MAX_TWIN]
    del ev1, cells1
    t1 = time.time()
    # stage 2: full simulation of replicates + kept candidates
    sel = np.r_[np.arange(N_REP), np.array(keep, int)]
    cells, reasons, _ = sim_cells(take(P, sel), seed + 7, device)
    for c in cells: c["meta"]["raw_i"] = int(sel[c["meta"]["raw_i"]])
    raw = np.array([c["meta"]["raw_i"] for c in cells])
    ev = Evaluator(model, cells, device=device); ev.cur_rel = REL_SAME_DESIGN
    m2 = match(cells, ev, raw < N_REP)
    EOL = np.array([eol_of(c["cyc"]["efc_all"], c["cyc"]["soh_all"]) for c in cells]); JH = m2["JH"]
    rep_ok = [i for i in np.where(raw < N_REP)[0] if JH[i] is not None]
    twin = np.array([i for i in np.where(raw >= N_REP)[0] if m2["ok"][i]], int)
    pr = {int(i): interval(ev.episode(i, [], JH[i])) for i in list(rep_ok) + list(twin)}
    sh = np.nanmedian(np.array([pr[i] for i in rep_ok if pr[i] is not None]), 0)           # shared input (median over replicates)
    et = EOL[twin]; fin = np.isfinite(et)
    own = [pr[i][0] <= EOL[i] <= pr[i][2] for i in twin if pr[i] is not None and np.isfinite(EOL[i])]
    res = dict(base=bi, raw_i=b, family=fam, T_C=float(P0["T_amb"][b] - 273.15), kind=str(P0["kind"][b]),
               c_ch=P0["c_ch"][b].tolist(), c_dis=float(P0["c_dis"][b]), dod=float(P0["dod"][b]), sig_Q=float(P0["sig_Q"][b]),
               n_cand=N_CAND, pilot=dict(E_max=E_PILOT, n_cells=int(len(raw1)), reasons=reasons1, thr=m1["thr"], n_feat=m1["n_feat"],
                                         n_pass=int(sum(m1["ok"][raw1 >= N_REP])), n_kept=len(keep), seconds=t1 - t0),
               n_rep_adm=int((raw < N_REP).sum()), n_rep_h10=int(len(rep_ok)), n_kept_adm=int((raw >= N_REP).sum()), reasons=reasons,
               n_feat=m2["n_feat"], thr=m2["thr"], reached=list(m2["rc0"]), n_twin=int(len(twin)), n_twin_eol=int(fin.sum()),
               eol_rep=[float(np.nanquantile(EOL[rep_ok], q)) for q in (0.0, 0.1, 0.5, 0.9, 1.0)],
               eol_twin=[float(np.quantile(et[fin], q)) for q in (0.0, 0.1, 0.5, 0.9, 1.0)] if fin.sum() else None,
               twin_censored=int((~fin).sum()),
               pfn_shared=sh.tolist(),
               pfn_rep_q50_range=[float(np.nanmin([pr[i][1] for i in rep_ok])), float(np.nanmax([pr[i][1] for i in rep_ok]))],
               cov_shared=float(np.mean((et[fin] >= sh[0]) & (et[fin] <= sh[2]))) if fin.sum() else None,
               cov_own=float(np.mean(own)) if own else None,
               twins=[dict(i=int(i), raw_i=int(raw[i]), D=float(m2["D"][i]), eol=float(EOL[i]), pfn=pr[int(i)]) for i in twin],
               rep=[dict(i=int(i), D=float(m2["D"][i]), eol=float(EOL[i]), pfn=pr[int(i)]) for i in rep_ok],
               seconds=time.time() - t0)
    return res, cells, ev


def traj_data(res, cells, ev):
    """Traces of the twins and replicate 0 + dense BattPFN SOH quantiles for replicate 0 (the shared input)."""
    tr = lambda c: traj(c["cyc"]["efc_all"], c["cyc"]["soh_all"], 260)
    r0 = res["rep"][0]["i"]; jh = h_start(cells[r0])
    eolmax = max([t["eol"] for t in res["twins"] if np.isfinite(t["eol"])] + [res["rep"][0]["eol"]])
    t_dense = np.linspace(H * 1.001, 2.2 * eolmax, 260)
    Q, anchor = dense_band(ev, r0, jh, t_dense)
    return dict(base=res["base"], family=res["family"], T_C=res["T_C"], pfn_shared=res["pfn_shared"], pfn_input=res["rep"][0]["pfn"],
                eol_twin=res["eol_twin"], eol_rep=res["eol_rep"], cov_shared=res["cov_shared"], n_twin=res["n_twin"],
                shared=dict(i=int(r0), traj=tr(cells[r0]), eol=res["rep"][0]["eol"], anchor=float(anchor),
                            dense=[[round(float(t), 2)] + [round(float(v), 5) for v in r] for t, r in zip(t_dense, Q)]),
                twins=[dict(raw_i=t["raw_i"], eol=t["eol"], D=t["D"], pfn=t["pfn"], traj=tr(cells[t["i"]])) for t in res["twins"]])


def cmd_run(a, log=print):
    device = setup(a); out = Path(a.out)
    B = json.load(open(out / "syn_bases.json"))["bases"]
    D = donors(out)
    model, _ = load_model(a.weights, device)
    for bi in range(a.i0, min(a.i1, len(B))):
        fn = out / f"syn_twins_{bi:03d}.json"
        if fn.exists(): continue
        res, cells, ev = run_base(bi, model, B[bi], D, device)
        if res["n_rep_adm"] < 0.9 * N_REP or res["pilot"]["n_kept"] < 20:
            res["skip"] = "replicates not admissible"
        if "skip" not in res and res["n_twin"] > 0:
            dump(traj_data(res, cells, ev), out / f"syn_traj_{bi:03d}.json", indent=None)
        dump(res, fn, indent=None)
        e = res["eol_twin"]
        log(f"base {bi} {res['family']} T {res['T_C']:.0f} twins {res['n_twin']} / kept {res['pilot']['n_kept']} / pass {res['pilot']['n_pass']} thr {res['thr']:.2f} "
            f"EOL rep {res['eol_rep'][1]:.0f}-{res['eol_rep'][3]:.0f} twin {e[1] if e else 0:.0f}-{e[3] if e else 0:.0f} "
            f"BattPFN {res['pfn_shared'][0]:.0f}-{res['pfn_shared'][2]:.0f} cov {res['cov_shared']} own {res['cov_own']} ({res['seconds']:.0f}s)")
    log("done", a.i0, a.i1)


def cmd_summary(a, log=print):
    out = Path(a.out)
    rows = [json.load(open(f)) for f in sorted(glob.glob(str(out / "syn_twins_*.json")))]
    use = [r for r in rows if "skip" not in r and r["n_twin_eol"] >= 20][:M_BASES]
    rat = np.array([r["eol_twin"][3] / r["eol_twin"][1] for r in use])
    mm = np.array([r["eol_twin"][4] / r["eol_twin"][0] for r in use])
    prat = np.array([r["pfn_shared"][2] / r["pfn_shared"][0] for r in use])
    reprat = np.array([r["eol_rep"][3] / r["eol_rep"][1] for r in use])
    cov = np.array([r["cov_shared"] for r in use]); covo = np.array([r["cov_own"] for r in use])
    wider = np.array([r["pfn_shared"][0] <= r["eol_twin"][1] and r["pfn_shared"][2] >= r["eol_twin"][3] for r in use])
    med = lambda v: dict(median=float(np.median(v)), q25=float(np.quantile(v, 0.25)), q75=float(np.quantile(v, 0.75)),
                         min=float(np.min(v)), max=float(np.max(v)))
    # example: the base whose twin 10-90 ratio is closest to the median over bases (ties: more twins)
    ex = min(range(len(use)), key=lambda j: (abs(np.log(rat[j]) - np.log(np.median(rat))), -use[j]["n_twin"]))
    S = dict(n_bases=len(use), bases=[r["base"] for r in use], twin_ratio_90_10=med(rat), twin_ratio_max_min=med(mm),
             replicate_ratio_90_10=med(reprat), pfn_ratio_90_10=med(prat), cov_shared=med(cov), cov_own=med(covo),
             pooled_cov_shared=float(np.sum([r["cov_shared"] * r["n_twin_eol"] for r in use]) / np.sum([r["n_twin_eol"] for r in use])),
             pooled_cov_own=float(np.nanmean(np.concatenate([[t["pfn"][0] <= t["eol"] <= t["pfn"][2] for t in r["twins"]
                                                               if t["pfn"] and np.isfinite(t["eol"])] for r in use]))),
             share_interval_contains_twin_10_90=float(np.mean(wider)),
             n_twins=dict(median=float(np.median([r["n_twin"] for r in use])), total=int(np.sum([r["n_twin"] for r in use]))),
             pilot_pass_rate=med(np.array([r["pilot"]["n_pass"] / r["n_cand"] for r in use])),
             stage2_pass_rate=med(np.array([r["n_twin"] / max(r["n_kept_adm"], 1) for r in use])),
             example=use[ex]["base"],
             per_base=[dict(base=r["base"], family=r["family"], T_C=r["T_C"], n_twin=r["n_twin"], eol_twin=r["eol_twin"],
                            eol_rep=r["eol_rep"], pfn_shared=r["pfn_shared"], cov_shared=r["cov_shared"], cov_own=r["cov_own"])
                       for r in use])
    dump(S, out / "syn_summary.json")
    log(json.dumps({k: v for k, v in S.items() if k != "per_base"}, indent=1, default=float))


def cmd_example(a, log=print):
    """Copy the traces of the example base chosen by 'summary' (syn_summary.json 'example') to syn_example.json."""
    out = Path(a.out)
    bi = json.load(open(out / "syn_summary.json"))["example"]
    ex = json.load(open(out / f"syn_traj_{bi:03d}.json"))
    dump(ex, out / "syn_example.json", indent=None)
    log("example", bi, len(ex["twins"]))


# ------------------------------------------------------------------------------------------------ command line
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=("real", "group_refs", "bases", "run", "summary", "example"))
    ap.add_argument("i0", nargs="?", type=int, default=0, help="run: first base index")
    ap.add_argument("i1", nargs="?", type=int, default=10 ** 6, help="run: end base index (exclusive)")
    ap.add_argument("--weights", default=str(paths.WEIGHTS / "battpfn_s0.pt"), help="BattPFN checkpoint (default data/weights/battpfn_s0.pt)")
    ap.add_argument("--real", default=str(paths.REAL), help="processed real cells (default data/real)")
    ap.add_argument("--records", default=str(paths.RECORDS), help="records bundle for the k = 0 check of 'real' (default data/records)")
    ap.add_argument("--out", default=str(paths.RECORDS / "analysis" / "same_information"), help="output folder")
    ap.add_argument("--device", default=None, help="cuda or cpu (default: cuda if available)")
    a = ap.parse_args(argv)
    log = lambda *x: print(*x, flush=True)
    dict(real=cmd_real, group_refs=cmd_group_refs, bases=cmd_bases, run=cmd_run, summary=cmd_summary,
         example=cmd_example)[a.command](a, log)


if __name__ == "__main__":
    main()
