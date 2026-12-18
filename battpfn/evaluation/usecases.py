"""Use cases: which reference cells a query cell gets. Each use case changes one declared factor between the query cell and
its reference cells and gives the reference cells that would be at hand in practice.

  manufacturing       manufacturing variation: same design, identical nominal protocol, references drawn at random
                      (designs whose formation is not recorded per cell are excluded); k = 0, 1, 2, 4
  formation           formation change: UMich 2.36 Ah cells made with the baseline vs the fast formation, same protocol, both
                      directions; references drawn at random; relation label "same material, other design"; k = 0, 1, 2, 4
  current             current profile change: same design, the nominal protocols differ only in the current profile;
                      identifiable references: the nearest milder and harsher tested conditions, one (k = 2) or two (k = 4)
                      cells of each side (bracketing), or cells of the query's own condition if it is tested
  temperature         temperature change: as current, the protocols differ only in ambient temperature; brackets within
                      10.5 K
  current_random,     the same query cells and eligible references as current / temperature, drawn at random (k = 0, 1, 2, 4);
  temperature_random  used for the reference-configuration analysis (battpfn.analysis.identifiability)

Random references are drawn without looking at their lifetime, three times per query cell (rep), and a larger k only adds
reference cells (nested draws). Every use case draws from its own per-design random stream, so the episodes do not depend
on which other designs or use cases are evaluated. Protocols are compared as nominal cycler settings
(battpfn.data.registry.nominal_diff).
"""
import collections, itertools, zlib
import numpy as np

from ..data.registry import proto_diff, proto_classes, nominal_diff, change_class, _close
from .decode import eol

K_GRID = (0, 1, 2, 4)                       # numbers of reference cells
BRACKET_K_GRID = (0, 2, 4)                  # identifiable (bracketing) reference sets: one or two cells per side
MAXQ, REPS = 12, 3
USE_CASES = ("manufacturing", "formation", "current", "temperature", "current_random", "temperature_random")
# Fixed salt strings of the fine-tuning random streams (foundation model, k > 0), one per use case. They are opaque
# constants that define the released fine-tuning batches and must not change.
# Fixed random-stream tags of the fine-tuning draws (arbitrary strings; kept unchanged so that the released records are
# reproduced exactly; the random use cases share the tags of the bracketing ones).
_SALT = {"manufacturing": "case1", "formation": "case4", "current": "case2",
         "temperature": "case2t", "current_random": "case2", "temperature_random": "case2t"}
RELATION = {"manufacturing": 1, "current": 1, "temperature": 1, "current_random": 1,
            "temperature_random": 1, "formation": 2}


def grng(seed, g):
    """Per-design random generator: the episodes of one design do not depend on which other designs exist."""
    return np.random.default_rng([seed, zlib.crc32(g.encode())])


def _emit(rec, base, ev, qi, ctx, jh, k0_shared):
    """Evaluate one episode; k = 0 episodes are evaluated once per (query, prediction start) and shared. Episodes not
    selected by ev.want (filters / shard) are skipped without touching any random stream."""
    if not ev.want(base): return
    ev.cur_rel = RELATION[base["part"]]
    if len(ctx) == 0:
        key = (base["part"], qi, jh)
        if key in k0_shared: return
        res = ev.episode(qi, ctx, jh); k0_shared[key] = res
    else:
        model, in_ctx = ev.model_for(base, ctx, _SALT[base["part"]])
        res = ev.episode(qi, ctx, jh, model=model, in_ctx=in_ctx)
    if res:
        rec.append(dict(base, jh=int(jh), **res))


def _groups(info):
    G = collections.defaultdict(list)
    for r in info: G[r["group"]].append(r["i"])
    return G


def _base(part, info, qi, g, rep, k, kmax, ctx, **kw):
    return dict(part=part, case=part, group=g, family=info[qi]["family"], lab=info[qi]["lab"], q=info[qi]["name"],
                qi=int(qi), rep=rep, k=k, kmax=kmax, ctx=[info[c]["name"] for c in ctx], **kw)


def _pdist(info, ctx, qi):
    return float(np.mean([np.abs(np.subtract(info[c]["pvec"], info[qi]["pvec"])).sum() for c in ctx])) if len(ctx) else 0.0


def run_manufacturing(ev, info, log, k_grid=K_GRID):
    """Same design, identical protocol (proto_diff == [])."""
    rec = []; k0 = {}
    for g, ms in sorted(_groups(info).items()):
        if len(ms) < 3: continue
        rng = grng(1, g)
        ms = np.array(ms)
        cands = []
        for qi in ms:
            d = {int(o): proto_diff(info[qi]["proto"], info[o]["proto"]) for o in ms if o != qi}
            same = [o for o, f in d.items() if f == []]
            if info[qi]["formation_known"] and len(same) >= 2: cands.append((int(qi), same, d))
        if not cands: continue
        rng.shuffle(cands)
        for qi, pool, d in cands[:MAXQ]:
            kmax = max(k for k in k_grid if k <= len(pool))
            for rep in range(REPS):
                p_ord = rng.permutation(pool)
                for k in k_grid:
                    if k > kmax: continue
                    ctx = p_ord[:k]
                    fac = sorted(set(sum((d[c] for c in ctx), []))) if k else []
                    base = _base("manufacturing", info, qi, g, rep, k, kmax, ctx, factors=fac, pdist=_pdist(info, ctx, qi),
                                 ref_factors=[d[c] for c in ctx])
                    for jh in ev.horizons(qi):
                        _emit(rec, base, ev, qi, ctx, jh, k0)
        log(f"  manufacturing {g} n={len(ms)} queries={min(len(cands), MAXQ)} rows={len(rec)}")
    return rec


def _condition_candidates(info, ms, case):
    """[(query, eligible reference cells, nominal differences)] of one design: references of the same design whose
    nominal protocol differs from the query's only in the current profile (current) or only in ambient temperature."""
    out = []
    for qi in ms:
        d = {int(o): nominal_diff(info[qi], info[o]) for o in ms if o != qi}
        pool = [o for o, f in d.items() if change_class(f) == case]
        if len(pool) >= 2: out.append((int(qi), pool, d))
    return out


def run_condition_random(ev, info, log, k_grid=K_GRID, which=("current", "temperature")):
    """Current profile / temperature change with references drawn at random from all eligible cells (nested draws,
    k = 1, 2, 4). The draws mix every reference configuration (one other condition, one-sided conditions, bracketing,
    the query's own condition); they are classified afterwards from the protocols (battpfn.analysis.identifiability)."""
    rec = []; k0 = {}
    G = _groups(info)
    for case, seed in (("current", 4), ("temperature", 5)):
        if case not in which: continue
        part = f"{case}_random"
        for g, ms in sorted(G.items()):
            if len(ms) < 3: continue
            rng = grng(seed, g)
            cands = _condition_candidates(info, ms, case)
            if not cands: continue
            rng.shuffle(cands)
            for qi, pool, d in cands[:MAXQ]:
                kmax = max(k for k in k_grid if k <= len(pool))
                for rep in range(REPS):
                    p_ord = rng.permutation(pool)
                    for k in k_grid:
                        if k > kmax: continue
                        ctx = p_ord[:k]
                        fac = sorted(set(sum((d[c] for c in ctx), []))) if k else []
                        base = _base(part, info, qi, g, rep, k, kmax, ctx, factors=fac, pdist=_pdist(info, ctx, qi),
                                     ref_factors=[d[c] for c in ctx])
                        for jh in ev.horizons(qi):
                            _emit(rec, base, ev, qi, ctx, jh, k0)
            log(f"  {part} {g} queries={min(len(cands), MAXQ)} of {len(cands)} eligible rows={len(rec)}")
    return rec


# ------------------------------------------------------------------------------------------ identifiable reference sets
# Test conditions of the reference cells on the stress coordinate the model reads (its static inputs): temperature =
# 1000 / T (K); current = (ln charge C-rate, ln discharge C-rate). Cells within the tolerance of one level form one
# condition; 'below' = colder / milder, 'above' = hotter / harsher than the query (equal or opposite = neither).
T_BRACKET_MAX = 10.5      # K, close temperature bracket


def stress_coord(cells, i, case):
    m = cells[i]["meta"]
    if case == "temperature":
        return np.array([1000.0 / m["T_amb_K"]])
    return np.array([np.log(max(m["c_ch"], 1e-3)), np.log(max(m["c_dis"], 1e-3))])


def _same_level(a, b, case):
    if case == "temperature":
        return abs(1000.0 / a[0] - 1000.0 / b[0]) <= 0.5
    return all(_close(np.exp(x), np.exp(y)) for x, y in zip(a, b))


def _side(cq, cc, case):
    """-1 below (colder / milder), +1 above (hotter / harsher), 0 neither."""
    if case == "temperature":
        Tq, Tc = 1000.0 / cq[0], 1000.0 / cc[0]
        return 0 if abs(Tc - Tq) <= 0.5 else (1 if Tc > Tq else -1)
    lo = hi = False
    for x, y in zip(cq, cc):
        if _close(np.exp(x), np.exp(y)): continue
        if y > x: hi = True
        else: lo = True
    return 1 if hi and not lo else (-1 if lo and not hi else 0)


def conditions(cells, qi, pool, case):
    """Test conditions of the reference pool: members, median coordinate, distance to the query and side."""
    S = {int(c): stress_coord(cells, int(c), case) for c in pool}
    conds = []
    for c in sorted(S, key=lambda c: (tuple(S[c]), c)):
        for cd in conds:
            if _same_level(S[cd[0]], S[c], case): cd.append(c); break
        else:
            conds.append([c])
    sq = stress_coord(cells, qi, case)
    out = []
    for cd in conds:
        co = np.median(np.stack([S[c] for c in cd]), 0)
        out.append(dict(members=cd, coord=co, dist=round(float(np.linalg.norm(co - sq)), 6), side=_side(sq, co, case)))
    return out


def bracket_sets(cells, qi, pool, case, p_ord):
    """Identifiable reference sets of one query: {2: [nearest below, nearest above], 4: two cells from each side} (k = 4
    only if each side has two cells; the second cell of a side may come from its next-nearest condition), plus the
    bracket's metadata; ({}, None) if the pool does not bracket the query. Temperature: conditions within T_BRACKET_MAX
    of the query only. Inside a condition, cells in the order p_ord; ties in distance: the condition whose first cell
    comes first in p_ord."""
    pos = {int(c): j for j, c in enumerate(p_ord)}
    conds = conditions(cells, qi, pool, case)
    Tq = cells[qi]["meta"]["T_amb_K"]
    for cd in conds:
        cd["members"] = sorted(cd["members"], key=lambda c: pos[c]); cd["first"] = pos[cd["members"][0]]
        cd["dT"] = float(np.median([abs(cells[c]["meta"]["T_amb_K"] - Tq) for c in cd["members"]]))
    if case == "temperature":
        conds = [cd for cd in conds if cd["dT"] <= T_BRACKET_MAX]
    conds.sort(key=lambda cd: (cd["dist"], cd["first"]))
    sides = {s: [cd for cd in conds if cd["side"] == s] for s in (-1, 1)}
    if not sides[-1] or not sides[1]:
        return {}, None
    out = {2: [sides[-1][0]["members"][0], sides[1][0]["members"][0]]}
    two = [[c for cd in sides[s] for c in cd["members"]][:2] for s in (-1, 1)]
    if all(len(x) == 2 for x in two):
        out[4] = [two[0][0], two[1][0], two[0][1], two[1][1]]
    meta = dict(nbelow=len(sides[-1]), nabove=len(sides[1]), d_below=sides[-1][0]["dist"], d_above=sides[1][0]["dist"],
                dT_below=sides[-1][0]["dT"], dT_above=sides[1][0]["dT"])
    return out, meta


def run_condition(ev, info, log, k_grid=BRACKET_K_GRID, which=("current", "temperature")):
    """Current profile change and temperature change with the identifiable reference sets: references from the nearest
    test condition on each side of the query's (bracketing; temperature within 10 K), k = 2 (one per side) and k = 4
    (two per side); every query cell of a design whose pool brackets it, at most MAXQ per design, three repetitions
    (random order of the cells inside a condition)."""
    rec = []; k0 = {}
    G = _groups(info)
    for case, seed in (("current", 14), ("temperature", 15)):
        if case not in which: continue
        for g, ms in sorted(G.items()):
            if len(ms) < 3: continue
            rng = grng(seed, g)
            cands = [(qi, pool, d) for qi, pool, d in _condition_candidates(info, ms, case)
                     if bracket_sets(ev.cells, qi, pool, case, pool)[0]]
            if not cands: continue
            rng.shuffle(cands)
            for qi, pool, d in cands[:MAXQ]:
                for rep in range(REPS):
                    p_ord = [int(c) for c in rng.permutation(pool)]
                    sets, meta = bracket_sets(ev.cells, qi, pool, case, p_ord)
                    kmax = max(sets)
                    for k in k_grid:
                        if k and k not in sets: continue
                        ctx = sets[k] if k else []
                        fac = sorted(set(sum((d[c] for c in ctx), []))) if k else []
                        base = _base(case, info, qi, g, rep, k, kmax, ctx, factors=fac, pdist=_pdist(info, ctx, qi),
                                     ref_factors=[d[c] for c in ctx], **meta)
                        for jh in ev.horizons(qi):
                            _emit(rec, base, ev, qi, ctx, jh, k0)
            log(f"  {case} {g} queries={min(len(cands), MAXQ)} of {len(cands)} bracketed rows={len(rec)}")
    return rec


FORMATION_PAIRS = (("MICH-2.36Ah-BLform", "MICH-2.36Ah-MCform"),)   # baseline vs fast formation (UMich)


def run_formation(ev, info, log, k_grid=K_GRID):
    """Formation change: both directions, inside each identical-protocol class. Unit = ordered (base design B, variant
    design V, class); references = B cells of the class with a recorded SOH 0.80 endpoint, queries = V cells with one;
    nested draws rng [51, crc32(unit|query), rep]. group = unit id."""
    rec = []; k0 = {}
    G = _groups(info)
    gof = {info[ms[0]]["design"]: g for g, ms in G.items()}
    for pair in FORMATION_PAIRS:
        if not all(d in gof for d in pair): log(f"  formation {pair}: design missing, skipped"); continue
        for dB, dV in itertools.permutations(sorted(pair), 2):
            gB, gV = gof[dB], gof[dV]
            T = {i: eol(ev.cells[i]["cyc"]["efc_all"], ev.cells[i]["cyc"]["soh_all"], 0.80) for i in G[gB] + G[gV]}
            for ci, cl in enumerate(proto_classes(info, G[gB] + G[gV])):
                b = [i for i in cl if info[i]["group"] == gB and np.isfinite(T[i])]
                v = [i for i in cl if info[i]["group"] == gV and np.isfinite(T[i])]
                if not b or not v: continue
                uid = f"{dB}>{dV}|c{ci}"
                kmax = max(k for k in k_grid if k <= len(b))
                for qi in v:
                    for rep in range(REPS):
                        perm = [int(c) for c in np.random.default_rng([51, zlib.crc32(f"{uid}|{qi}".encode()), rep]).permutation(b)]
                        for k in k_grid:
                            if k > kmax: continue
                            ctx = perm[:k]
                            base = _base("formation", info, qi, uid, rep, k, kmax, ctx, base_design=dB, variant_design=dV,
                                         n_base=len(b), n_var=len(v), pdist=0.0)
                            for jh in ev.horizons(qi):
                                _emit(rec, base, ev, qi, ctx, jh, k0)
                log(f"  formation {uid} base={len(b)} queries={len(v)} rows={len(rec)}")
    return rec


def make_want(labs=None, groups=None, queries=None, ks=None, shard=None):
    """Episode selector. The shard key keeps everything that shares a fine-tuned copy in one shard
    (design, query, rep); repeated k = 0 rows are removed by merge()."""
    i_sh, n_sh = shard if shard else (0, 1)
    def want(b):
        if labs and b["lab"] not in labs: return False
        if groups and b["group"] not in groups: return False
        if queries and b["q"] not in queries: return False
        if ks is not None and b["k"] not in ks: return False
        if n_sh > 1:
            key = f"{b['part']}|{b['group']}|{b['q']}|{b['rep']}"
            if zlib.crc32(key.encode()) % n_sh != i_sh: return False
        return True
    return want
