"""Generation of physics-informed prior tables: sample designs and cells, simulate them, build cell tables.

One *part* = ``n_designs`` designs (plus formation-variant siblings) x ``cells_per_design`` cells, sampled with seed
``seed`` (battpfn.prior.sampler.sample_batch), simulated on one GPU (battpfn.prior.simulator.simulate) and written as

    <out>/part<k>.npz          raw simulation output (deleted after the table is built unless keep_raw)
    <out>/tab<k>.npz           cell table read by training (battpfn.model.Bank.from_files)
    <out>/tab<k>.stats.json    simulated / kept cells and the rejection reasons of the admissibility rules

Parts are distributed over worker processes (one GPU each); a worker runs its parts in sequence. The sampler keeps its
coordinate map across the parts of one worker (see battpfn.prior.sampler), so the worker layout is part of the seed:
``owner()`` reproduces the layout of the paper's tables. Files appear atomically (temporary name + rename) and reruns
skip finished tables.

GPU ids are indices within the GPUs visible to the calling process (CUDA_VISIBLE_DEVICES is respected); without GPUs
the workers run on the CPU and never initialise CUDA.

Library use: ``generate(jobs, cells_per_design, gpus, n_workers)``; command line: ``scripts/02_generate_prior.py``.
"""
import argparse
import json
import os
import subprocess
import sys
import time
import zlib

from pathlib import Path

import numpy as np

from ..cells import SCALARS, _Curve
from ..tokens import cell_table


# ------------------------------------------------------------------------------------------------ table builder
def admissible(z, i, soh, efc, reasons):
    """Rules for a usable virtual test (as for real tests): valid initial state, at least 8 recorded cycles, a first
    discharge covering most of the intended swing, no overheating (> 75 degC), a CC charge share >= 0.2, end of life
    (80 %) not before 30 EFC and no capacity jump > 2 % after 20 EFC."""
    def bad(r):
        reasons[r] = reasons.get(r, 0) + 1
        return False
    if not z["valid_init"][i]: return bad("invalid_init")
    fin = np.isfinite(soh)
    if fin.sum() < 8: return bad("died_early")
    pw = z["P_pw_hi"][i] - z["P_pw_lo"][i]
    dod = z["P_dod"][i]
    need = 0.3 * pw if pw > 0 else 0.6 * (dod if dod < 1 else 1)
    if not (z["Qd"][i, 0] >= need): return bad("low_first_Qd")
    if np.nanmax(z["T_max_true"][i]) - 273.15 > 75: return bad("hot")
    if not (z["cc_frac"][i, 0] >= 0.2): return bad("cc_too_short")
    b = np.where(np.minimum.accumulate(np.where(fin, soh, 9)) < 0.8)[0]
    if len(b) and efc[b[0]] < 30: return bad("eol_lt_30")
    d = np.diff(np.where(fin & (efc > 20), soh, np.nan))
    if np.isfinite(d).any() and np.nanmax(d) > 0.02: return bad("jump")
    return True


PROTO_KEYS = ("c_ch", "e_ch", "c_dis", "c_dis_st", "e_dis", "c_cut", "c_cut_d", "dod", "soc_hi", "pw_lo", "pw_hi", "T_amb",
              "V_max", "V_min", "t_rest1", "t_rest2", "kind_code")
CUR_KEYS = ("c_ch", "e_ch", "c_cut", "c_dis", "c_dis_st", "e_dis", "c_cut_d", "t_rest1", "t_rest2", "kind_code")
WIN_KEYS = ("dod", "soc_hi", "pw_lo", "pw_hi")


def protocol_ids(z):
    """Exact protocol id of every raw cell within its design: 0, 1, ..."""
    cols = [z["P_task_id"][:, None].astype(np.float64)]
    for k in PROTO_KEYS:
        a = z["P_" + k]
        cols.append(np.round(a.reshape(len(a), -1).astype(np.float64), 6))
    _, inv = np.unique(np.concatenate(cols, 1), axis=0, return_inverse=True)
    inv = inv.ravel()
    pid = np.zeros(len(inv), int)
    for t in np.unique(z["P_task_id"]):
        m = z["P_task_id"] == t
        _, pid[m] = np.unique(inv[m], return_inverse=True)
    return pid


def proto_components(z, idx):
    """Protocol-component ids of the kept cells (raw indices idx), unique within one table: current profile (pcur),
    ambient temperature in K (ptmp), window with (pwin) and without (pwin0) the design's voltage limits; plus the
    protocol factor tag and the formation-sibling flag."""
    def ids(keys):
        cols = [np.round(z["P_" + k][idx].reshape(len(idx), -1).astype(np.float64), 6) for k in keys]
        return np.unique(np.concatenate(cols, 1), axis=0, return_inverse=True)[1].ravel().astype(np.int32)
    return dict(pcur=ids(CUR_KEYS), ptmp=np.round(z["P_T_amb"][idx].astype(np.float64), 3).astype(np.float32),
                pwin=ids(WIN_KEYS + ("V_max", "V_min")), pwin0=ids(WIN_KEYS),
                ftag=z["P_ftag"][idx].astype(np.float32), form_sib=z["P_form_sib"][idx].astype(np.float32))


def synth_cells(z, rng, reasons, p_drop_T=0.4):
    """Admissible virtual cells of a raw part in the format of battpfn.tokens.cell_table. The SOH label is the capacity
    label over its median in the first 6 equivalent cycles; the temperature-rise feature is dropped for 40 % of the
    cells (many real datasets do not record it). Partial-window cells report their cycling window as V_min / V_max."""
    Ql = z["Q_label"]; pid = protocol_ids(z)
    Vlo, Vhi = z["Vc_min"], z["Vc_max"]
    cells = []
    for i in range(Ql.shape[0]):
        E = z["E"][i]; lab = Ql[i]
        m = (E <= 6) & np.isfinite(lab)
        if not m.any():
            reasons["no_label"] = reasons.get("no_label", 0) + 1
            continue
        qref = float(np.median(lab[m])); efc = E / qref; soh = lab / qref
        if not admissible(z, i, soh, efc, reasons): continue
        cyc = {"efc": efc, "soh": soh}
        for k in SCALARS: cyc[k] = z[k][i].astype(np.float64)
        cyc["Qd"] = z["Qd"][i] / qref
        cyc["Qdis_v"] = _Curve(z["Qdis_v"], i, qref); cyc["Qch_v"] = _Curve(z["Qch_v"], i, qref)
        if rng.random() < p_drop_T: cyc["dT_max"] = np.full_like(cyc["dT_max"], np.nan)
        e = slice(1, 8)
        meta = dict(V_min=float(Vlo[i]), V_max=float(Vhi[i]), T_amb_K=float(z["P_T_amb"][i]),
                    c_ch=float(np.nanmedian(z["c_ch_eff"][i][e])), c_dis=float(np.nanmedian(z["c_dis_eff"][i][e])),
                    group=int(z["P_task_id"][i]), family=str(z["P_pe_family"][i]), dod=float(z["P_dod"][i]), raw_i=i,
                    pid=int(pid[i]), mat=int(z["P_mat_id"][i]))
        cells.append(dict(cyc=cyc, meta=meta))
    return cells


def build_table(src, dst, tag):
    """Cell table dst (.npz) from the raw part src. tag (e.g. 'p3', held-out 'p0t') prefixes the design and material
    ids and seeds the feature-dropout stream."""
    t0 = time.time()
    with np.load(src) as zz:
        z = {k: zz[k] for k in zz.files}
    reasons = {}
    cells = synth_cells(z, np.random.default_rng(zlib.crc32(tag.encode())), reasons)
    if not cells:
        raise RuntimeError(f"{src}: no admissible cells ({reasons}); use more designs per part")
    tabs = [cell_table(c) for c in cells]
    save = dict(T=np.stack([t["T"] for t in tabs]), end=np.array([t["end"] for t in tabs], np.float32),
                FL=np.stack([t["FL"] for t in tabs]).astype(np.float16), FT=np.stack([t["FT"] for t in tabs]).astype(np.float16),
                S=np.stack([t["S"] for t in tabs]), lens=np.array([len(t["efc_c"]) for t in tabs]),
                FC=np.concatenate([t["FC"] for t in tabs]).astype(np.float16), EC=np.concatenate([t["efc_c"] for t in tabs]),
                group=np.array([f"{tag}:{t['group']}" for t in tabs]), family=np.array([t["family"] for t in tabs]),
                pid=np.array([c["meta"]["pid"] for c in cells]), raw_i=np.array([c["meta"]["raw_i"] for c in cells]),
                mat=np.array([f"{tag}:m{c['meta']['mat']}" for c in cells]),
                **proto_components(z, np.array([c["meta"]["raw_i"] for c in cells], int)))
    np.savez(dst, **save)
    st = dict(n_sim=int(len(z["Q_label"])), n_keep=len(tabs), reasons=reasons, n_tasks=int(len(np.unique(z["P_task_id"]))),
              sim_seconds=float(z["sim_seconds"]), build_seconds=time.time() - t0)
    with open(dst.replace(".npz", ".stats.json"), "w") as f:
        json.dump(st, f, indent=1)
    print(f"{src}: {len(tabs)} / {st['n_sim']} cells -> {dst} ({time.time() - t0:.0f}s) {reasons}", flush=True)


# ------------------------------------------------------------------------------------------------ generation
def _env(**extra):
    """Environment of the child processes: the package importable without installation."""
    root = str(Path(__file__).resolve().parents[2])
    pp = os.environ.get("PYTHONPATH")
    return dict(os.environ, PYTHONPATH=root + (os.pathsep + pp if pp else ""), **extra)


def job(out, part, n_designs, seed, keep_raw=False, heldout=False, cycles=320):
    """One part of a generation run (cycles: maximum number of recorded cycles per cell; 320 in the paper)."""
    return dict(out=str(out), part=int(part), n_designs=int(n_designs), seed=int(seed), keep_raw=bool(keep_raw),
                tag=f"p{part}" + ("t" if heldout else ""), cycles=int(cycles))


def owner(j, n_workers, heldout_first):
    """Worker of job j. With a held-out job first, it gets its own worker (n_workers - 1) and training part k goes to
    worker k % (n_workers - 1); otherwise job j goes to worker j % n_workers."""
    if not heldout_first or n_workers < 2: return j % n_workers
    return n_workers - 1 if j == 0 else (j - 1) % (n_workers - 1)


def run_worker(jobs, cells_per_design, w, n_workers, heldout_first, device="cpu"):
    """Run the jobs owned by worker w in sequence; table builds run as subprocesses (at most 3 at a time)."""
    from .sampler import sample_batch
    from .simulator import simulate
    builds = []
    for j, jb in enumerate(jobs):
        if owner(j, n_workers, heldout_first) != w: continue
        out, part = jb["out"], jb["part"]
        os.makedirs(out, exist_ok=True)
        raw, tab = f"{out}/part{part}.npz", f"{out}/tab{part}.npz"
        if os.path.exists(tab): continue                                    # resumable
        if not os.path.exists(raw):
            t0 = time.time()
            P = sample_batch(jb["n_designs"], cells_per_design, seed=jb["seed"])
            res = simulate(P, J=jb.get("cycles", 320), seed=jb["seed"], device=device)
            dt = time.time() - t0
            np.savez(f"{out}/tmp_part{part}.npz", **res, sim_seconds=dt,
                     **{f"P_{k}": v for k, v in P.items() if k not in ("U_pe", "U_ne")})
            os.replace(f"{out}/tmp_part{part}.npz", raw)
            print(f"part {out}/{part}: {len(P['task_id'])} cells ({jb['n_designs']} designs) in {dt:.0f}s", flush=True)
        tmp = f"{out}/tmp_tab{part}"
        cmd = [sys.executable, "-m", "battpfn.prior.generate", "build", raw, f"{tmp}.npz", jb["tag"]]
        post = [(f"{tmp}.stats.json", f"{out}/tab{part}.stats.json"), (f"{tmp}.npz", tab)]
        builds.append((subprocess.Popen(cmd, env=_env()), post, None if jb["keep_raw"] else raw))
        builds = _reap(builds, 2)
    return _reap(builds, 0, final=True)


_CODES = []


def _reap(builds, keep, final=False):
    """Wait until at most `keep` builds run; finished builds get their files renamed (atomic) and raw parts removed."""
    while True:
        left = []
        for p, post, rm in builds:
            if p.poll() is None:
                left.append((p, post, rm)); continue
            _CODES.append(p.returncode)
            if p.returncode == 0:
                for a, b in post: os.replace(a, b)
                if rm: os.remove(rm)
        builds = left
        if len(builds) <= keep: break
        time.sleep(2)
    return list(_CODES) if final else builds


def visible_gpus(gpus):
    """Physical device ids of the requested GPU indices. The indices count within the GPUs visible to this process, so
    `CUDA_VISIBLE_DEVICES=2,3 ... --gpus 0,1` runs the workers on GPUs 2 and 3."""
    vis = os.environ.get("CUDA_VISIBLE_DEVICES")
    if vis is None:
        return [str(g) for g in gpus]
    vis = [v.strip() for v in vis.split(",") if v.strip()]
    if not vis:
        raise SystemExit("no GPU is visible (CUDA_VISIBLE_DEVICES is empty); run without --gpus for CPU workers")
    return [vis[int(g)] for g in gpus]


def generate(jobs, cells_per_design, gpus=None, n_workers=None, log_dir=None):
    """Run all jobs over n_workers worker processes (default: one per GPU, plus one for a held-out job), GPUs assigned
    round-robin. gpus=None: CPU workers that never initialise CUDA (a valid but different draw than the GPU run of the
    paper, whose random streams come from the GPU generator). Returns True if every table exists."""
    heldout_first = jobs[0]["tag"].endswith("t")
    dev_ids = visible_gpus(gpus) if gpus else None
    device = "cuda" if dev_ids else "cpu"
    W = n_workers or ((len(dev_ids) if dev_ids else 1) + (1 if heldout_first else 0))
    log_dir = log_dir or jobs[-1]["out"]
    os.makedirs(log_dir, exist_ok=True)
    spec = os.path.join(log_dir, "jobs.json")
    with open(spec, "w") as f:
        json.dump(dict(jobs=jobs, cells_per_design=cells_per_design, n_workers=W, heldout_first=heldout_first), f, indent=1)
    t0 = time.time(); ws = []
    for w in range(W):
        env = _env(CUDA_VISIBLE_DEVICES=dev_ids[w % len(dev_ids)] if dev_ids else "")
        log = open(os.path.join(log_dir, f"worker{w}.log"), "a")
        ws.append(subprocess.Popen([sys.executable, "-m", "battpfn.prior.generate", "worker", spec, str(w), "--device", device],
                                   env=env, stdout=log, stderr=subprocess.STDOUT))
    codes = [p.wait() for p in ws]
    missing = [f"{j['out']}/tab{j['part']}.npz" for j in jobs if not os.path.exists(f"{j['out']}/tab{j['part']}.npz")]
    n = sum(j["n_designs"] for j in jobs)
    print(f"{'done' if not missing and not any(codes) else 'FAILED'}: {len(jobs)} parts, {n} designs, {W} workers, "
          f"wall {time.time() - t0:.0f}s" + (f", missing {missing}" if missing else ""), flush=True)
    return not missing and not any(codes)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Internal entry points of the generator (use scripts/02_generate_prior.py).")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="build one cell table from a raw part")
    b.add_argument("src"); b.add_argument("dst"); b.add_argument("tag")
    w = sub.add_parser("worker", help="run the jobs of one worker")
    w.add_argument("spec"); w.add_argument("w", type=int); w.add_argument("--device", default="cpu")
    a = ap.parse_args(argv)
    if a.cmd == "build":
        build_table(a.src, a.dst, a.tag)
    else:
        with open(a.spec) as f:
            sp = json.load(f)
        codes = run_worker(sp["jobs"], sp["cells_per_design"], a.w, sp["n_workers"], sp["heldout_first"], a.device)
        print(f"worker {a.w}/{sp['n_workers']} done, table builds exit {codes}", flush=True)
        sys.exit(1 if any(codes) else 0)


if __name__ == "__main__":
    main()
