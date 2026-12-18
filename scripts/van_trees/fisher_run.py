"""Finite-difference Jacobians of the deterministic simulator for every selected design and protocol.

For design d and protocol p the batch holds: the base cell (theta0, nuisance 0), theta_i +- h sd_i (one-sided +h, +2h for
switched-off mechanisms), and cell nuisance nu_j +- h sd_j. Saved per design: grid, Q / Vd / Vc / t_cv (cells x grid),
and the index table. Usage: python fisher_run.py designs.pkl OUTDIR STEP [--only G:i,...] [--workers W]
"""
import sys, os, time, pickle, json
import numpy as np
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
NT = 2
PROTOS = [("T15", 0.4, 15.0), ("T25", 0.4, 25.0), ("T35", 0.4, 35.0), ("T45", 0.4, 45.0), ("T55", 0.4, 55.0),
          ("I05", 0.5, 25.0), ("I07", 0.7, 25.0), ("I10", 1.0, 25.0), ("I20", 2.0, 25.0), ("I25", 2.5, 25.0),
          ("I40", 4.0, 25.0), ("Tm5", 0.4, -5.0),
          ("T05", 0.4, 5.0), ("T10", 0.4, 10.0), ("T20", 0.4, 20.0), ("T30", 0.4, 30.0), ("T40", 0.4, 40.0), ("T50", 0.4, 50.0)]


def one(args):
    import torch; torch.set_num_threads(NT)
    import fim_lib as F
    key, t, outdir, step = args
    fn = f"{outdir}/{key}.npz"
    if os.path.exists(fn): return key, "skip"
    t0 = time.time()
    th, nu = F.theta_spec(t), F.nuis_spec(t)
    # base run: grid extent
    base = [F.make_cell(t, F.protocol(t, c_ch=c, T_C=T)) for _, c, T in PROTOS]
    g0 = F.e_grid(5000, 0.05)
    o0 = F.run_fixed(F.to_P(base, [t["u_pe"]] * len(base), [t["u_ne"]] * len(base)), g0, features=False)
    e7 = F.eol(g0, o0["Q"], 0.7); e8 = F.eol(g0, o0["Q"], 0.8)
    E_end = float(min(5000.0, np.nanmax(np.where(np.isfinite(e7), e7, 5000.0)) * 1.05))
    E_end = max(E_end, 120.0)
    grid = F.e_grid(E_end, 0.04)
    cells, rows = [], []
    for pi, (pn, c, T) in enumerate(PROTOS):
        pr = F.protocol(t, c_ch=c, T_C=T)
        cells.append(F.make_cell(t, pr)); rows.append((pi, "base", -1, 0.0))
        for i, (n, kind, sd, fd) in enumerate(th):
            h = step * sd
            for s_ in ((+1.0, -1.0) if fd == "c" else (+1.0, +2.0)):
                tt = F.apply_theta(t, n, kind, s_ * h)                       # protocol rebuilt: V_max / V_min, rate cap
                cells.append(F.make_cell(tt, F.protocol(tt, c_ch=c, T_C=T))); rows.append((pi, "th", i, s_ * h))
        for j, (n, sd) in enumerate(nu):
            h = step * sd
            for s_ in (+1.0, -1.0):
                cells.append(F.make_cell(t, pr, {n: s_ * h})); rows.append((pi, "nu", j, s_ * h))
    P = F.to_P(cells, [t["u_pe"]] * len(cells), [t["u_ne"]] * len(cells))
    o = F.run_fixed(P, grid, features=True)
    np.savez(fn + ".tmp.npz", grid=grid, Q=o["Q"], Vd=o["Vd"], Vc=o["Vc"], tcv=o["tcv"],
             rows_p=np.array([r[0] for r in rows]), rows_k=np.array([r[1] for r in rows]),
             rows_i=np.array([r[2] for r in rows]), rows_h=np.array([r[3] for r in rows]),
             th=json.dumps(th), nu=json.dumps(nu), protos=json.dumps(PROTOS), e8_base=e8, e7_base=e7, step=step)
    os.replace(fn + ".tmp.npz", fn)
    return key, f"{len(cells)} cells, K={len(grid)}, {time.time() - t0:.0f}s"


def main(argv):
    dp, outdir, step = argv[0], argv[1], float(argv[2])
    W = int(argv[argv.index("--workers") + 1]) if "--workers" in argv else 8
    os.makedirs(outdir, exist_ok=True)
    sel = pickle.load(open(dp, "rb"))["sel"]
    jobs = [(f"{g}{i:02d}", t, outdir, step) for g in ("T", "O", "P") for i, t in enumerate(sel[g])]
    if "--only" in argv:
        keep = set(argv[argv.index("--only") + 1].split(","))
        jobs = [j for j in jobs if j[0] in keep]
    t0 = time.time()
    with Pool(W, maxtasksperchild=1) as pool:
        for key, msg in pool.imap_unordered(one, jobs):
            print(f"{key}: {msg}  [{time.time() - t0:.0f}s]", flush=True)
    print("RUN_DONE", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
