"""Generate the prior tables used for training.

  --prior battpfn       physics-informed prior (configs/prior/battpfn.yaml): designs and cells sampled from the prior,
                        simulated on GPUs, turned into cell tables -> data/prior/battpfn/{train,train_ext,heldout}/
  --prior general_pfn   generic random-SCM prior of the General PFN (configs/prior/general_pfn.yaml), CPU only
                        -> data/prior/general_pfn/{set0,set1}/

Examples:
    python scripts/02_generate_prior.py --prior battpfn --gpus 0,1,2,3,4,5,6,7    # paper: 8 GPU workers
    CUDA_VISIBLE_DEVICES=2,3 python scripts/02_generate_prior.py --prior battpfn --gpus 0,1   # indices within the visible GPUs
    python scripts/02_generate_prior.py --prior battpfn --gpus 0 --scale 0.01 --out-root outputs/prior_small   # small test
    python scripts/02_generate_prior.py --prior general_pfn

Runs are resumable: finished tables are skipped.
"""
import argparse
import os
import sys
import time
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from battpfn import paths                                  # noqa: E402


def physics_jobs(cfg, root, scale=1.0, runs=None):
    from battpfn.prior.generate import job
    out = []
    for r in cfg["runs"]:
        if runs and r["name"] not in runs: continue
        nd = max(1, int(round(r["n_designs"] * scale)))
        jobs = []
        if r.get("heldout"):
            h = r["heldout"]
            jobs.append(job(root / h["out"], 0, max(1, int(round(h["n_designs"] * scale))), r["seed0"] + h["seed_offset"],
                            keep_raw=h.get("keep_raw", False), heldout=True))
        jobs += [job(root / r["out"], k, nd, r["seed0"] + k) for k in range(r["parts"])]
        out.append((r, jobs))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog=__doc__.split("\n\n", 1)[1])
    ap.add_argument("--prior", choices=("battpfn", "general_pfn"), default="battpfn")
    ap.add_argument("--config", type=Path, default=None, help="default: configs/prior/<prior>.yaml")
    ap.add_argument("--out-root", type=Path, default=paths.PRIOR, help="root of the output folders (default: data/prior)")
    ap.add_argument("--gpus", default=None, help="comma-separated GPU indices for the workers (physics prior), counted within "
                    "CUDA_VISIBLE_DEVICES; omitted: CPU workers (slower, and a different draw than the paper's GPU run)")
    ap.add_argument("--workers", type=int, default=None, help="override the worker count of every run (changes the draw)")
    ap.add_argument("--runs", nargs="+", default=None, help="only these runs of the config (e.g. main)")
    ap.add_argument("--scale", type=float, default=1.0, help="scale the number of designs / tasks (tests)")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config or paths.CONFIGS / "prior" / f"{a.prior}.yaml"))
    t0 = time.time()
    if a.prior == "general_pfn":
        from battpfn.prior.generic import generate_generic
        for s in cfg["sets"]:
            n = max(1, int(round(s["n_tasks"] * a.scale)))
            generate_generic(str(a.out_root / s["out"]), n, seed=s["seed"], chunk=max(1, int(round(cfg["chunk"] * a.scale))),
                             n_val=max(1, int(round(cfg["n_val"] * a.scale))))
        print(f"generic prior done ({time.time() - t0:.0f}s)")
        return
    from battpfn.prior.generate import generate
    gpus = a.gpus.split(",") if a.gpus else None
    ok = True
    for r, jobs in physics_jobs(cfg, a.out_root, a.scale, a.runs):
        print(f"run {r['name']}: {len(jobs)} parts -> {jobs[-1]['out']}", flush=True)
        ok &= generate(jobs, cfg["cells_per_design"], gpus=gpus, n_workers=a.workers or r.get("workers"))
    print(f"{'done' if ok else 'FAILED'} ({time.time() - t0:.0f}s)")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
