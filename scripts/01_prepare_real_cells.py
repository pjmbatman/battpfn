"""Prepare the real cells: unpack the BatteryLife archives, process every cell, extract the test protocols, write the
metadata corrections and print the registry summary.

Steps (each resumable / repeatable):
  1. unzip       data/raw/<DATASET>.zip -> data/raw/unz/<DATASET>/ (skipped if present)
  2. process     per cell: cycle summaries and Q(v*) curves -> data/real/<DATASET>/<cell>.npz
                 (battpfn.data.process.process_dataset; GPU if available)
  3. protocols   test protocol of every processed cell from its raw cycles -> data/real/protocols.json
                 (battpfn.data.protocols.extract_protocols)
  4. meta fixes  partial-depth and test-temperature corrections -> data/real/meta_fixes.json
                 (battpfn.data.registry.write_meta_fixes)
  5. summary     evaluation registry with the physical-plausibility cleaning: cells, designs, excluded cells and the
                 cleaning counts -> data/real/registry_summary.json

Examples:
    python scripts/01_prepare_real_cells.py                         # all datasets in data/raw
    python scripts/01_prepare_real_cells.py --datasets CALCE UL_PUR --steps unzip process
"""
import argparse
import json
import os
import sys
import time
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from battpfn import paths                                  # noqa: E402
from battpfn.data.registry import DATASETS                 # noqa: E402

STEPS = ("unzip", "process", "protocols", "metafixes", "summary")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog=__doc__.split("\n\n", 1)[1])
    ap.add_argument("--datasets", nargs="+", default=DATASETS, choices=DATASETS, metavar="NAME")
    ap.add_argument("--raw", type=Path, default=paths.RAW, help="folder with the archives (default: data/raw)")
    ap.add_argument("--real", type=Path, default=paths.REAL, help="output folder (default: data/real)")
    ap.add_argument("--steps", nargs="+", default=list(STEPS), choices=STEPS)
    ap.add_argument("--device", default=None, help="cuda or cpu (default: cuda if available)")
    ap.add_argument("--nproc", type=int, default=4, help="processes for the protocol extraction")
    a = ap.parse_args()
    import torch
    dev = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    unz = a.raw / "unz"
    have = [d for d in a.datasets if (a.raw / f"{d}.zip").exists()]
    missing = sorted(set(a.datasets) - set(have))
    if missing:
        print(f"archives not found in {a.raw} (skipped): {missing}")
    t0 = time.time()
    if "unzip" in a.steps:
        for d in have:
            if (unz / d).exists():
                print(f"unzip {d}: present"); continue
            with zipfile.ZipFile(a.raw / f"{d}.zip") as z:
                z.extractall(unz)
            print(f"unzip {d}: done ({time.time() - t0:.0f}s)", flush=True)
    if "process" in a.steps:
        from battpfn.data.process import process_dataset
        for d in have:
            metas = process_dataset(d, str(unz), str(a.real), device=dev)
            print(f"process {d}: {len(metas)} cells ({time.time() - t0:.0f}s)", flush=True)
    if "protocols" in a.steps:
        from battpfn.data.protocols import extract_protocols
        extract_protocols(str(a.raw), str(a.real), have, str(a.real / "protocols.json"), nproc=a.nproc)
        print(f"protocols -> {a.real / 'protocols.json'} ({time.time() - t0:.0f}s)", flush=True)
    if "metafixes" in a.steps:
        from battpfn.data.registry import write_meta_fixes
        write_meta_fixes(a.real)
    if "summary" in a.steps:
        from battpfn import cells as C
        from battpfn.data.registry import build_registry, registry_summary
        cells, info, excluded = build_registry(a.real, qc=True)
        summ = registry_summary(info, excluded)
        summ["qc"] = dict(C.QC_STATS)
        with open(a.real / "registry_summary.json", "w") as f:
            json.dump(summ, f, indent=1)
        n_des = sum(1 for g in summ["groups"].values() if g["n"] >= 3)
        print(f"registry: {summ['n_cells']} cells in {len(summ['groups'])} designs ({n_des} with >= 3 cells); "
              f"excluded {len(excluded)}; cleaning {summ['qc']} -> {a.real / 'registry_summary.json'}")


if __name__ == "__main__":
    main()
