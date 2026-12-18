#!/usr/bin/env python
"""Install the trained networks into data/weights (BattPFN seeds 0-2, general PFN seeds 0-2, real-data foundation model
folds).

The files are downloaded from Zenodo (https://doi.org/10.5281/zenodo.25155076), checksums verified:
  python scripts/download_weights.py
From a local copy of the data record:
  python scripts/download_weights.py --from-dir /path/to/battpfn_data            (copies, checksums verified)
  python scripts/download_weights.py --from-dir /path/to/battpfn_data --link     (symbolic links instead of copies)
"""
import argparse, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from battpfn import assets

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--from-dir", default=None, help="local copy of the data record (folder with weights/ and SHA256SUMS)")
    ap.add_argument("--link", action="store_true")
    ap.add_argument("--no-verify", action="store_true")
    a = ap.parse_args()
    if a.from_dir: assets.install_from_dir(a.from_dir, ["weights"], link=a.link, verify=not a.no_verify)
    else: assets.download(["weights"])
