#!/usr/bin/env python
"""Install the evaluation records (data/records).

The records are everything the tables and figures are made from (reproduction path A, no GPU needed). The real cells
are not part of the data record: they are downloaded from the BatteryLife collection and processed with
scripts/00_download_data.py and 01_prepare_real_cells.py, and are needed only for new predictions and for re-evaluating
the models (scripts/05_evaluate.py).

The files are downloaded from Zenodo (https://doi.org/10.5281/zenodo.25155076), checksums verified:
  python scripts/download_records.py
From a local copy of the data record:
  python scripts/download_records.py --from-dir /path/to/battpfn_data [--link]
"""
import argparse, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from battpfn import assets

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--from-dir", default=None, help="local copy of the data record (folder with records/, SHA256SUMS)")
    ap.add_argument("--link", action="store_true")
    ap.add_argument("--no-verify", action="store_true")
    a = ap.parse_args()
    groups = ["records"]
    if a.from_dir: assets.install_from_dir(a.from_dir, groups, link=a.link, verify=not a.no_verify)
    else: assets.download(groups)
