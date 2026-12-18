"""Download the BatteryLife processed datasets used in the paper (Zenodo record 17451571).

BatteryLife (Tan et al., "BatteryLife: A Comprehensive Dataset and Benchmark for Battery Life Prediction", KDD 2025)
redistributes public battery aging datasets in one processed format. This script fetches the 17 subsets listed in
battpfn.data.registry.DATASETS (about 28 GB) and the dataset READMEs into data/raw/:

    data/raw/<DATASET>.zip      one archive per subset (e.g. CALCE.zip, MATR.zip)
    data/raw/READMEs.zip        per-dataset descriptions (test conditions, original sources)

Downloads are resumable (HTTP range requests; a finished file gets a <name>.done marker) and are checked against the
MD5 checksums published with the record when the record metadata can be fetched.

Licence and citation: the data are subject to the licence stated on the Zenodo record and to the terms of the original
publishers of each dataset (see the READMEs). If you use them, cite BatteryLife and the original dataset papers.

Examples:
    python scripts/00_download_data.py                         # all subsets + READMEs
    python scripts/00_download_data.py --datasets CALCE UL_PUR # a subset
    python scripts/00_download_data.py --from-dir /path/to/zips   # copy archives downloaded elsewhere
"""
import argparse
import hashlib
import json
import os
import shutil
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from battpfn import paths                              # noqa: E402
from battpfn.data.registry import DATASETS             # noqa: E402

RECORD = "17451571"
FILE_URL = "https://zenodo.org/records/{record}/files/{name}?download=1"
API_URL = "https://zenodo.org/api/records/{record}"
EXTRA = ["READMEs"]


def record_checksums(record, timeout=30):
    """{file name: md5} from the record metadata, or {} if it cannot be fetched."""
    try:
        with urllib.request.urlopen(API_URL.format(record=record), timeout=timeout) as r:
            meta = json.load(r)
        return {f["key"]: f["checksum"].split(":", 1)[1] for f in meta.get("files", []) if f.get("checksum", "").startswith("md5:")}
    except Exception as e:                              # network policy, rate limits, API changes
        print(f"record metadata not available ({type(e).__name__}); checksums skipped")
        return {}


def md5sum(path, bs=1 << 22):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(bs), b""): h.update(b)
    return h.hexdigest()


def download(name, dest, record, md5=None, retries=5):
    """Resumable download of <name>.zip into dest; returns a status line."""
    fn = f"{name}.zip"; out = dest / fn; done = dest / f"{fn}.done"
    if done.exists():
        return f"{fn}: already done"
    url = FILE_URL.format(record=record, name=fn)
    for attempt in range(retries):
        have = out.stat().st_size if out.exists() else 0
        req = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
        try:
            with urllib.request.urlopen(req, timeout=60) as r, open(out, "ab" if have and r.status == 206 else "wb") as f:
                shutil.copyfileobj(r, f, 1 << 22)
            break
        except urllib.error.HTTPError as e:
            if e.code == 416:                           # range beyond the end: file complete
                break
            err = e
        except Exception as e:
            err = e
        time.sleep(5 * (attempt + 1))
    else:
        return f"{fn}: FAILED ({type(err).__name__}: {err})"
    if md5 and md5sum(out) != md5:
        return f"{fn}: CHECKSUM MISMATCH (delete it and rerun)"
    done.touch()
    return f"{fn}: done ({out.stat().st_size / 2**20:.0f} MB{', md5 ok' if md5 else ''})"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog=__doc__.split("\n\n", 1)[1])
    ap.add_argument("--datasets", nargs="+", default=DATASETS, choices=DATASETS, metavar="NAME",
                    help="subsets to fetch (default: all 17)")
    ap.add_argument("--dest", type=Path, default=paths.RAW, help="target folder (default: data/raw)")
    ap.add_argument("--from-dir", type=Path, default=None, help="copy <NAME>.zip from this folder instead of downloading")
    ap.add_argument("--record", default=RECORD, help="Zenodo record id")
    ap.add_argument("--jobs", type=int, default=4, help="parallel downloads")
    ap.add_argument("--no-readmes", action="store_true", help="skip READMEs.zip")
    a = ap.parse_args()
    a.dest.mkdir(parents=True, exist_ok=True)
    names = list(a.datasets) + ([] if a.no_readmes else EXTRA)
    if a.from_dir:
        for n in names:
            src = a.from_dir / f"{n}.zip"
            if not src.exists():
                print(f"{n}.zip: not in {a.from_dir}"); continue
            if not (a.dest / f"{n}.zip").exists():
                shutil.copy2(src, a.dest / f"{n}.zip")
            (a.dest / f"{n}.zip.done").touch()
            print(f"{n}.zip: copied")
        return
    sums = record_checksums(a.record)
    with ThreadPoolExecutor(a.jobs) as ex:
        for line in ex.map(lambda n: download(n, a.dest, a.record, sums.get(f"{n}.zip")), names):
            print(line, flush=True)


if __name__ == "__main__":
    main()
