"""Shared command line of figures/<id>/build_data.py: recompute the record-derived numbers of a figure's data file.

The data file shipped with the records bundle (<records>/figures/<id>/data.json) holds everything a page draws. Some of
it comes from model runs on single example cells (trajectories, predictive bands, timings) and stays as shipped; every
number that is derived from the evaluation records, the summaries or the identifiability analysis is recomputed by the
figure's build_data.py from those outputs with this package's code, and either

  --check   compared with the shipped file (per panel: values equal, equal at the rounding of the shipped file, within a
            stated tolerance, different), exit status 1 on any difference, or
  --out D   written to D/data.json: the shipped file with the recomputed values put in.

    python figures/fig4/build_data.py --records data/records --check
    python figures/fig4/build_data.py --records data/records --out outputs/figures/data/fig4
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import sys
from collections import OrderedDict
from pathlib import Path

import numpy as np


def _plain(v):
    """numpy scalars / arrays -> Python values; NaN -> None (JSON null)."""
    if isinstance(v, dict):
        return {str(k): _plain(x) for k, x in v.items()}
    if isinstance(v, (list, tuple, np.ndarray)):
        return [_plain(x) for x in v]
    if isinstance(v, (np.bool_, bool)):
        return bool(v)
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating, float)):
        v = float(v)
        return None if math.isnan(v) else v
    return v


def _leaves(v, path):
    if isinstance(v, dict):
        for k, x in v.items():
            yield from _leaves(x, path + (k,))
    elif isinstance(v, list):
        for i, x in enumerate(v):
            yield from _leaves(x, path + (i,))
    else:
        yield path, v


def _get(d, path):
    for p in path:
        d = d[p]
    return d


def _set(d, path, v):
    for p in path[:-1]:
        d = d[p]
    d[path[-1]] = v


def _num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool)


class FigureData:
    """The shipped data file and the recomputed values put into it (one entry per leaf value)."""

    def __init__(self, shipped: dict):
        self.shipped = shipped
        self.data = copy.deepcopy(shipped)
        self.puts = []                      # (panel, path, new value, digits, tol)

    def get(self, *path):
        """Value of the shipped file (example-cell inputs, ids, the order of rows)."""
        return _get(self.shipped, path)

    def put(self, panel: str, path, value, digits: int | None = None, tol: float | None = None):
        """Recomputed value(s) at path (a tuple of keys / list positions; dicts and lists are put leaf by leaf).
        digits: the shipped file holds the value rounded to this many decimals (as the figure's build rounded it);
        tol: absolute tolerance, only where the value cannot be reproduced bit for bit (stated in the build script)."""
        for p, v in _leaves(_plain(value), tuple(path)):
            self.puts.append((panel, p, v, digits, tol))

    # ---------------------------------------------------------------------------------------------- check / write
    def compare(self, verbose: int = 5) -> bool:
        stats = OrderedDict(); bad = []
        for panel, path, new, digits, tol in self.puts:
            s = stats.setdefault(panel, dict(n=0, exact=0, rounded=0, tol=0, differ=0, digits=set(), tols=set()))
            s["n"] += 1
            try:
                old = _get(self.shipped, path)
            except (KeyError, IndexError, TypeError):
                s["differ"] += 1; bad.append((panel, path, new, "<missing in the shipped file>")); continue
            if old == new or (old is None and new is None):
                s["exact"] += 1
            elif _num(old) and _num(new) and digits is not None and round(new, digits) == old:
                s["rounded"] += 1; s["digits"].add(digits)
            elif _num(old) and _num(new) and tol is not None and abs(new - old) <= tol:
                s["tol"] += 1; s["tols"].add(tol)
            else:
                s["differ"] += 1; bad.append((panel, path, new, old))
        tot = dict(n=0, exact=0, rounded=0, tol=0, differ=0)
        for panel, s in stats.items():
            extra = []
            if s["rounded"]: extra.append(f"{s['rounded']} equal at the shipped rounding ({'/'.join(map(str, sorted(s['digits'])))} decimals)")
            if s["tol"]: extra.append(f"{s['tol']} within tolerance {'/'.join(f'{t:g}' for t in sorted(s['tols']))}")
            if s["differ"]: extra.append(f"{s['differ']} DIFFERENT")
            print(f"  {panel:44} {s['exact'] + s['rounded'] + s['tol']:5d}/{s['n']:<5d} match ({s['exact']} exact"
                  + ("; " + "; ".join(extra) if extra else "") + ")")
            for k in tot: tot[k] += s[k]
        print(f"  {'total':44} {tot['exact'] + tot['rounded'] + tot['tol']:5d}/{tot['n']:<5d} match ({tot['exact']} exact, "
              f"{tot['rounded']} at the shipped rounding, {tot['tol']} within tolerance, {tot['differ']} different)")
        for panel, path, new, old in bad[:verbose]:
            print(f"    differs: {panel} {'/'.join(map(str, path))}: recomputed {new!r}, shipped {old!r}")
        return not bad

    def write(self, out: Path) -> Path:
        for _, path, new, digits, _ in self.puts:
            _set(self.data, path, round(new, digits) if digits is not None and _num(new) else new)
        out.mkdir(parents=True, exist_ok=True)
        p = out / "data.json"
        p.write_text(json.dumps(self.data, ensure_ascii=False, separators=(",", ":")) + "\n")
        return p


def main(fig: str, compute, doc: str | None = None, argv=None):
    """Command line of a build_data.py: compute(records: Path, fd: FigureData) puts the recomputed values."""
    ap = argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--records", type=Path, required=True, help="records bundle: eval/, summary/, analysis/, figures/")
    ap.add_argument("--data", type=Path, help=f"shipped data file (default <records>/figures/{fig}/data.json)")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--check", action="store_true", help="compare the recomputed values with the shipped data file")
    g.add_argument("--out", type=Path, help="write <out>/data.json with the recomputed values")
    a = ap.parse_args(argv)
    src = a.data or a.records / "figures" / fig / "data.json"
    if not src.exists():
        sys.exit(f"{fig}: shipped data file {src} not found (scripts/download_records.py)")
    fd = FigureData(json.loads(src.read_text()))
    compute(a.records, fd)
    if a.check:
        print(f"{fig}: recomputed values against {src}")
        if not fd.compare():
            sys.exit(1)
    else:
        print("wrote", fd.write(a.out))
