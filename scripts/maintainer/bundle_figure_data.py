#!/usr/bin/env python
"""Copy the figure data files from the authors' workspace into a records bundle (maintainer script).

The figure pages draw the data files of the paper figures. This script copies them from the workspace into
<bundle>/figures/<id>/ (the bundle becomes data/records/ of the release), keeping only what the pages read. It reads the
same private manifest as sync_figures.py; only entries with "kind": "figure-data" are used:

  {"kind": "figure-data", "src": path relative to WORKSPACE, "dst": path relative to the bundle root,
   "drop": [key paths not read by the page, e.g. "meta.sources" or "cases[].designs[].source"; [] = every list element],
   "values": {key path: {old: new}}     renames of single values (ids the page compares with),
   "text": {key path: [[regex, new], ...]}   edits of text values the page shows (each must match)}
  {"kind": "figure-data", "src": ..., "dst": ..., "copy": true}   a release output (e.g. analysis/) copied unchanged

Every file also gets the public names the page sources get from sync_figures.py: workspace use-case ids are replaced by
the use-case names (keys and string values) and the old name of the foundation model by its current one.

  python scripts/maintainer/bundle_figure_data.py --workspace WORKSPACE --manifest MANIFEST --out BUNDLE [--check]

--check compares instead of writing and exits non-zero if the bundle differs from what the manifest produces.
"""
import argparse, json, re, sys
from pathlib import Path

IDS = [(re.compile(r"\bcase2t\b"), "temperature"), (re.compile(r"\bcase2\b"), "current"),
       (re.compile(r"\bcase1\b"), "manufacturing"), (re.compile(r"\bcase4\b"), "formation"),
       (re.compile(r"\bcase3m\b"), "other_design"), (re.compile(r"\bdev_only\b"), "setting_only")]
NAMES = [("Real-data Transformer", "Foundation model")]


def read_manifest(path):
    text = Path(path).read_text()
    if str(path).endswith(".md"):
        m = re.search(r"```json release-manifest\n(.*?)\n```", text, re.S)
        if not m:
            sys.exit(f"no ```json release-manifest``` block in {path}")
        text = m.group(1)
    return [e for e in json.loads(text) if e.get("kind") == "figure-data"]


def public(s):
    for p, n in IDS:
        s = p.sub(n, s)
    for a, b in NAMES:
        s = s.replace(a, b)
    return s


def rename(x):
    if isinstance(x, dict):
        out = {}
        for k, v in x.items():
            k2 = public(k)
            if k2 in out and k2 != k:
                raise SystemExit(f"renaming key {k!r} collides with an existing key {k2!r}")
            out[k2] = rename(v)
        return out
    if isinstance(x, list):
        return [rename(v) for v in x]
    return public(x) if isinstance(x, str) else x


def _split(path):
    return [p for p in re.split(r"\.(?![^\[]*\])", path) if p]


def _visit(x, parts, fn, path=""):
    """Call fn(container, key) for every match of the key path parts below x; returns the number of matches."""
    if not parts:
        return 0
    head, rest = parts[0], parts[1:]
    m = re.fullmatch(r"([^\[]*)((?:\[\])*)", head)
    key, nlist = m.group(1), m.group(2).count("[]")
    if key == "" and nlist:                                    # the value itself is a list ("[].key")
        items = [x]
    elif not isinstance(x, dict) or key not in x:
        return 0
    elif not rest and not nlist:
        fn(x, key); return 1
    else:
        items = [x[key]]
    for _ in range(nlist):
        items = [v for it in items if isinstance(it, list) for v in it]
    if not rest:
        raise SystemExit(f"key path ends in a list: {path}")
    return sum(_visit(it, rest, fn) for it in items)


def build(e, workspace):
    if e.get("copy"):                                          # a release output bundled as it is
        return (Path(workspace) / e["src"]).read_text()
    data = json.loads((Path(workspace) / e["src"]).read_text())
    for path in e.get("drop", []):
        if not _visit(data, _split(path), lambda c, k: c.pop(k)):
            raise SystemExit(f"{e['src']}: drop path not found: {path}")
    for path, ren in e.get("values", {}).items():
        def sub(c, k):
            if c[k] in ren: c[k] = ren[c[k]]
        if not _visit(data, _split(path), sub):
            raise SystemExit(f"{e['src']}: value path not found: {path}")
    for path, subs in e.get("text", {}).items():
        for pat, new in subs:
            n = [0]
            def sub(c, k):
                c[k], m = re.subn(pat, new, c[k]); n[0] += m
            _visit(data, _split(path), sub)
            if not n[0]:
                raise SystemExit(f"{e['src']}: text not matched at {path}: {pat!r}")
    data = rename(data)
    return json.dumps(data, ensure_ascii=False, separators=(",", ":")) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workspace", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True, help="bundle root (data/records of the release)")
    ap.add_argument("--check", action="store_true", help="report differences, write nothing")
    a = ap.parse_args(argv)
    changed = []
    for e in read_manifest(a.manifest):
        out, p = build(e, a.workspace), Path(a.out) / e["dst"]
        if not p.exists() or p.read_text() != out:
            changed.append(e["dst"])
            if not a.check:
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(out)
    print(("differs: " if a.check else "updated: ") + (", ".join(changed) if changed else "nothing"))
    if a.check and changed:
        sys.exit(1)


if __name__ == "__main__":
    main()
