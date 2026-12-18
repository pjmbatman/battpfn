#!/usr/bin/env python
"""Copy the figure page sources from the authors' workspace into figures/ (maintainer script).

The figure pages (HTML/JavaScript that draw each figure from its data file) are developed in the authors' workspace.
This script re-creates figures/ from there, so every change is applied by script and can be repeated. It reads a
private manifest (a JSON list, or a Markdown file with one fenced ```json release-manifest``` block). Only entries with
"kind": "figure" are used:

  {"kind": "figure", "src": path relative to WORKSPACE, "dst": path relative to the release root,
   "mode": "js" | "html" | "fragment" | "css" | "copy",   how comments are removed (copy: unchanged bytes)
   "header": one-line description written at the top (optional),
   "title": <title> of an HTML page (optional),
   "subs": [[old, new], ...]   text substitutions applied after comment removal (paths, names); each must match,
   "resubs": [[regex, new], ...]   regular-expression substitutions applied after "subs"; each must match}
  {"kind": "figure", "content": JSON value, "dst": ...}   writes the value as a JSON file
  {"kind": "figure", "drop": [release paths]}             removes files that are no longer part of the kit

  python scripts/maintainer/sync_figures.py --workspace WORKSPACE --manifest MANIFEST [--check]

--check compares instead of writing and exits non-zero if figures/ differs from what the manifest produces.
"""
import argparse, json, re, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from jsstrip import strip_js, strip_html, strip_css                       # noqa: E402

RELEASE = Path(__file__).resolve().parents[2]


def read_manifest(path):
    text = Path(path).read_text()
    if str(path).endswith(".md"):
        m = re.search(r"```json release-manifest\n(.*?)\n```", text, re.S)
        if not m:
            sys.exit(f"no ```json release-manifest``` block in {path}")
        text = m.group(1)
    return [e for e in json.loads(text) if e.get("kind") == "figure"]


def render_entry(e, workspace):
    if "content" in e:
        return json.dumps(e["content"], indent=1, ensure_ascii=False) + "\n"
    mode = e.get("mode", "copy")
    src = Path(workspace) / e["src"]
    if mode == "copy":
        return src.read_bytes()
    s = src.read_text()
    s = {"js": strip_js, "html": strip_html, "css": strip_css, "fragment": lambda x: strip_html(x)}[mode](s)
    if e.get("title"):
        s = re.sub(r"<title>.*?</title>", f"<title>{e['title']}</title>", s, count=1, flags=re.S)
    for old, new in e.get("subs", []):
        if old not in s:
            raise SystemExit(f"substitution not found in {e['src']}: {old[:80]!r}")
        s = s.replace(old, new)
    for pat, new in e.get("resubs", []):
        s, n = re.subn(pat, new, s)
        if not n:
            raise SystemExit(f"regular expression not matched in {e['src']}: {pat[:80]!r}")
    if e.get("header"):
        if mode == "js":
            s = f"// {e['header']}\n" + s
        elif mode == "css":
            s = f"/* {e['header']} */\n" + s
        else:
            s = s.replace("<html", f"<!-- {e['header']} -->\n<html", 1) if "<html" in s[:300] else f"<!-- {e['header']} -->\n" + s
    return s


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workspace", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--release", default=str(RELEASE))
    ap.add_argument("--check", action="store_true", help="report differences, write nothing")
    a = ap.parse_args(argv)
    rel = Path(a.release); changed = []
    for e in read_manifest(a.manifest):
        for d in e.get("drop", []):
            p = rel / d
            if p.exists():
                changed.append(f"drop {d}")
                if not a.check: p.unlink()
        if "dst" not in e:
            continue
        out = render_entry(e, a.workspace); p = rel / e["dst"]
        old = (p.read_bytes() if isinstance(out, bytes) else p.read_text()) if p.exists() else None
        if old != out:
            changed.append(e["dst"])
            if not a.check:
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(out) if isinstance(out, bytes) else p.write_text(out)
    print(("differs: " if a.check else "updated: ") + (", ".join(changed) if changed else "nothing"))
    if a.check and changed:
        sys.exit(1)


if __name__ == "__main__":
    main()
