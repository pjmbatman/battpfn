"""Regenerate the paper figures (Figs 1-8) and the Electronic Supplementary Information (ESI) items.

Every figure is an HTML/JavaScript page in figures/<id>/ that draws one SVG from its data file(s). This script
  1. collects the page sources (figures/) and the figure data (<records>/figures/<id>/, or freshly built from the
     evaluation records with --build-data) into <out>/site/,
  2. serves that folder locally and opens each page in headless Chromium (Playwright),
  3. writes <id>.svg and <id>.pdf (page size = the SVG size, 171 mm wide) to <out>/; ESI text items (notes, tables)
     are printed to PDF, and with --all every ESI item together to esi.pdf. ESI figures drawn by a paper figure's page
     ("views" in figures/esi/items.json, e.g. Fig 8 for one use case) are written as esi_<item>_<view>.svg / .pdf.

  python scripts/07_make_figures.py --all
  python scripts/07_make_figures.py --fig 4
  python scripts/07_make_figures.py --esi robustness          # an ESI item by name (figures/esi/items.json) or number (S7)
  python scripts/07_make_figures.py --fig 5 --build-data      # rebuild the data file from the records first

Requires: pip install playwright && python -m playwright install chromium.
"""
from __future__ import annotations

import argparse
import functools
import http.server
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIGURES = ROOT / "figures"
sys.path.insert(0, str(ROOT))

# figure id -> data files the page fetches and the URL query of the paper version
SPECS = {
    "fig1": dict(data=["tasks.json", "traj.json", "figdata.json"], query=""),
    "fig2": dict(data=["figdata.json", "panel_c.json", "cycle.json"], query=""),
    "fig3": dict(data=["data.json"], query=""),
    "fig4": dict(data=["data.json"], query="?print=1"),
    "fig5": dict(data=["data.json"], query="?print=1"),
    "fig6": dict(data=["data.json"], query="?print=1"),
    "fig7": dict(data=["data.json"], query="?print=1"),
    "fig8": dict(data=["data.json"], query="?print=1"),
}
ESI_ITEMS = json.loads((FIGURES / "esi" / "items.json").read_text())   # order, names and labels of the ESI items
for _it in ESI_ITEMS:
    SPECS[f"esi/{_it['slug']}"] = dict(kind=_it["kind"], query="?print=1", views=_it.get("views", []),
                                      data=["data.json"] if _it["kind"] == "figure" and not _it.get("views") else [])
CHROME_ARGS = ["--no-sandbox", "--use-angle=swiftshader", "--enable-unsafe-swiftshader"]


def out_name(fid: str) -> str:
    return fid.replace("esi/", "esi_")


def esi_id(key: str) -> str:
    """ESI item by name ('robustness') or by its position in the ESI ('S7' = the seventh item)."""
    names = [it["slug"] for it in ESI_ITEMS]
    if key in names:
        return f"esi/{key}"
    m = re.fullmatch(r"[Ss](\d+)", key)
    if m and 1 <= int(m.group(1)) <= len(names):
        return f"esi/{names[int(m.group(1)) - 1]}"
    raise SystemExit(f"unknown ESI item {key!r}; names: {', '.join(names)}")


# ------------------------------------------------------------------------------------------------ data
def build_data(fid: str, records: Path, dest: Path) -> None:
    """Run figures/<id>/build_data.py, which writes the page's data files into dest."""
    script = FIGURES / fid / "build_data.py"
    env = dict(os.environ, PYTHONPATH=str(ROOT) + os.pathsep + os.environ.get("PYTHONPATH", ""))
    subprocess.run([sys.executable, str(script), "--records", str(records), "--out", str(dest)], check=True, env=env)


def assemble_site(ids: list[str], records: Path, site: Path, rebuild: bool, built: Path) -> None:
    """Copy page sources and data files into one static folder (the pages fetch their data by relative URL)."""
    if site.exists():
        shutil.rmtree(site)
    shutil.copytree(FIGURES, site, ignore=shutil.ignore_patterns("*.py", "__pycache__", "README.md"))
    views = [v["page"] for fid in ids for v in SPECS[fid].get("views", [])]       # pages that draw ESI views need their data
    for fid in ids + [v for v in dict.fromkeys(views) if v not in ids]:
        spec = SPECS[fid]
        if not spec["data"]:
            continue
        src = records / "figures" / fid
        has_builder = (FIGURES / fid / "build_data.py").exists()
        if has_builder and (rebuild or not all((src / f).exists() for f in spec["data"])):
            src = built / fid
            print(f"[{fid}] building data from {records}")
            build_data(fid, records, src)
        for f in spec["data"]:
            if not (src / f).exists():
                raise FileNotFoundError(f"{fid}: missing data file {src / f}" + (" (run with --build-data)" if has_builder else
                                        " (bundled figure input: scripts/download_records.py)"))
            shutil.copy(src / f, site / fid / f)
        frag = FIGURES / fid / "build_fragment.py"               # ESI tables written from the data file
        if frag.exists():
            subprocess.run([sys.executable, str(frag), str(site / fid / "data.json"), str(site / fid / "fragment.html")],
                           check=True)


# ------------------------------------------------------------------------------------------------ server
class _Quiet(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()


def serve(folder: Path):
    handler = functools.partial(_Quiet, directory=str(folder))
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd, f"http://127.0.0.1:{httpd.server_address[1]}"


# ------------------------------------------------------------------------------------------------ render
def clean_svg(s: str) -> str:
    s = re.sub(r'<g class="hov">.*?</g>', "", s, flags=re.S)       # hover targets of the interactive view
    s = s.replace("&nbsp;", "&#160;")                               # HTML entity -> XML character reference
    ET.fromstring(s)                                                # must parse as XML
    return s


def svg_to_pdf(page, svg: str, pdf: Path) -> None:
    W, H = map(float, re.search(r'viewBox="[0-9.\-]+ [0-9.\-]+ ([0-9.]+) ([0-9.]+)"', svg).groups())
    page.set_content(f'<!DOCTYPE html><html><head><meta charset="utf-8"><style>@page{{size:{W}mm {H}mm;margin:0}}'
                     f'html,body{{margin:0;padding:0}}svg{{display:block;width:{W}mm;height:{H}mm}}</style></head>'
                     f'<body>{svg}</body></html>')
    page.pdf(path=str(pdf), prefer_css_page_size=True, margin=dict(top="0", right="0", bottom="0", left="0"))


def print_page(browser, url: str, pdf: Path, timeout_s: int = 120) -> list:
    """Print an ESI text page (KaTeX typeset) to PDF."""
    page = browser.new_page(); errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.goto(url, wait_until="networkidle")
    page.wait_for_function("document.body.getAttribute('data-math') === '1'", timeout=timeout_s * 1000)
    page.pdf(path=str(pdf), prefer_css_page_size=True)
    page.close()
    return errors


def render_svg(browser, base: str, fid: str, out: Path, site: Path, timeout_s: int = 900, view: dict | None = None) -> dict:
    spec, name = SPECS[fid], out_name(fid)
    page = browser.new_page(); errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    if view:                                                        # an ESI figure drawn by another figure's page
        name = f"{name}_{view['tag']}"
        page.goto(f"{base}/{view['page']}/index.html{view['query']}")
    else:
        page.goto(f"{base}/{fid}/index.html{spec['query']}")
    for _ in range(timeout_s * 2):                                  # the page fills <pre id="check"> when the figure is drawn
        if errors or page.evaluate("!!(document.getElementById('check') || {}).textContent"):
            break
        page.wait_for_timeout(500)
    if errors:
        page.close()
        return dict(id=fid, errors=errors)
    check = page.eval_on_selector("#check", "e => e.textContent")
    svg = clean_svg(page.eval_on_selector("svg#fig", "e => e.outerHTML"))
    (out / f"{name}.svg").write_text('<?xml version="1.0" encoding="UTF-8"?>\n' + svg)
    (site / fid / (f"fig_{view['tag']}.svg" if view else "fig.svg")).write_text(svg)   # inlined into the ESI pages
    svg_to_pdf(page, svg, out / f"{name}.pdf")
    page.close()
    try:
        issues = json.loads(check).get("issues")
    except ValueError:
        issues = check
    return dict(id=fid + (f" ({view['tag']})" if view else ""), svg=str(out / f"{name}.svg"), pdf=str(out / f"{name}.pdf"),
                layout_issues=issues, errors=errors)


def main(argv=None):
    from battpfn import paths
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--all", action="store_true", help="all paper figures and ESI items")
    g.add_argument("--fig", type=int, choices=range(1, 9), metavar="N", help="paper figure N (1-8)")
    g.add_argument("--esi", metavar="NAME", help="ESI item: " + ", ".join(it["slug"] for it in ESI_ITEMS) + " (or S1, S2, ...)")
    ap.add_argument("--build-data", action="store_true", help="rebuild the figure data from the records first")
    ap.add_argument("--records", type=Path, default=paths.RECORDS, help="records bundle (default data/records)")
    ap.add_argument("--out", type=Path, default=paths.OUTPUTS / "figures", help="output folder")
    a = ap.parse_args(argv)
    ids = list(SPECS) if a.all else [f"fig{a.fig}"] if a.fig else [esi_id(a.esi)]
    a.out.mkdir(parents=True, exist_ok=True)
    site = a.out / "site"
    assemble_site(ids, a.records.resolve(), site, a.build_data, a.out / "data")
    from playwright.sync_api import sync_playwright
    httpd, base = serve(site)
    results = []
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(channel="chromium", args=CHROME_ARGS)
            for fid in ids:
                if SPECS[fid].get("views"):
                    for v in SPECS[fid]["views"]:
                        results.append(render_svg(browser, base, fid, a.out, site, view=v))
                elif SPECS[fid].get("kind") != "text":
                    results.append(render_svg(browser, base, fid, a.out, site))
            if any(f.startswith("esi/") for f in ids):
                subprocess.run([sys.executable, str(FIGURES / "esi" / "build_pages.py"), str(site / "esi")], check=True)
                for fid in (f for f in ids if f.startswith("esi/")):
                    text = SPECS[fid]["kind"] == "text"
                    pdf = a.out / (out_name(fid) + ("" if text else "_item") + ".pdf")
                    url = f"{base}/{fid}/{'index.html' if text else 'item.html'}"
                    results.append(dict(id=fid + ("" if text else " (text)"), pdf=str(pdf), errors=print_page(browser, url, pdf)))
                if a.all:
                    results.append(dict(id="esi", pdf=str(a.out / "esi.pdf"),
                                        errors=print_page(browser, f"{base}/esi/esi.html", a.out / "esi.pdf")))
            browser.close()
    finally:
        httpd.shutdown()
    for r in results:
        print(f"[{r['id']}] -> {r.get('pdf')}" + (f"  layout issues: {r['layout_issues']}" if r.get("layout_issues") else "")
              + (f"  page errors: {r['errors']}" if r["errors"] else ""))
    (a.out / "render_log.json").write_text(json.dumps(results, indent=1))
    bad = [r["id"] for r in results if r["errors"] or r.get("layout_issues")]
    if bad:
        sys.exit(f"figures with page errors or layout issues: {bad}")


if __name__ == "__main__":
    main()
