"""Assemble the ESI pages in a rendering folder: one printable page per text item (<slug>/index.html for items without
a figure page, <slug>/item.html for the others) and one page with all items in order (esi.html, figures inlined as SVG
when <slug>/fig.svg exists). Math is typeset with the bundled KaTeX. Called by scripts/07_make_figures.py.

    python figures/esi/build_pages.py SITE_ESI_DIR"""
import html, json, re, sys
from pathlib import Path

ESI = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent
ITEMS = json.loads((ESI / "items.json").read_text())
KATEX = ('<link rel="stylesheet" href="{v}/katex.min.css"><script defer src="{v}/katex.min.js"></script>'
         '<script defer src="{v}/contrib/auto-render.min.js"></script>'
         '<script>document.addEventListener("DOMContentLoaded",()=>{{renderMathInElement(document.body,{{delimiters:['
         '{{left:"\\\\[",right:"\\\\]",display:true}},{{left:"\\\\(",right:"\\\\)",display:false}}],throwOnError:false}});'
         'document.body.setAttribute("data-math","1")}});</script>')
CSS = (ESI / "kit" / "esi.css").read_text()


def svg_inline(slug, tag=""):
    p = ESI / slug / (f"fig_{tag}.svg" if tag else "fig.svg")
    if not p.exists():
        return ""
    s = re.sub(r"^<\?xml[^>]*>\s*", "", p.read_text())
    sid = f"{slug}_{tag}" if tag else slug
    s = s.replace('id="fig"', f'id="fig_{sid}" role="img"', 1)
    s = re.sub(r'id="(am\d+|clip[A-Za-z0-9_]+)"', lambda m: f'id="{sid}{m.group(1)}"', s)
    s = re.sub(r'url\(#(am\d+|clip[A-Za-z0-9_]+)\)', lambda m: f"url(#{sid}{m.group(1)})", s)
    s = re.sub(r'width="[0-9.]+mm" height="[0-9.]+mm"', "", s, count=1)
    return f'<figure class="fig">{s}</figure>'


def fragment(slug, with_fig=True):
    """Body of an item: <!--FIG--> = its figure (<slug>/fig.svg), <!--FIG:<view>--> = a view drawn by another page."""
    t = (ESI / slug / "fragment.html").read_text()
    t = re.sub(r"<!--FIG:(\w+)-->", lambda m: svg_inline(slug, m.group(1)) if with_fig else "", t)
    return t.replace("<!--FIG-->", svg_inline(slug) if with_fig else "")


def page(title, body, vendor):
    return (f'<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
            f'<title>{html.escape(title)}</title><style>{CSS}</style>{KATEX.format(v=vendor)}</head><body><main>{body}</main></body></html>')


for it in ITEMS:
    name = "index.html" if it["kind"] == "text" else "item.html"
    (ESI / it["slug"] / name).write_text(page(f"ESI {it['label']} {it['title']}", f'<section class="item">{fragment(it["slug"])}</section>',
                                              "../../common/vendor/katex"))
toc = "".join(f'<li><a href="#{it["slug"]}">{html.escape(it["label"] + " " + it["title"])}</a></li>' for it in ITEMS)
body = ('<header class="top"><h1>Electronic Supplementary Information</h1></header>'
        f'<nav class="toc"><ol>{toc}</ol></nav>' + "".join(f'<section class="item" id="{it["slug"]}">{fragment(it["slug"])}</section>' for it in ITEMS))
(ESI / "esi.html").write_text(page("Electronic Supplementary Information", body, "../common/vendor/katex"))
print("ESI pages:", len(ITEMS), "items")
