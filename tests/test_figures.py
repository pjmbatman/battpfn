"""Fast checks of the figure kit: page sources, ESI item table, entry point, data builders. Rendering is checked only when
Playwright with Chromium and the figure inputs (<data>/records/figures, <data> = BATTPFN_DATA or data/) are available."""
import ast, json, os, re, subprocess, sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures"
MAKE = ROOT / "scripts" / "07_make_figures.py"
_WORDS = ["uni" + "batt", "/ho" + "me/", "jov" + "yan", "phy" + "s13", "ran" + "d13", "lo" + "lo", "v1" + "3", "B1" + "3", "TEMPO" + "RARY"]
FORBIDDEN = re.compile("|".join(map(re.escape, _WORDS)) + "|[\uac00-\ud7a3]")      # internal names, Korean notes


def test_figure_folders():
    for n in range(1, 9):
        assert (FIG / f"fig{n}" / "index.html").exists()
    for n in range(4, 9):
        assert (FIG / f"fig{n}" / "build_data.py").exists()


def test_esi_items():
    items = json.loads((FIG / "esi" / "items.json").read_text())
    assert len({it["slug"] for it in items}) == len(items)
    for it in items:
        assert set(it) >= {"slug", "label", "title", "kind"} and it["kind"] in ("text", "figure")
        assert (FIG / "esi" / it["slug"] / "fragment.html").exists()
        if it["kind"] == "figure" and "views" not in it:          # views: drawn by a main-figure page
            assert (FIG / "esi" / it["slug"] / "index.html").exists()


def test_sources_clean():
    for p in FIG.rglob("*"):
        if p.is_file() and p.suffix in (".html", ".js", ".json", ".css", ".py"):
            hit = FORBIDDEN.search(p.read_text(encoding="utf-8"))
            assert hit is None, f"{p.relative_to(ROOT)}: {hit.group(0)!r}"


def test_python_parses():
    for p in list(FIG.rglob("*.py")) + [MAKE] + list((ROOT / "battpfn" / "analysis").glob("*.py")):
        ast.parse(p.read_text(), filename=str(p))


def test_entry_point_help():
    r = subprocess.run([sys.executable, str(MAKE), "--help"], capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0 and "--all" in r.stdout and "--esi" in r.stdout


def test_esi_names():
    sys.path.insert(0, str(ROOT / "scripts"))
    import importlib.util
    spec = importlib.util.spec_from_file_location("make_figures", MAKE)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    items = json.loads((FIG / "esi" / "items.json").read_text())
    assert m.esi_id("S1") == f"esi/{items[0]['slug']}"
    assert m.esi_id(items[-1]["slug"]) == f"esi/{items[-1]['slug']}"
    with pytest.raises(SystemExit):
        m.esi_id("nonexistent")


def _render_ready():
    try:
        import playwright  # noqa: F401
    except ImportError:
        return False
    data = Path(os.environ.get("BATTPFN_DATA", ROOT / "data"))
    return (data / "records" / "figures" / "fig4" / "data.json").exists()


@pytest.mark.skipif(not _render_ready(), reason="Playwright or bundled figure inputs not available")
def test_render_fig4(tmp_path):
    r = subprocess.run([sys.executable, str(MAKE), "--fig", "4", "--out", str(tmp_path)], capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stdout + r.stderr
    assert (tmp_path / "fig4.pdf").stat().st_size > 10000 and (tmp_path / "fig4.svg").exists()
