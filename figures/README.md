# Figures

Page sources of the paper figures and of the ESI items. Folder `fig1` = paper Fig. 4, `fig2` = Fig. 2, `fig3` = Fig. 3, `fig4`–`fig8` = Figs 5–9; paper Fig. 1 is a schematic without data. Each page is a static HTML/SVG page that reads its
data file(s) and draws the figure; `scripts/07_make_figures.py` serves them locally and prints SVG and PDF with headless
Chromium (Playwright).

```
python scripts/07_make_figures.py --all              # Figs 1–8 and the ESI (outputs/figures/)
python scripts/07_make_figures.py --fig 6            # one figure
python scripts/07_make_figures.py --esi robustness   # one ESI item (name or position, e.g. S9)
python scripts/07_make_figures.py --fig 4 --build-data   # recompute the figure data from the records first
```

| folder | contents | data |
|---|---|---|
| `fig1`–`fig3` | overview, prior, architecture | bundled page data (`data/records/figures/fig1`–`fig3`) |
| `fig4`–`fig8` | results figures | bundled `data/records/figures/figN/data.json`; `build_data.py` recomputes its record-derived numbers |
| `esi/` | ESI items; `items.json` = order, names, labels and kind of every item | `data/records/figures/esi/<item>/` |
| `common/` | shared drawing kit, three.js and KaTeX (vendor, with licences), `datacheck.py` (command line of the data builders) | |

The data file of each results figure holds everything its page draws. Numbers derived from the evaluation records,
the summaries (`scripts/06_summarise_tables.py`) or the analyses (`python -m battpfn.analysis.<name>`) are recomputed
by `figures/figN/build_data.py`; values that come from model runs on single example cells (predicted trajectories and
bands, timings, prior samples) are taken from the bundled file. Each builder either compares or writes:

```
python figures/fig4/build_data.py --records data/records --check          # match counts per panel, exit 1 on a difference
python figures/fig4/build_data.py --records data/records --out DIR        # DIR/data.json with the recomputed values
```

The docstring of each `build_data.py` lists its inputs, what it recomputes and what it takes from the bundled file.
`07_make_figures.py --build-data` runs the builders in write mode. ESI Figs. S3 and S6 are views of the Fig 8 page
(`"views"` in `items.json`) and use its data file. Timings depend on the hardware.
