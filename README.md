<p align="center">
  <img src="assets/graphical_abstract.png" width="82%" alt="BattPFN graphical abstract">
</p>

<h1 align="center">BattPFN</h1>

<p align="center">
  <b>A foundation model for accelerating lifetime qualification of battery cells with interpretable uncertainty</b><br>
  Jimin Park and Jung-Il Choi · Yonsei University
</p>

<p align="center">
  <a href="https://doi.org/10.5281/zenodo.25155076"><img src="https://zenodo.org/badge/DOI/10.5281/zenodo.25155076.svg" alt="Zenodo DOI"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue.svg" alt="MIT licence"></a>
  <img src="https://img.shields.io/badge/python-%E2%89%A53.10-blue.svg" alt="Python 3.10 or newer">
  <img src="https://img.shields.io/badge/PyTorch-2.x-ee4c2c.svg" alt="PyTorch">
</p>

<p align="center">
  <a href="#overview">Overview</a> ·
  <a href="#installation">Installation</a> ·
  <a href="#quick-start-predict-one-cell">Quick start</a> ·
  <a href="#released-files-weights-evaluation-records-and-processed-cells">Released files</a> ·
  <a href="#reproducing-the-paper">Reproducing the paper</a> ·
  <a href="#citation">Citation</a>
</p>

## Overview

BattPFN predicts the state-of-health (SOH) trajectory and the end of life (EOL, SOH 0.8) of a battery cell from its
first cycles, together with an uncertainty that can be read as a range of plausible lifetimes. It is trained only on
synthetic cells drawn from a physics-informed prior (degradation mechanisms, test conditions and manufacturing variation
with literature-based ranges) and is never trained on real cells. At use time it reads the first equivalent full cycles
(EFC) of the cell under test and, optionally, the complete records of a few *reference cells* (cells already tested
to end of life), and returns the predictive distribution in one forward pass, without retraining or fine-tuning.

<p align="center">
  <img src="assets/frameworks.png" width="95%" alt="Existing and proposed frameworks for lifetime prediction of a new cell">
</p>
<p align="center"><sub>Existing and proposed frameworks for lifetime prediction of a new cell (Fig. 1 of the paper).
Existing models learn one lifetime function from experimental data and are trained again for a new cell; BattPFN learns
from the physics-informed prior to identify the ageing behaviour that agrees with the records, and reference cells
narrow its predictive distribution without retraining.</sub></p>

### Main results

- One network, used unchanged, is evaluated on **1001 real cells** of 25 designs, seven chemistries and 14 institutions.
- For the 245 query cells that reach 100 EFC, two finished reference cells narrow the 80 % lifetime range after
  10 EFC (about one day of cycling) from **16.0-fold to 3.7-fold**; cycling the cell itself to 100 EFC without
  reference cells gives 3.5-fold.
- With two reference cells, the 80 % lifetime intervals of BattPFN contain **83 %** of the measured lifetimes over the
  four use cases, against 39 % for the same network trained on real cells and fine-tuned on the reference cells.
- A prediction takes about **8 ms** on one GPU, about 1/250 of the time needed with fine-tuning.

### Use cases

The paper evaluates four use cases of lifetime qualification. Each use case changes one declared factor between the
query cell and its reference cells, and gives the reference cells that would be at hand in practice:

| Use case | Query cell | Reference cells (k) |
|---|---|---|
| Manufacturing variation | early record of a new-lot cell | finished cells of the same design and condition, drawn at random (k = 1, 2, 4; three draws) |
| Formation change | early record of a cell made with a new formation process | finished baseline-formation cells of the same type and protocol, drawn at random (k = 1, 2, 4) |
| Current profile change | cell at an untested charge or discharge profile | the nearest milder and the nearest harsher tested condition of the same design, one (k = 2) or two (k = 4) cells of each |
| Temperature change | cell at an untested ambient temperature | the nearest colder and hotter tested temperatures within 10 K, one (k = 2) or two (k = 4) cells of each |

A reference cell is paired with a query cell only if both are of the same design and differ in the declared factor
alone, compared on the nominal cycler settings of the original papers (temperature, depth of discharge, C-rates and
steps, voltage limits, CV termination, rests; `battpfn.data.registry.nominal_diff`). Without reference cells (k = 0)
every use case is the same forecast from the first 10 equivalent full cycles.

Scores: SOH CRPS (continuous ranked probability score of the future SOH up to SOH 0.8) and log-EOL CRPS (CRPS of the
natural logarithm of the EOL), with the coverage of the 80 % intervals and the 80 % EOL range EOL90 / EOL10. All three
compared models (BattPFN, the General PFN and the real-data foundation model) are scored with their full predictive
distribution on identical episodes; the foundation model is used as trained at k = 0 and fine-tuned on the reference
cells at k > 0 (learning rate 3e-4, 100 steps, batch 32). Estimates are design-balanced means with two-stage cluster
bootstrap 95 % confidence intervals; values over all use cases weight the four use cases equally.

## Installation

Python 3.10 or newer; a CUDA GPU is recommended (prediction and evaluation also run on the CPU, more slowly).

```bash
git clone https://github.com/pjmbatman/battpfn.git
cd battpfn
pip install -e .                 # core: prediction, evaluation, summaries, tables
pip install -e ".[figures]"      # + figure export (then: python -m playwright install chromium)
pip install -e ".[all]"          # + tests and the optional OCP-library rebuild (pybamm)
```

or with conda: `conda env create -f environment.yml && conda activate battpfn`.
If the default PyTorch wheel does not match your CUDA driver, install PyTorch first following
<https://pytorch.org/get-started/locally/>. The released results were made with Python 3.11, PyTorch 2.9 (CUDA 13.0),
NumPy 2.4, pandas 2.3 and SciPy 1.17 on NVIDIA B200 GPUs.

Check the installation:

```bash
python -c "import battpfn, torch; print(battpfn.__version__, torch.cuda.is_available())"
pytest -q                        # unit tests; reproduction tests run when the released files are installed
```

## Released files: weights, evaluation records and processed cells

The trained networks and the evaluation records behind every table and figure are archived on Zenodo,
https://doi.org/10.5281/zenodo.25155076 (`weights.zip`, `records.zip`, `README.md`, `SHA256SUMS`). Install them into
`data/` with

```bash
python scripts/download_weights.py      # data/weights  (checksums verified)
python scripts/download_records.py      # data/records
```

(`--from-dir /path/to/folder` installs a local copy of the record instead, `--link` creates symbolic links.) `data/` and `outputs/` are not tracked by git; set `BATTPFN_DATA` / `BATTPFN_OUTPUTS` to place
them elsewhere.

| File | Content |
|---|---|
| `weights/battpfn_s{0,1,2}.pt` | BattPFN, training seeds 0, 1, 2 (seed 0 = main results) |
| `weights/general_pfn_s{0,1,2}.pt` | General PFN: same network trained on a generic prior of random causal graphs |
| `weights/foundation_model/<institution>.pt` | Real-data foundation model, one network per held-out institution (14) |
| `records/eval/<model>_s<seed>/<use case>.json` | One row per prediction episode with its scores; use cases `manufacturing`, `formation`, `current`, `temperature` for every model and seed, and `current_random`, `temperature_random` (references drawn at random, seed 0) |
| `records/finetune_seeds/seed{1,2}/<use case>.json` | Foundation model fine-tuned again with fine-tuning seeds 1 and 2 (current and temperature change, h = 10 EFC) |
| `records/summary/<run>/summary.json`, `records/tables/` | Design-balanced estimates with 95 % confidence intervals, paper tables (scripts/06) |
| `records/analysis/` | Identifiability measures and index (van Trees form), same-information analysis, timing and the other figure inputs |
| `records/figures/` | Data files of the figure pages |

## Quick start: predict one cell

With the weights and the processed cells installed:

```python
from battpfn import BattPFN, load_cells

model = BattPFN.from_pretrained("data/weights/battpfn_s0.pt")
query, reference = load_cells("Tongji", ["Tongji2_CY25-05_1--16", "Tongji2_CY25-05_1--8"])

pred = model.predict(query, h=10, references=[reference])     # first 10 EFC of the query + one reference cell
print(pred.eol_quantiles)        # {0.1: 263, 0.5: 335, 0.9: 528} EFC; measured EOL 294 EFC
pred.soh_quantiles[0.5]          # median SOH at pred.efc (the 0.1 and 0.9 quantiles give the 80 % band)
pred.eol_cdf(400.0)              # probability that the cell reaches SOH 0.8 before 400 EFC
```

From the command line (prints the EOL quantiles and draws the SOH fan and the EOL distribution):

```bash
battpfn-predict --dataset Tongji --cell Tongji2_CY25-05_1--16 --references Tongji2_CY25-05_1--8 --h 10 --plot prediction.png
```

Without `--references` the same cell gets the prediction without reference cells (k = 0: median EOL 1484 EFC, 80 %
interval 392 to 6666 EFC); the reference cell narrows the range to the one shown above. `relation="other_design"`
marks reference cells of the same material but another design. `notebooks/quickstart.ipynb` walks through the same
example. Your own cells: convert the cycling data to the processed format with `battpfn.data.process` (see
`scripts/01_prepare_real_cells.py`).

## Data

The real cells come from the BatteryLife collection (Tan et al., KDD 2025; Zenodo record
[17451571](https://zenodo.org/records/17451571)), which redistributes public ageing datasets in one processed format.
The data are subject to the licence of that record and to the terms of the original publishers; please cite BatteryLife
and the original data publication of each dataset you use.

| Dataset | Institution | Chemistry | Cells | Designs | Original publication |
|---|---|---|---|---|---|
| CALB | CALB | NMC | 27 | 1 | Tan et al., KDD 2025 |
| CALCE | UMD-CALCE | LCO | 10 | 2 | Xing et al., Microelectron. Reliab. 2013, [doi](https://doi.org/10.1016/j.microrel.2012.12.003) |
| HNEI | HNEI | LCO-NMC | 14 | 1 | Devie et al., Energies 2018, [doi](https://doi.org/10.3390/en11051031) |
| HUST | HUST | LFP | 77 | 1 | Ma et al., Energy Environ. Sci. 2022, [doi](https://doi.org/10.1039/d2ee01676a) |
| ISU_ILCC | Iowa State | NMC | 51 | 1 | Li et al., Cell Rep. Phys. Sci. 2024, [doi](https://doi.org/10.1016/j.xcrp.2024.101891) |
| MATR | Stanford | LFP | 169 | 1 | Severson et al., Nat. Energy 2019; Attia et al., Nature 2020 |
| MICH | UMich | NMC | 40 | 2 | Weng et al., Joule 2021, [doi](https://doi.org/10.1016/j.joule.2021.09.015) |
| MICH_EXP | UMich | NMC | 12 | 1 | Mohtat et al., J. Electrochem. Soc. 2021, [doi](https://doi.org/10.1149/1945-7111/ac2d3e); Weng et al., Joule 2021 |
| NA-ion | BatteryLife | Na-ion | 64 | 2 | Tan et al., KDD 2025 |
| RWTH | RWTH | NMC | 48 | 1 | Li et al., J. Power Sources 2021, [doi](https://doi.org/10.1016/j.jpowsour.2021.230024) |
| SDU | SDU | NMC | 86 | 1 | Wang et al., Cell Rep. Phys. Sci. 2025, [doi](https://doi.org/10.1016/j.xcrp.2025.102657) |
| SNL | SNL | LFP / NCA / NMC | 18 / 18 / 20 | 3 | Preger et al., J. Electrochem. Soc. 2020 |
| Stanford, Stanford_2 | Stanford | NMC | 184 | 1 | Cui et al., Joule 2024 |
| Tongji | Tongji | NCA / NMC / NMC-NCA | 66 / 55 / 9 | 3 | Zhu et al., Nat. Commun. 2022 |
| UL_PUR | UL-Purdue | NCA | 10 | 1 | Juarez-Robles et al., J. Electrochem. Soc. 2020, [doi](https://doi.org/10.1149/1945-7111/abc8c0) |
| XJTU | XJTU | NMC | 23 | 3 | Wang et al., Nat. Commun. 2024, [doi](https://doi.org/10.1038/s41467-024-48779-z) |
| **Total** | 14 institutions | 7 chemistries | **1001** | **25** | |

Counts are after removing duplicate and partial-depth records and after the physical-plausibility cleaning. The same
predefined rules apply to every dataset (`battpfn/cells.py`): a cycle is treated as missing if its charge or discharge
is absent or zero, if its discharge capacity exceeds the initial capacity by more than 10 %, or if its coulombic
efficiency lies outside 0.80 to 1.05 or its energy efficiency above 1; a capacity recovery larger than known reversible
recovery (more than 10 % between consecutive cycles) truncates the lifetime record at the drop that precedes it. A cell
is removed only if no early observation window or lifetime label remains (0.6 % of cycles and one cell in total).

To rebuild the processed cells from the original archives (about 28 GB download):

```bash
python scripts/00_download_data.py          # BatteryLife archives -> data/raw
python scripts/01_prepare_real_cells.py     # -> data/real (cells, protocols, metadata corrections)
```

## Reproducing the paper

### Path A: tables and figures from the released records (no GPU, minutes)

```bash
python scripts/download_records.py           # evaluation records from Zenodo -> data/records
python scripts/06_summarise_tables.py       # summaries -> outputs/summary, tables -> outputs/tables
python -m battpfn.analysis.identifiability  # reference configurations, overconfidence, instability -> outputs/analysis
python scripts/van_trees/table3.py data/records/analysis/van_trees/results.json   # identifiability index of the use-case table (Table 2)
python scripts/07_make_figures.py --all     # figures and ESI items -> outputs/figures (PDF and SVG)
```

To check a sample of the records against the released networks (one GPU, a few minutes; needs the real cells, see Path B, first row):

```bash
python scripts/download_weights.py
python scripts/05_evaluate.py --models battpfn --seeds 0 --use-cases manufacturing,current --institutions Tongji --out outputs/check
pytest tests/test_reproduction.py
```

### Path B: from scratch

| Step | Command | Hardware and time (paper run) |
|---|---|---|
| Real cells | `python scripts/00_download_data.py && python scripts/01_prepare_real_cells.py` | download about 28 GB; processing on one GPU |
| Physics-informed prior | `python scripts/02_generate_prior.py --prior battpfn --gpus 0,1,2,3,4,5,6,7` | 8 GPUs, about 55 min for both runs (1.6 million synthetic cells kept); 20 GB of tables |
| Generic prior (General PFN) | `python scripts/02_generate_prior.py --prior general_pfn` | 1 CPU core, about 40 s per set (2 sets, 2.9 GB each) |
| BattPFN, seeds 0-2 | `python scripts/03_train.py --model battpfn --seed 0` (1, 2) | 1 GPU, about 4.2 h per seed (40,000 steps, batch 1024, 66 GB GPU memory) |
| General PFN, seeds 0-2 | `python scripts/03_train.py --model general_pfn --seed 0` (1, 2) | 1 GPU, about 3.5 h per seed (stopped after 33,000 steps, as in the paper) |
| Real-data foundation model | `python scripts/04_finetune_foundation_model.py train` | 1 GPU, about 12 min per fold, 14 folds (about 3 h) |
| Evaluation | `python scripts/05_evaluate.py` and `python scripts/05_evaluate.py --finetune-seeds` | BattPFN or General PFN: about 15 GPU-min per seed; foundation model (fine-tuning for every episode with reference cells): about 5 GPU-h, plus 1 GPU-h for the fine-tuning seeds; use `--shard` to run in parallel |
| Summaries and tables | `python scripts/06_summarise_tables.py --records outputs/records` | CPU, about 2 min |
| Identifiability measures | `python -m battpfn.analysis.identifiability --records outputs/records` | CPU, about 1 min |
| Identifiability index of the use-case table (Table 2) | `scripts/van_trees/`: `select_designs.py`, `fisher_run.py`, `run_scenarios.py`, `final_tables.py`, `table3.py` (see below) | CPU, about 1 h with 24 cores |
| Figures | `python scripts/07_make_figures.py --all --build-data --records outputs/records` | CPU, a few minutes |

Times are wall-clock times of the paper runs on NVIDIA B200 GPUs. GPU indices (`--gpus`) count within `CUDA_VISIBLE_DEVICES`; without `--gpus` the prior generator runs on the CPU (much slower, and a different but equally valid draw). The prior tables are reproduced exactly with the
same number of workers (8 per run, recorded in `configs/prior/battpfn.yaml`). The evaluation is deterministic: the
same networks give the released records bit for bit (the episodes, reference-cell draws and fine-tuning batches are
fixed by per-design random streams; checked on NVIDIA B200 GPUs for every released record). `scripts/05_evaluate.py --shard i/n` splits the work over
several processes or GPUs (`CUDA_VISIBLE_DEVICES`); `--merge` combines the parts.
A small end-to-end run (a few hundred synthetic cells, a few training steps, a handful of real cells) is in
`tests/test_prior_train.py`.

### Evaluation details

- **Inputs of the real cells.** Static inputs are read from the first valid cycle. For 13 cells the C-rate read from the
  processed records is corrected when the cells are loaded (`build_registry(rate_fix=True)`, on for every evaluation):
  the SNL NMC and NCA cells at 15 °C carry a nominal capacity of 0.9 times the rated capacity in the processed records,
  and for three SNL NCA cells at 35 °C and two UL-Purdue cells the first cycles are capacity checks, so the nominal
  discharge rate of the original test plan is used. The processed files themselves are unchanged.
- **Reference cells.** Manufacturing variation and formation change draw the references at random (three nested draws
  per query cell). Current profile and temperature change use identifiable reference sets: the nearest milder and harsher (colder and hotter) tested conditions of the same design, one or two cells
  per side, or cells of the query's own condition when it has been tested (`battpfn/evaluation/usecases.py`,
  `bracket_sets`). The query cells of these two use cases are those with a set of four reference cells.
- **Reference configurations.** For the question whether the forecast width measures identifiability, the current and
  temperature changes are also evaluated with references drawn at random from all eligible cells (`current_random`,
  `temperature_random`); `battpfn.analysis.identifiability` classes every reference set by its test conditions (query
  only, one other condition, one-sided, bracketing, same condition) and computes the 80 % lifetime range per class, the
  standardised error ζ = |ln(EOL50 / EOL)| / (½ ln(EOL90 / EOL10)) and the instability ψ = SD(ln EOL50) /
  (½ ln(EOL90 / EOL10)) over equally qualified reference sets and over fine-tuning seeds of the foundation model.
- **Identifiability index.** The index of the use-case table (Table 2) is computed in the simulator of the prior,
  independently of the network, from the Fisher information in the Bayesian Cramér–Rao (van Trees) form:

  ```bash
  cd scripts/van_trees
  python select_designs.py designs.pkl                       # prior designs of the three design groups
  python fisher_run.py designs.pkl jac 0.01 --workers 12     # finite-difference sensitivities (about 500 MB)
  python run_scenarios.py designs.pkl jac results.json       # every use-case scenario and design (single-threaded)
  python final_tables.py results.json final_tables.md final_tables.json
  python table3.py results.json                              # the values of the use-case table
  python profile_lik.py designs.pkl jac profiles.json T03:temperature:S1:10 T05:temperature:S1:10 \
      T08:hot:Ha:10 T10:hot:Ha:10 O01:temperature:S1:10 O03:cold:K1:10 P01:current_qI25:C1:10   # profile likelihoods
  ```

  The released `records/analysis/van_trees/` holds `results.json`, the tables and the profile likelihoods of the paper run.

### Outputs

| Paper item | Command | Output |
|---|---|---|
| Figs 2 to 9 (Fig. 1 is a schematic) | `python scripts/07_make_figures.py --fig N` with the folder number N of the table below | `outputs/figures/figN.pdf`, `.svg` |
| Use cases and identifiability index (Table 2) | `python scripts/van_trees/table3.py data/records/analysis/van_trees/results.json` | printed; `final_tables.md` for every scenario |
| Main results by use case and number of reference cells (Table 3) | `python scripts/06_summarise_tables.py` | `outputs/tables/main_results.md`, `main_results_rows.tex` |
| Every model with 95 % confidence intervals and paired differences, h = 10 and 100 EFC | `python scripts/06_summarise_tables.py` | `outputs/tables/extended_results.md` |
| BattPFN under a changed SOH label, training seed and prediction start | `python scripts/06_summarise_tables.py` | `outputs/tables/changed_settings.md` |
| Reference configurations, overconfidence and instability (Fig. 9 c, d) | `python -m battpfn.analysis.identifiability` | `outputs/analysis/identifiability_h{10,100}.json` |
| ESI items (notes, tables, figures) | `python scripts/07_make_figures.py --esi <name>` | `outputs/figures/esi/<name>.pdf` |

The figure folders keep the numbering of the code: `fig1` = paper Fig. 4 (meta-training and inference), `fig2` = Fig. 2,
`fig3` = Fig. 3, `fig4`–`fig8` = Figs 5–9. Paper Fig. 1 (existing and proposed frameworks) is a schematic without data.

ESI items are addressed by name (`theory`, `prior_parameters`, `mechanisms`, `prior_vs_real`, `training`,
`identifiability`, `same_information`, `virtual_cells`, `robustness`, `point_pull`, `information_by_use_case`,
`stability`); their numbering in the ESI is listed in `figures/esi/items.json`.

With `--build-data`, every number of the figure data files that comes from the evaluation records, the summaries or
the identifiability measures is recomputed (folders fig4, fig6, fig7, fig8 = paper Figs 5, 7, 8, 9; folder fig5 = Fig. 6 from `analysis/chemistry_h10.json` of
`python -m battpfn.analysis.chemistry`) and checked against the bundled data file (`figures/<fig>/build_data.py --check`);
example trajectories, timings and prior samples are taken from the bundled `records/figures/`, so `--records` must point
to a folder that holds them (the installed `data/records`, or a copy of its `figures/` and `analysis/` next to new
records).

## Repository structure

```
battpfn/
  model.py              network (within-cell and across-cell attention, bar-distribution output), task samplers
  tokens.py, features.py, cells.py, constants.py   cell tokens, cycle features, real-cell loading and quality rules
  predict.py            prediction interface (BattPFN, load_cells) and the battpfn-predict command
  prior/                physics-informed prior: parameter sampling, degradation simulator, OCP library; generic prior
  training/             training on the prior; real-data foundation model
  data/                 dataset registry, processing of the BatteryLife archives, protocol extraction
  evaluation/           use cases, episodes, predictive decoding and scores, record files
  summary/              design-balanced estimates, bootstrap, paper tables
  analysis/             identifiability measures, same-information analysis, timing and other figure inputs
  assets.py, paths.py   released files and default locations
configs/                prior/, train/, eval/ (YAML settings of the paper)
scripts/                00-07 pipeline, download_weights.py, download_records.py
  van_trees/            identifiability index of the use cases in the simulator of the prior (Fisher information, van Trees form)
  pack_release_assets.py, maintainer/   tools used by the authors to prepare the data record and the figure pages
                        (not needed by users)
figures/                one HTML/JavaScript page per figure and ESI item, shared drawing kit
notebooks/              quickstart.ipynb
tests/                  unit tests and reproduction checks
```

## Configuration

All settings of the paper are in `configs/`: `prior/battpfn.yaml` (parameter ranges of the physics-informed prior with
their literature sources), `prior/general_pfn.yaml`, `train/*.yaml` (network size, steps, batch, learning rate, task
sampling) and `eval/paper.yaml` (prediction starts per use case, k = 0, 1, 2, 4 for random references and 0, 2, 4 for the
identifiable reference sets, the quality rules and the C-rate input correction, the fine-tuning setting of the real-data
foundation model: learning rate 3e-4, 100 steps, batch 32, and its fine-tuning seeds).

## Licence

Code: MIT (see `LICENSE`). Data: the licence of the BatteryLife record and of the original datasets.

## Citation

If you use BattPFN, the released networks or the evaluation records, please cite the paper (DOI to be added upon
publication) and the data record:

```bibtex
@article{park2026battpfn,
  title   = {{BattPFN}: a foundation model for accelerating lifetime qualification of battery cells with interpretable uncertainty},
  author  = {Park, Jimin and Choi, Jung-Il},
  year    = {2026},
  note    = {DOI to be added upon publication}
}
```

```bibtex
@dataset{park2026battpfn_data,
  title     = {{BattPFN}: trained networks and evaluation records},
  author    = {Park, Jimin and Choi, Jung-Il},
  publisher = {Zenodo},
  year      = {2026},
  doi       = {10.5281/zenodo.25155076}
}
```

`CITATION.cff` has the same information.

## Contact

Jung-Il Choi (corresponding author), Yonsei University, jic@yonsei.ac.kr. Questions about the code: please open an
issue on GitHub.
