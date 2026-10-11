# TabPFN-based gust nowcasting from mesonet observations

Code for 0–6 hour nowcasts of 10-m wind gusts at New York State Mesonet (NYSM) stations,
using TabPFN on recent station observations, HRRR forecasts, or both.

Three setups are compared (names used in files → paper):

| `--case` | Inputs | Paper label |
|---|---|---|
| `nysm` | last 6 h of gust and wind direction at the target and 20 correlated stations | TabPFN-NYSM |
| `hrrr` | HRRR 6-h gust forecast at the target and its 10 nearest stations, plus target wind direction | TabPFN-HRRR |
| `hybrid` | both | TabPFN-Hybrid |

Each lead time (5 to 360 min, every 5 min) gets its own TabPFN regressor. Baselines are persistence
(the last observed gust) and raw HRRR (every 15 min).

## Install

```bash
mamba env create -f environment.yml      # creates the `gustnow` env and installs this package (-e .)
conda activate gustnow
python -m ipykernel install --user --name gustnow   # kernel for the figure notebooks
```

The pinned versions (torch 2.6 for CUDA 12.4, tabpfn 8.5.0) are explained in `environment.yml`.
TabPFN downloads its weights from Hugging Face on first use. The published results use the
TabPFN v3 checkpoint, which requires accepting Prior Labs' licence (tabpfn prompts for it on first use).

## Data

Two raw inputs are needed. They live under `data/raw/`, which is not distributed and is ignored by Git:

- **NYSM** daily netCDF files, `data/raw/nysm/YYYY/MM/YYYYMMDD.nc`, with `station`, `lat`, `lon`, `time_5M`,
  `wmax_merge` (gust) and `wdir_merge` (wind direction) at 5-min resolution.
- **HRRR** point forecasts at each station, `data/raw/hrrr/<STATION>/YYYYMMDD_HH.parquet`, with 25 rows
  (analysis + 15-min output to 6 h) of `valid_time`, `gust`, `wind_direction`.

Copy `configs/paths.example.yaml` to `configs/paths.yaml`; its defaults use this layout. Edit it only
if the data lives elsewhere.
All experiment settings (periods, sample sizes, seeds, neighbour counts) are in `configs/experiment.yaml`.

```text
data/
├── raw/       # source NYSM and HRRR files; ignored by Git
└── derived/   # reproducible outputs from pipeline steps 01-04
```

## Pipeline

```bash
python scripts/01_site_neighbor_map.py     # distance-ranked neighbours per station (HRRR points)
python scripts/02_lag_correlation.py       # lagged gust correlation between stations, 2021-2022
python scripts/03_gust_events.py           # strong-gust event tables per 2 m/s bin
python scripts/04_build_datasets.py        # train (2021-22), test (2023), case study (2023-03-26)
python scripts/05_train_predict.py --case hybrid                          # and --case nysm / hrrr
python scripts/05_train_predict.py --case hybrid --test case_20230326_0000 --keep-distribution
```

Outputs go to `data/derived/` (steps 01–04) and `results/<case>__<test>/` (step 05: `metrics.csv`,
`predictions.npz` with mean/median/mode/quantiles, and optionally the full predictive distribution).

### Current reproduction status (2026-10-07)

- The raw NYSM and HRRR data are present under `data/raw/`; Git ignores this directory.
- Steps 01–04 were rerun from the copied raw data. The resulting datasets contain 17,504 training
  samples, 5,000 test samples, and 123 samples for the 26 March 2023 case study.
- Step 05 was rerun for HRRR, NYSM, and Hybrid over all 72 five-minute lead times on the complete
  5,000-sample test set. Each prediction mean has shape `(5000, 72)`, and each metrics table has
  72 TabPFN rows, 72 persistence rows, and 24 raw-HRRR rows. Wall times were 4,955 s (HRRR),
  5,639 s (NYSM), and 6,616 s (Hybrid).
- The three case-study runs were also regenerated with their predictive distributions. Figures 1–3
  now use the corrected pipeline outputs; Figure 1 no longer reads `results/legacy/`.
- Verification currently reports 32 passing tests and one skipped optional comparison whose external
  legacy lag-correlation file is not available. `git diff --check` passes.
- The SHAP budget-sensitivity experiment is complete: 27/27 archives at three leads, three budgets,
  and three estimator seeds. Budgets 512 and 1,024 failed the fixed stability criteria; the user
  selected 2,048. Slurm jobs 4906–4908 then explained all 5,000 cases at T+60/T+180/T+360, producing
  150/150 valid chunks and three valid `(5000, 745)` merged archives. The prespecified 100-chain
  sample-count analysis selected 1,920 under the original combined overall/subgroup criterion. After
  reviewing subgroup similarity and compute cost, the user narrowed full-lead production to overall
  importance and selected 480 stratified cases at budget 2,048. The complete 5,000-case records at the
  three anchor leads support the seasonal/day-night supplementary analysis. Production
  is complete at all 24 leads, split across Chaos and the DGX and unified on Chaos. Figure 4 was
  regenerated from the shared 480-case production subset; its source validates the manifest, lead
  set, sample indices, feature schema, budget, and seed before plotting. A combined seasonal and
  solar day/night supplement uses all 5,000 cases at T+60/T+180/T+360 with calendar-day
  cluster-bootstrap intervals; it is generated by `scripts/11_analyze_shap_temporal_subgroups.py`
  and `notebooks/shap_temporal_subgroups.md`.

Library code is in `src/gustnow/`:

| Module | Contents |
|---|---|
| `io_nysm`, `io_hrrr` | file readers |
| `neighbors`, `lag_correlation` | station selection |
| `gust_events` | strong-gust event tables |
| `sampling`, `dataset` | drawing samples and building the train/test/case sets |
| `features` | per-sample features and the flattened design matrix |
| `model` | one TabPFN per lead time |
| `metrics` | per-lead-time errors and baselines |

## Figures

All paper figures are in one notebook, `notebooks/figures.md`, a [jupytext](https://jupytext.readthedocs.io)
Markdown file (tracked) paired with `notebooks/figures.ipynb` (outputs, not tracked). It reads only
`results/` and `data/derived/`, so it needs neither the raw data nor a GPU, and saves each figure to `figures/`.

```bash
jupytext --sync notebooks/figures.md          # creates/updates the paired .ipynb
jupyter lab notebooks/figures.ipynb
```

A shared `## Setup` cell (code cell 1) is followed by one `## Figure N` section per figure, so a single
figure can be rerun on its own, e.g. with the `nbrun` selective cell runner:

```bash
nbrun notebooks/figures.ipynb --cells 1 --section "Figure 3" --kernel gustnow
```

Figures follow the layout and styling of the published ones in the `manuscript` repository.

| Section | Paper figure | Status |
|---|---|---|
| Figure 1 | RMSE by lead time | done; regenerated from all 72 leads for all three setups on the 5000-sample test set |
| Figure 2 | 26 Mar 2023 case maps and station series | done; TabPFN curves come from regenerated case runs, so differ slightly from the paper |
| Figure 3 | Distributional verification | done; persistence matches the paper exactly, TabPFN curves as for Fig. 2 |
| Figure 4 | SHAP importance | done; 24 production leads, shared 480-case subset, budget 2,048 |
| Supplement | Seasonal and solar day/night SHAP departures | done; 5,000 cases at T+60/T+180/T+360 with 2,000 calendar-day cluster-bootstrap replicates |

## Reproducing the published results

`legacy/` holds the original notebooks as received, for provenance. Their result pickles
(~7 GB each, not in git) were converted by `scripts/00_export_legacy_results.py` into
`results/legacy/`. The conversion recomputes every stored metric and checks it matches.

The exported published numbers are retained under `results/legacy/` as provenance. Tests still
compare individual operations with the legacy notebooks where their behavior remains intentional:

- `tests/test_units.py` checks the new feature, neighbour-selection and lag-correlation code against
  functions loaded directly from the legacy notebooks.
- `tests/test_regression.py` checks the sample sets drawn by the new samplers against the legacy
  loaders and verifies derived event tables against the current raw NetCDF snapshot. The event CSVs
  bundled with that snapshot predate small NetCDF revisions and are retained only as source provenance.
  These tests need the real data and run only when it is readable.
- `tests/test_pipeline_smoke.py` runs scripts 01–05 on a small synthetic dataset.

```bash
pytest            # add -rs to see which data-dependent tests were skipped
```

### Known behaviours (kept to reproduce the published results)

These look unintended, but changing any of them changes the published samples or scores.

1. The random sampler's 2 m/s gust histogram caps at slot 10 (≥ 20 m/s), so the 22+ m/s top-up
   reads up to 800 events regardless of how many strong gusts the random sample already has.
2. The 14–16 m/s event bin is computed but not used in training.
3. When a window spans two daily files, the first file's station order is applied to both.
4. In the case study, a station whose HRRR files are missing reuses the previous station's HRRR
   forecast (`--skip-stale-hrrr` turns this off).
5. When reading full-year series (for lag correlation and events), days with no missing values at
   all are skipped because of how their mask is stored.
6. The leap-year test for the day-of-year feature uses `year % 4 == 0`, from the window's first time step.

### Corrected legacy behaviour

The legacy random sampler constrained only a sample window's start time, allowing a late-December
12-hour window to enter the following year. Dataset generation now requires the entire window to
remain inside the configured inclusive training or test period. The sampler's
`allow_period_crossing=True` option is retained only for direct regression comparisons with the
legacy notebook.

## Open items

### Gridded nowcasts with S2G-DI

Chaos execution and artifact audit: [S2GDI_CHAOS_HANDOFF.md](docs/S2GDI_CHAOS_HANDOFF.md).

Initialize the pinned public dependency with `git submodule update --init --recursive`
(or clone with `--recurse-submodules`). Keep its Python 3.10 environment separate
from `gustnow-next`; follow `external/S2G-DI/README.md` for environment setup.
Inside `external/S2G-DI`, download the full checkpoint manifest:

```bash
python tools/download_checkpoints_from_hf.py --revision 95d473b59247e392ee0447073fbcc8c6ca2c88ad
```

Use lab/scratch `HF_HUB_CACHE` when home storage is limited. Do not use the
v3.0.0 downloader's `--variable i10fg` filter: it skips the nested URMA run.
Back in this repository, using `gustnow-next`:

```bash
python scripts/12_grid_nowcast.py --case hybrid --test case_20230326_0000 \
  --s2gdi-python /absolute/path/to/s2gdi/bin/python \
  --output-dir results/gridded/hybrid__case_20230326_0000/20230326T000000
```

Requires the saved `predictions.npz`, matching `run.json`, and case dataset;
never fits forecasts, installs packages, or downloads weights implicitly.
The current implementation deliberately accepts one case initialization only.
It exports predictive mean gusts (m/s), recovers absolute coordinates from the
saved offsets, and computes valid times from the saved lookback start/config.
Public v3.0.0 commit and epoch-66 gust-only checkpoint/static hashes are checked.
Inference uses the corrected buffered v2 mask and batch size 2.

Outputs are `stations.nc`, one `gridded_gust.nc`, `station_report.json`,
`inference.log`, and provenance `run.json`. Existing destinations are refused;
failed runs retain a `.pending-*` directory with `failure.json`, not a completed
manifest. Source archives remain untouched. `--leads 60 180 360` selects available
lead minutes; `--export-only` requires no S2G-DI environment. The diagnostic
`--observed-reference` mode grids dataset observations and is explicitly labelled
**not TabPFN forecasts**; use a separate output directory for it.

Missing means are not imputed and negative means are not clipped by the exporter.
S2G-DI retains its nonnegative output clipping and zero-filled mask exterior;
exterior zeros are not verified forecasts. Mean gridding does not propagate
TabPFN uncertainty or establish improved forecast skill. The full Hybrid case
acceptance and comparison figure require the case archive (absent on this DGX
checkout at implementation time).

### SHAP plan for Figure 4

The authoritative cross-tool plan is `../../SHAP_PLAN.md`. The completed sensitivity experiment used
50 shared stratified samples, T+60/T+180/T+360, budgets 512/1,024/2,048, and estimator seeds 0/1/2.
It evaluated 1,612,800 coalitions and completed in 40–42 minutes across three A6000 GPUs. Neither 512
nor 1,024 passed the fixed feature-ranking, grouped-importance, efficiency, and seed-stability checks;
the user therefore selected 2,048 on 2026-10-05.

Sample-count sensitivity used all 5,000 cases at T+60, T+180, and T+360 as the reference, then derived
100 nested, proportionally allocated replicate chains at 96, 192, 480, 960, 1,920, and 3,840 cases.
The first count passing the frozen criteria at all three leads was 1,920. At the limiting T+180 lead,
96/100 chains passed at 1,920 versus 88/100 at 960. Detailed tables are under
`results/shap_sample_sensitivity/`, and the supplementary diagnostic is
`figures/shap_sample_sensitivity.png`. The later production decision narrows the estimand to overall
importance: 480 cases had category-magnitude pass rates of 99–100% and 95th-percentile maximum errors
of 6.0–7.7%; its T+180 failure under the original rule came from ordering changes among nearly tied
categories. Accordingly, overall production uses 480 cases and budget 2,048 at all 24 leads.
The existing 5,000-case anchor records are used only for subgroup supplementary results.
Sensitivity remains documented as supporting evidence. The 21 non-anchor leads and three subsetted
anchor leads are complete, and `figures/fig4_shap.png` is rendered from the unified production set.
The combined subgroup supplement is `figures/figS_shap_temporal_subgroups.png`: seasons use the
DST-aware `America/New_York` initialization date, and solar day/night uses target-station solar
elevation at initialization. It reports percentage departures from all-case importance with 95%
intervals from 2,000 season-stratified calendar-day cluster-bootstrap replicates. These are
descriptive intervals for the constructed test distribution, not population-level significance tests.

### Corrected pipeline versus the published run

- **Periods:** training samples and lag correlations use only 2021-2022; complete test windows remain
  within 2023. This intentionally differs from the legacy boundary handling and 2017-2022 lag file.
- **Model:** TabPFN v3, identified from the bin borders saved in the legacy results.
- **Training set:** the published run used different training-set settings than the notebook as received;
  its first-lead-time targets have mean 5.18 / std 4.06 m/s vs 5.45 / 4.29 here. Scores are close
  (T+5 min hybrid RMSE 0.877 vs 0.860 m/s) but not identical. Fig. 1 uses the corrected, regenerated
  results; the published results remain in `results/legacy/` for provenance.

Tracked derived intermediates, regenerated datasets, non-legacy results, and figures must be rebuilt after changing the
sampling periods or lag-correlation configuration; their embedded `run.json` records identify runs
made with older settings.
