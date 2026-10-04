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

The pinned versions (torch 2.6 for CUDA 12.4, tabpfn 8.0.8) are explained in `environment.yml`.
TabPFN downloads its weights from Hugging Face on first use. The published results use the
TabPFN v3 checkpoint, which requires accepting Prior Labs' licence (tabpfn prompts for it on first use).

## Data

Two raw inputs are needed (not distributed here):

- **NYSM** daily netCDF files, `YYYY/MM/YYYYMMDD.nc`, with `station`, `lat`, `lon`, `time_5M`,
  `wmax_merge` (gust) and `wdir_merge` (wind direction) at 5-min resolution.
- **HRRR** point forecasts at each station, `<STATION>/YYYYMMDD_HH.parquet`, with 25 rows
  (analysis + 15-min output to 6 h) of `valid_time`, `gust`, `wind_direction`.

Copy `configs/paths.example.yaml` to `configs/paths.yaml` and set the directories.
All experiment settings (periods, sample sizes, seeds, neighbour counts) are in `configs/experiment.yaml`.

## Pipeline

```bash
python scripts/01_site_neighbor_map.py     # distance-ranked neighbours per station (HRRR points)
python scripts/02_lag_correlation.py       # lagged gust correlation between stations, 2021-2022
python scripts/03_gust_events.py           # strong-gust event tables per 2 m/s bin
python scripts/04_build_datasets.py        # train (2021-22), test (2023), case study (2023-03-26)
python scripts/05_train_predict.py --case hybrid                          # and --case nysm / hrrr
python scripts/05_train_predict.py --case hybrid --test case_20230326_0000 --keep-distribution
```

Outputs go to `derived/` (steps 01–04) and `results/<case>__<test>/` (step 05: `metrics.csv`,
`predictions.npz` with mean/median/mode/quantiles, and optionally the full predictive distribution).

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
`results/` and `derived/`, so it needs neither the raw data nor a GPU, and saves each figure to `figures/`.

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
| Figure 1 | RMSE by lead time | done; reproduces the published figure from `results/legacy/` |
| Figure 2 | 26 Mar 2023 case maps and station series | done; TabPFN curves come from regenerated case runs, so differ slightly from the paper |
| Figure 3 | Distributional verification | done; persistence matches the paper exactly, TabPFN curves as for Fig. 2 |
| Figure 4 | SHAP importance | code done (tested on synthetic SHAP files); needs `results/shap/` from `scripts/06_shap.py` |

## Reproducing the published results

`legacy/` holds the original notebooks as received, for provenance. Their result pickles
(~7 GB each, not in git) were converted by `scripts/00_export_legacy_results.py` into
`results/legacy/`. The conversion recomputes every stored metric and checks it matches.

The exported published numbers are retained under `results/legacy/` as provenance. Tests still
compare individual operations with the legacy notebooks where their behavior remains intentional:

- `tests/test_units.py` checks the new feature, neighbour-selection and lag-correlation code against
  functions loaded directly from the legacy notebooks.
- `tests/test_regression.py` checks the sample sets drawn by the new samplers are identical to those
  from the legacy loaders, and the derived files match the published ones. It needs the real data
  and runs only when that is readable.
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

- Figure 4 requires SHAP outputs from `scripts/06_shap.py`; its plotting code is already present.

### Corrected pipeline versus the published run

- **Periods:** training samples and lag correlations use only 2021-2022; complete test windows remain
  within 2023. This intentionally differs from the legacy boundary handling and 2017-2022 lag file.
- **Model:** TabPFN v3, identified from the bin borders saved in the legacy results.
- **Training set:** the published run used different training-set settings than the notebook as received;
  its first-lead-time targets have mean 5.18 / std 4.06 m/s vs 5.45 / 4.29 here. Scores are close
  (T+5 min hybrid RMSE 0.877 vs 0.860 m/s) but not identical. Fig. 1 uses the published results in `results/legacy/`.

Tracked regenerated datasets, non-legacy results, and figures must be rebuilt after changing the
sampling periods or lag-correlation configuration; their embedded `run.json` records identify runs
made with older settings.
