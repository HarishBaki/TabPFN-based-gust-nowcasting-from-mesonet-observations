# Figures — TabPFN gust nowcasting from NYSM observations

All paper figures in one notebook. Each figure has its own `## Figure N` section with a short
description, the plotting cell, and (where useful) a table of the numbers behind it. Every figure
is saved as a PNG to `figures/`. Layout, colours and labels follow the published figures in the
`manuscript` repository (`figure1.png` … `figure4.png`).

| Section | Paper figure | Reads | Written by |
|---|---|---|---|
| Figure 1 | RMSE by lead time, 2023 test set | `results/<RUN_ROOT>/<setup>__test_2023/metrics.csv` | `scripts/05_train_predict.py` (or `00_export_legacy_results.py` for `legacy`) |
| Figure 2 | 26 Mar 2023 case: gust maps and station series | `results/<setup>__case_20230326_0000/predictions.npz` | `scripts/05_train_predict.py --test case_20230326_0000` |
| Figure 3 | 26 Mar 2023 case: distributional verification | same | same |
| Figure 4 | SHAP feature importance of TabPFN-Hybrid | `results/shap/hybrid__test_2023/step_XX.npz`, `derived/datasets/test_2023.npz` | `scripts/06_shap.py` |

The three TabPFN setups differ only in their predictors: **HRRR** (HRRR guidance only),
**NYSM** (station observations only) and **Hybrid** (both). Persistence and raw HRRR are the
baselines.

Run `Setup` first; after that each figure section runs on its own, e.g.
`nbrun notebooks/figures.ipynb --cells 1 --section "Figure 3" --kernel gustnow`
(Setup is code cell 1).

## Setup

Imports, paths, and everything shared across figures: the 26 March 2023 case predictions
(Figs. 2 and 3), station coordinates, and plotting helpers.

```python
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from gustnow.config import load_experiment, load_paths
from gustnow.dataset import dataset_file, load_dataset
from gustnow.features import build_design_matrix, feature_category
from gustnow.metrics import kantorovich_distance, log_mean_bias, station_distance_km

paths, cfg = load_paths(), load_experiment()
SETUPS = ("hybrid", "nysm", "hrrr")
LABEL = {"hrrr": "TabPFN-HRRR", "nysm": "TabPFN-NYSM", "hybrid": "TabPFN-Hybrid"}
SELECTED_LEADS = [15, 60, 120, 240, 360]   # minutes, for the summary tables
MPS = r"$\mathrm{m\,s^{-1}}$"

def lead_minutes(pred):
    """Lead time in minutes of each forecast step (5-min steps, first step = +5 min)."""
    return (pred["steps"] + 1) * 5

def station_lonlat(pred):
    """Station longitude and latitude, stored in the features relative to a reference point."""
    return pred["x_static"][:, 0] + cfg["ref_lon"], pred["x_static"][:, 1] + cfg["ref_lat"]

def predictive_quantile(pred, q):
    """Quantile q of TabPFN's predictive distribution (piecewise-uniform over the bins), (stations, steps).

    The stored `quantiles` are only 0.1, 0.2, ..., 0.9; this reads any level from the saved logits.
    """
    logits = pred["logits"] - pred["logits"].max(axis=-1, keepdims=True)   # (steps, stations, bins)
    prob = np.exp(logits)
    cdf = np.cumsum(prob / prob.sum(axis=-1, keepdims=True), axis=-1)
    out = np.empty(cdf.shape[:2])
    for j, borders in enumerate(pred["borders"]):
        for i in range(cdf.shape[1]):
            out[j, i] = np.interp(q, np.r_[0.0, cdf[j, i]], borders)
    return out.T

def panel_label(ax, letter, x=-0.02, y=1.03, fontsize=20):
    ax.text(x, y, f"({letter})", transform=ax.transAxes, fontsize=fontsize, ha="left", va="bottom")

def save(fig, name):
    paths.figures_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(paths.figures_dir / f"{name}.png", dpi=200, bbox_inches="tight")

# 26 March 2023 case: forecasts issued 00 UTC at every station, one file per setup.
CASE = "case_20230326_0000"
case = {s: np.load(paths.results_dir / f"{s}__{CASE}" / "predictions.npz") for s in SETUPS}
ref = case["hybrid"]
assert all(np.array_equal(ref["y"], p["y"]) for p in case.values()), "setups must share the case samples"
case_lon, case_lat = station_lonlat(ref)
case_lead = lead_minutes(ref)
case_hours = case_lead / 60
```

## Figure 1 — RMSE by lead time

RMSE of 6-hour wind gust nowcasts over the 5000 test samples from 2023 (all stations), for
persistence, raw HRRR, and the three TabPFN setups.

`RUN_ROOT = "legacy"` uses the lead author's original results, exported by
`scripts/00_export_legacy_results.py`; set it to `""` for results regenerated with
`scripts/05_train_predict.py`.

```python
RUN_ROOT = "legacy"

metrics = {s: pd.read_csv(paths.results_dir / RUN_ROOT / f"{s}__test_2023" / "metrics.csv") for s in SETUPS}

def rmse_curve(setup, model):
    df = metrics[setup][metrics[setup].model == model]
    return pd.Series(df.rmse.values, index=df.lead_min.values)

rmse = {
    "Persistence": (rmse_curve("hybrid", "persistence"), "k-"),
    "HRRR": (rmse_curve("hrrr", "hrrr"), "r--"),
    "TabPFN-HRRR": (rmse_curve("hrrr", "tabpfn"), "r-"),
    "TabPFN-NYSM": (rmse_curve("nysm", "tabpfn"), "b-"),
    "TabPFN-Hybrid": (rmse_curve("hybrid", "tabpfn"), "g-"),
}

fig, ax = plt.subplots(figsize=(10, 5))
for name, (y, style) in rmse.items():
    ax.plot(y.index, y.values, style, label=name)
ax.set_xlabel("Forecast Time (mins)", fontsize=16)
ax.set_ylabel(f"RMSE ({MPS})", fontsize=16)
ax.legend(loc="lower right", fontsize="large")
ax.grid(True, linestyle=":", alpha=0.5)
ax.set_ylim(0, 4.0)
fig.tight_layout()
save(fig, "fig1_rmse_by_lead_time")
```

### RMSE at selected lead times (m/s)

```python
pd.DataFrame({name: y.reindex(SELECTED_LEADS) for name, (y, _) in rmse.items()}).rename_axis("lead_min").round(3)
```

## Figure 2 — 26 March 2023 case: observed and predicted gust maps

Forecasts issued 2023-03-26 00 UTC at every station.
Top row (a–c): NYSM observed 10-m gust at 15, 120 and 240 min after initialisation. Middle row
(d–f): TabPFN-Hybrid predictions for the same times. Bottom row (g–i): 6-hour series at three
representative stations (circled and labelled on panel a): observations, persistence,
TabPFN-Hybrid with its 25–75 % predictive range, and TabPFN-HRRR.

```python
LEADS = [15, 120, 240]                       # map columns, minutes
STATIONS = ["WARS", "RUSH", "CHAZ"]          # time-series panels g–i
# label position on panel (a), as (dlon, dlat) from the station
LABEL_OFFSET = {"WARS": (-0.4, -1.1), "RUSH": (-0.1, 0.8), "CHAZ": (1.0, 0.4)}
VMIN, VMAX = 0, 20                           # m/s, colour scale of all maps
EXTENT = [-80.6, -71.3, 39.9, 45.6]
Q_LO, Q_HI = 0.25, 0.75

station_idx = {s: int(np.where(ref["sites"] == s)[0][0]) for s in STATIONS}
highlight = list(station_idx.values())
lo, hi = predictive_quantile(ref, Q_LO), predictive_quantile(ref, Q_HI)

def station_map(ax, values):
    ax.set_extent(EXTENT, ccrs.PlateCarree())
    ax.add_feature(cfeature.LAND.with_scale("50m"))
    ax.add_feature(cfeature.LAKES.with_scale("50m"), edgecolor="k", linewidth=0.6)
    ax.add_feature(cfeature.STATES.with_scale("50m"), edgecolor="k", linewidth=0.6, facecolor="none")
    ax.add_feature(cfeature.COASTLINE.with_scale("50m"), linewidth=0.6)
    kw = dict(c=values, cmap="jet", vmin=VMIN, vmax=VMAX, edgecolors="k", transform=ccrs.PlateCarree())
    sc = ax.scatter(case_lon, case_lat, s=90, linewidths=0.8, **kw)
    ax.scatter(case_lon[highlight], case_lat[highlight], s=200, linewidths=3,
               **{**kw, "c": values[highlight]})
    return sc

fig = plt.figure(figsize=(20, 14))
gs = fig.add_gridspec(3, 3, height_ratios=[1, 1, 0.95], hspace=0.18, wspace=0.05)
gs_series = gs[2, :].subgridspec(1, 3, wspace=0.12)   # series need room for their y tick labels
letters = iter("abcdefghi")

for row, (field, title) in enumerate([(ref["y"], "NYSM observations"), (ref["mean"], "TabPFN-Hybrid")]):
    for col, lead in enumerate(LEADS):
        j = int(np.where(case_lead == lead)[0][0])
        ax = fig.add_subplot(gs[row, col], projection=ccrs.PlateCarree())
        sc = station_map(ax, field[:, j])
        ax.set_title(f"{title}: {lead} mins", fontsize=15)
        panel_label(ax, next(letters))
        if row == 0 and col == 0:
            for s, i in station_idx.items():
                dx, dy = LABEL_OFFSET[s]
                ax.annotate(s, (case_lon[i], case_lat[i]), xytext=(case_lon[i] + dx, case_lat[i] + dy),
                            fontsize=11, ha="center", va="center",
                            bbox=dict(boxstyle="ellipse", fc="w", ec="#1f2a44", lw=1.5),
                            arrowprops=dict(arrowstyle="-", color="k", lw=2))   # PlateCarree axes: data = lon/lat
    cax = fig.add_axes([0.915, gs[row, 2].get_position(fig).y0 + 0.03, 0.008,
                        gs[row, 2].get_position(fig).height - 0.06])
    fig.colorbar(sc, cax=cax, ticks=range(VMIN, VMAX + 1, 5)).ax.tick_params(labelsize=13)

for col, (s, i) in enumerate(station_idx.items()):
    ax = fig.add_subplot(gs_series[col])
    ax.axvline(0, color="0.4", linestyle=":", linewidth=1, label="Forecast Start")
    ax.plot(np.r_[0, case_hours], np.r_[ref["persistence"][i], ref["y"][i]], color="darkorange",
            label="NYSM (Ground Truth)")
    ax.plot(0, ref["persistence"][i], "o", color="darkorange")
    ax.plot([0, case_hours[-1]], [ref["persistence"][i]] * 2, "--", color="dodgerblue", label="Persistence")
    ax.plot(case_hours, ref["mean"][i], "--", color="green", label="TabPFN-Hybrid")
    ax.plot(case_hours, case["hrrr"]["mean"][i], "--", color="red", label="TabPFN-HRRR")
    ax.fill_between(case_hours, lo[i], hi[i], color="green", alpha=0.12, linewidth=0,
                    label="TabPFN-Hybrid (25th–75th %)")
    ax.set_title(s, fontsize=22)
    panel_label(ax, next(letters))
    ax.set_ylim(0, 35)
    ax.set_xticks(range(7))
    ax.set_xlabel("Time [hr]", fontsize=15)
    ax.grid(True, linestyle=":", alpha=0.5)
    if col == 0:
        ax.set_ylabel(f"Gust ({MPS})", fontsize=15)
    if col == 2:
        ax.legend(loc="upper right", fontsize=11)

save(fig, "fig2_case_20230326_maps")
```

## Figure 3 — 26 March 2023 case: distributional verification

(a) First-order Kantorovich distance (km) between the predicted and observed gust fields over all
stations, each normalised to unit total mass, by lead time: how far, on average, gust "mass" has to
move to turn the forecast field into the observed one. (b) Logarithmic bias ratio,
log(mean predicted / mean observed); zero is unbiased.

```python
dist = station_distance_km(case_lat, case_lon)
obs = ref["y"][:, ref["steps"]]

# forecast fields (stations x lead times) and line styles, as in the published figure
fields = {
    "Persistence": (np.repeat(ref["persistence"][:, None], len(case_lead), axis=1), "k-"),
    "TabPFN-Hybrid": (case["hybrid"]["mean"], "g-"),
    "TabPFN-HRRR": (case["hrrr"]["mean"], "r-"),
}

scores = pd.DataFrame([
    {"model": name, "lead_min": t,
     "kantorovich_km": kantorovich_distance(field[:, j], obs[:, j], dist),
     "log_mean_bias": log_mean_bias(field[:, j], obs[:, j])}
    for name, (field, _) in fields.items() for j, t in enumerate(case_lead)
])

fig, axes = plt.subplots(2, 1, figsize=(10, 10), sharex=True)
for name, (_, style) in fields.items():
    s = scores[scores.model == name]
    axes[0].plot(s.lead_min / 60, s.kantorovich_km, style, label=name)
    axes[1].plot(s.lead_min / 60, s.log_mean_bias, style, label=name)

axes[0].set(ylim=(0, 60))
axes[0].set_ylabel("Kantorovich distance (km)", fontsize=15)
axes[0].set_title("Kantorovich distance", fontsize=18)
axes[0].legend(loc="upper left", fontsize=13)
axes[1].set(ylim=(-0.5, 0.5))
axes[1].set_ylabel("Log bias ratio", fontsize=15)
axes[1].set_title("Log bias", fontsize=18)
axes[1].legend(loc="upper right", fontsize=13)
axes[1].set_xlabel("Forecast Time (Hrs)", fontsize=16)
axes[1].tick_params(labelbottom=True)
for ax, letter in zip(axes, "ab"):
    panel_label(ax, letter, x=0, y=1.02, fontsize=22)
    ax.grid(True, linestyle=":", alpha=0.5)
fig.tight_layout(h_pad=2.5)
save(fig, "fig3_distributional_verification")
```

### Scores at selected lead times

```python
scores[scores.lead_min.isin(SELECTED_LEADS)].pivot(
    index="lead_min", columns="model", values=["kantorovich_km", "log_mean_bias"]).round(3)
```

## Figure 4 — SHAP feature importance of TabPFN-Hybrid

(a) Importance of each predictor type (NYSM observations, HRRR guidance, temporal and geographic
encodings) by lead time: the mean |SHAP| of the type's five most important features, where a
feature's importance is its mean |SHAP| over the explained 2023 test samples. Dashed lines mark the
lead times of (b) and (c).
(b), (c) SHAP values of the 10 most important individual features at 60 and 360 min lead time, one
dot per explained sample, coloured by the feature's value (beeswarm).

```python
SHAP_DIR = paths.results_dir / "shap" / "hybrid__test_2023"
records = [np.load(f) for f in sorted(SHAP_DIR.glob("step_*.npz"))]
assert records, f"no SHAP results in {SHAP_DIR}; run scripts/06_shap.py"
names = records[0]["feature_names"]
categories = np.array([feature_category(n) for n in names])
shap_lead = np.array([int(r["lead_min"]) for r in records])
print(f"{len(records)} lead times, {records[0]['values'].shape[0]} samples each")

# feature values of the explained samples, for the beeswarm colours
test = load_dataset(dataset_file(paths.derived_dir, "test_2023"))
x_test, _ = build_design_matrix(test["x_features"], test["x_static"], test["hrrr"], "hybrid")
assert x_test.shape[1] == len(names)

# feature importance: mean |SHAP| over explained samples -> (lead times, features)
importance = pd.DataFrame(np.stack([np.abs(r["values"]).mean(axis=0) for r in records]),
                          index=shap_lead, columns=names)

# colours and styles of the published panel (a)
CATEGORY_STYLE = {"NYSM": ("red", "-"), "HRRR": ("blue", "-"), "geographic": ("k", "--"), "temporal": ("k", "-")}
TOP_K = 5          # features per type averaged in (a)
RANK_LEADS = [60, 360]
N_TOP = 10         # features shown in (b), (c)
SHAP_CMAP = LinearSegmentedColormap.from_list("shap", ["#008bfb", "#ff0051"])

def category_importance(row):
    """Mean of the TOP_K largest feature importances within each predictor type."""
    return pd.Series({c: np.sort(row[categories == c].values)[-TOP_K:].mean() for c in CATEGORY_STYLE})

by_category = importance.apply(category_importance, axis=1)

def swarm_offsets(x, n_bins=100, half_width=0.4):
    """Vertical offsets that stack points with similar x symmetrically around 0 (beeswarm layout)."""
    bins = np.round((x - x.min()) / (np.ptp(x) + 1e-12) * n_bins).astype(int)
    y = np.zeros(len(x))
    for b in np.unique(bins):
        members = np.flatnonzero(bins == b)
        rank = np.arange(len(members))
        y[members] = np.ceil(rank / 2) * np.where(rank % 2, -1, 1)
    return y * half_width / max(np.abs(y).max(), 1)

def beeswarm(ax, record, n_top):
    values = record["values"]
    feats = x_test[record["sample_index"]]
    top = np.argsort(np.abs(values).mean(axis=0))[::-1][:n_top]
    for row, f in enumerate(top):
        y = n_top - 1 - row
        if row % 2:
            ax.axhspan(y - 0.5, y + 0.5, color="0.96", zorder=0)
        lo_, hi_ = np.nanpercentile(feats[:, f], [5, 95])
        color = np.clip((feats[:, f] - lo_) / (hi_ - lo_ + 1e-12), 0, 1)
        ax.scatter(values[:, f], y + swarm_offsets(values[:, f]), c=color, cmap=SHAP_CMAP, vmin=0, vmax=1,
                   s=6, linewidths=0, zorder=2)
    ax.axvline(0, color="0.6", linewidth=0.8, zorder=1)
    ax.set_yticks(range(n_top))
    ax.set_yticklabels(names[top][::-1], fontsize=12)
    ax.set_ylim(-0.5, n_top - 0.5)
    ax.set_xlabel(f"SHAP value (impact on model output, {MPS})", fontsize=11)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)

fig = plt.figure(figsize=(18, 11))
gs = fig.add_gridspec(2, 2, height_ratios=[1, 0.9], hspace=0.3, wspace=0.55)

ax = fig.add_subplot(gs[0, :])
for cat, (color, ls) in CATEGORY_STYLE.items():
    ax.plot(by_category.index, by_category[cat], color=color, linestyle=ls, label=f"{cat} attribution")
for lead in RANK_LEADS:
    ax.axvline(lead, color="0.4", linestyle="--")
ax.set(xlim=(0, None), ylim=(0, None))
ax.set_xlabel("Forecast Time (mins)", fontsize=16)
ax.set_ylabel(f"Mean |SHAP| of top-{TOP_K} features ({MPS})", fontsize=13)
ax.set_title("Predictor-type importance", fontsize=20)
ax.legend(loc="upper right", fontsize=13)
ax.grid(True, linestyle=":", alpha=0.5)
panel_label(ax, "a", x=0, y=1.02, fontsize=22)

for col, (lead, letter) in enumerate(zip(RANK_LEADS, "bc")):
    ax = fig.add_subplot(gs[1, col])
    beeswarm(ax, records[int(np.where(shap_lead == lead)[0][0])], N_TOP)
    ax.set_title(f"t = {lead} mins", fontsize=20)
    panel_label(ax, letter, x=-0.25, y=1.02, fontsize=22)

cbar = fig.colorbar(plt.cm.ScalarMappable(cmap=SHAP_CMAP), ax=fig.axes[-1], shrink=0.9, pad=0.03, ticks=[0, 1])
cbar.ax.set_yticklabels(["Low", "High"])
cbar.set_label("Feature value", labelpad=-10)

save(fig, "fig4_shap")
```

### Predictor-type importance at selected lead times (m/s)

```python
by_category.reindex(SELECTED_LEADS).rename_axis("lead_min").round(3)
```
