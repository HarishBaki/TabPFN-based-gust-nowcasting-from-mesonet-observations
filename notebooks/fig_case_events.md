# Additional case events: gust maps, station series and distributional verification

Figures 2 and 3 of `figures.md` for further 2023 events, one pair per forecast issue time. The events follow the
lead author's case files (`figure_data/tabpfn_<setup>_case<name>*.pkl`): 1 April 2023 11 UTC and 3 February 2023
12, 15 and 18 UTC. The case datasets are built by `scripts/04_build_datasets.py --which case --cases <name>` and
predicted by `scripts/05_train_predict.py --case <setup> --test case_<name> --keep-distribution`. Layout, colours
and scales are those of Figures 2 and 3; the three highlighted stations are chosen automatically (largest observed
gust in the 6-hour window, at least 100 km apart) and can be overridden in `STATIONS`.

## Setup

```python
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from gustnow.config import load_experiment, load_paths, parse_time
from gustnow.dataset import dataset_file, load_dataset
from gustnow.metrics import kantorovich_distance, log_mean_bias, station_distance_km

paths, cfg = load_paths(), load_experiment()
SETUPS = ("hybrid", "nysm", "hrrr")
MPS = r"$\mathrm{m\,s^{-1}}$"
LEADS = [15, 120, 240]
VMIN, VMAX = 0, 20
EXTENT = [-80.6, -71.3, 39.9, 45.6]
Q_LO, Q_HI = 0.25, 0.75
OUT = paths.figures_dir.resolve().parents[2] / "visualizations" / "case_events"

# (case dataset, index of the issue time in that dataset, file tag)
EVENTS = [("20230401_1100", 0, "20230401_1100"),
          ("20230203_1200_1800", 0, "20230203_1200"),
          ("20230203_1200_1800", 1, "20230203_1500"),
          ("20230203_1200_1800", 2, "20230203_1800")]
STATIONS = {}          # optional override per tag, e.g. {"20230401_1100": ["WARS", "RUSH", "CHAZ"]}


def panel_label(ax, letter, x=-0.02, y=1.03, fontsize=20):
    ax.text(x, y, f"({letter})", transform=ax.transAxes, fontsize=fontsize, ha="left", va="bottom")


def predictive_quantile(pred, q, rows):
    """Quantile q of TabPFN's predictive distribution for sample rows `rows`, (stations, steps)."""
    logits = pred["logits"][:, rows] - pred["logits"][:, rows].max(axis=-1, keepdims=True)
    prob = np.exp(logits)
    cdf = np.cumsum(prob / prob.sum(axis=-1, keepdims=True), axis=-1)
    out = np.empty(cdf.shape[:2])
    for j, borders in enumerate(pred["borders"]):
        for i in range(cdf.shape[1]):
            out[j, i] = np.interp(q, np.r_[0.0, cdf[j, i]], borders)
    return out.T


def load_event(case_name, k):
    pred = {s: np.load(paths.results_dir / f"{s}__case_{case_name}" / "predictions.npz") for s in SETUPS}
    data = load_dataset(dataset_file(paths.derived_dir, f"case_{case_name}"))
    for s in SETUPS:
        assert np.array_equal(pred[s]["y"], data["y"]) and np.array_equal(pred[s]["sites"], data["sites"])
    rows = np.flatnonzero(data["time_index"] == k)
    ev = {s: {key: pred[s][key][rows] for key in ("y", "mean", "persistence", "sites", "x_static")} for s in SETUPS}
    ref = ev["hybrid"]
    lon, lat = ref["x_static"][:, 0] + cfg["ref_lon"], ref["x_static"][:, 1] + cfg["ref_lat"]
    lead = (pred["hybrid"]["steps"] + 1) * 5
    lo, hi = predictive_quantile(pred["hybrid"], Q_LO, rows), predictive_quantile(pred["hybrid"], Q_HI, rows)
    issue = parse_time(cfg["case_studies"][case_name][k]) + pd.Timedelta(hours=6)
    return ev, ref, lon, lat, lead, lo, hi, issue


def pick_stations(ref, lat, lon, n=3, min_km=100):
    order = np.argsort(-ref["y"].max(axis=1))
    dist = station_distance_km(lat, lon)
    chosen = []
    for i in order:
        if all(dist[i, j] >= min_km for j in chosen):
            chosen.append(int(i))
        if len(chosen) == n:
            break
    return [str(ref["sites"][i]) for i in chosen]


def label_offset(lon_i, lat_i):
    """Label position away from the map centre, so labels sit outside the station cluster."""
    cx, cy = np.mean(EXTENT[:2]), np.mean(EXTENT[2:])
    v = np.array([lon_i - cx, lat_i - cy]); v = v / (np.linalg.norm(v) + 1e-9)
    x = np.clip(lon_i + 1.0 * v[0], EXTENT[0] + 0.7, EXTENT[1] - 0.7)     # keep labels inside the map,
    y = np.clip(lat_i + 0.8 * v[1], EXTENT[2] + 0.4, EXTENT[3] - 0.5)     # clear of the panel title
    return x - lon_i, y - lat_i
```

## Gust maps and station series (Figure 2 layout)

```python
def figure_maps(case_name, k, tag):
    ev, ref, lon, lat, lead, lo, hi, issue = load_event(case_name, k)
    stations = STATIONS.get(tag) or pick_stations(ref, lat, lon)
    station_idx = {s: int(np.where(ref["sites"] == s)[0][0]) for s in stations}
    highlight = list(station_idx.values())
    hours = lead / 60

    def station_map(ax, values):
        ax.set_extent(EXTENT, ccrs.PlateCarree())
        ax.add_feature(cfeature.LAND.with_scale("50m"))
        ax.add_feature(cfeature.LAKES.with_scale("50m"), edgecolor="k", linewidth=0.6)
        ax.add_feature(cfeature.STATES.with_scale("50m"), edgecolor="k", linewidth=0.6, facecolor="none")
        ax.add_feature(cfeature.COASTLINE.with_scale("50m"), linewidth=0.6)
        kw = dict(c=values, cmap="jet", vmin=VMIN, vmax=VMAX, edgecolors="k", transform=ccrs.PlateCarree())
        sc = ax.scatter(lon, lat, s=90, linewidths=0.8, **kw)
        ax.scatter(lon[highlight], lat[highlight], s=200, linewidths=3, **{**kw, "c": values[highlight]})
        return sc

    fig = plt.figure(figsize=(20, 14))
    gs = fig.add_gridspec(3, 3, height_ratios=[1, 1, 0.95], hspace=0.18, wspace=0.05)
    gs_series = gs[2, :].subgridspec(1, 3, wspace=0.12)
    letters = iter("abcdefghi")
    for row, (field, title) in enumerate([(ref["y"], "NYSM observations"), (ref["mean"], "TabPFN-Hybrid")]):
        for col, t in enumerate(LEADS):
            j = int(np.where(lead == t)[0][0])
            ax = fig.add_subplot(gs[row, col], projection=ccrs.PlateCarree())
            sc = station_map(ax, field[:, j])
            ax.set_title(f"{title}: {t} mins", fontsize=15)
            panel_label(ax, next(letters))
            if row == 0 and col == 0:
                for s, i in station_idx.items():
                    dx, dy = label_offset(lon[i], lat[i])
                    ax.annotate(s, (lon[i], lat[i]), xytext=(lon[i] + dx, lat[i] + dy), fontsize=11,
                                ha="center", va="center", bbox=dict(boxstyle="ellipse", fc="w", ec="#1f2a44", lw=1.5),
                                arrowprops=dict(arrowstyle="-", color="k", lw=2))
        cax = fig.add_axes([0.915, gs[row, 2].get_position(fig).y0 + 0.03, 0.008,
                            gs[row, 2].get_position(fig).height - 0.06])
        fig.colorbar(sc, cax=cax, ticks=range(VMIN, VMAX + 1, 5)).ax.tick_params(labelsize=13)

    for col, (s, i) in enumerate(station_idx.items()):
        ax = fig.add_subplot(gs_series[col])
        ax.axvline(0, color="0.4", linestyle=":", linewidth=1, label="Forecast Start")
        ax.plot(np.r_[0, hours], np.r_[ref["persistence"][i], ref["y"][i]], color="darkorange", label="NYSM (Ground Truth)")
        ax.plot(0, ref["persistence"][i], "o", color="darkorange")
        ax.plot([0, hours[-1]], [ref["persistence"][i]] * 2, "--", color="dodgerblue", label="Persistence")
        ax.plot(hours, ref["mean"][i], "--", color="green", label="TabPFN-Hybrid")
        ax.plot(hours, ev["hrrr"]["mean"][i], "--", color="red", label="TabPFN-HRRR")
        ax.fill_between(hours, lo[i], hi[i], color="green", alpha=0.12, linewidth=0, label="TabPFN-Hybrid (25th–75th %)")
        ax.set_title(s, fontsize=22)
        panel_label(ax, next(letters))
        ax.set_ylim(0, 35)
        ax.set_xticks(range(7))
        ax.set_xlabel("Time [hr]", fontsize=15)
        ax.grid(True, linestyle=":", alpha=0.5)
        if col == 0:
            ax.set_ylabel(f"Gust ({MPS})", fontsize=15)
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=6, fontsize=12, frameon=False,
               bbox_to_anchor=(0.5, gs[2, 0].get_position(fig).y0 - 0.035))
    out = OUT / tag
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"fig2_case_{tag}_maps.png", dpi=200, bbox_inches="tight")
    fig.savefig(out / f"fig2_case_{tag}_maps.pdf", bbox_inches="tight")
    plt.close(fig)
    return {"tag": tag, "issue_utc": str(issue), "stations": len(ref["y"]), "highlighted": stations,
            "max_obs_gust": round(float(ref["y"].max()), 1)}


summary = pd.DataFrame([figure_maps(*e) for e in EVENTS])
summary
```

## Distributional verification (Figure 3 layout)

```python
def figure_verification(case_name, k, tag):
    ev, ref, lon, lat, lead, lo, hi, issue = load_event(case_name, k)
    dist = station_distance_km(lat, lon)
    obs = ref["y"]
    fields = {"Persistence": (np.repeat(ref["persistence"][:, None], len(lead), axis=1), "k-"),
              "TabPFN-Hybrid": (ev["hybrid"]["mean"], "g-"),
              "TabPFN-HRRR": (ev["hrrr"]["mean"], "r-")}
    scores = pd.DataFrame([
        {"model": name, "lead_min": t, "kantorovich_km": kantorovich_distance(field[:, j], obs[:, j], dist),
         "log_mean_bias": log_mean_bias(field[:, j], obs[:, j])}
        for name, (field, _) in fields.items() for j, t in enumerate(lead)])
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
    for ax, letter in zip(axes, "ab"):
        panel_label(ax, letter, x=0, y=1.02, fontsize=22)
        ax.grid(True, linestyle=":", alpha=0.5)
    fig.tight_layout(h_pad=2.5)
    out = OUT / tag
    fig.savefig(out / f"fig3_case_{tag}_verification.png", dpi=200, bbox_inches="tight")
    fig.savefig(out / f"fig3_case_{tag}_verification.pdf", bbox_inches="tight")
    plt.close(fig)
    scores["tag"] = tag
    return scores


scores = pd.concat([figure_verification(*e) for e in EVENTS])
scores[scores.lead_min.isin([15, 60, 120, 240, 360])].pivot_table(
    index=["tag", "lead_min"], columns="model", values=["kantorovich_km", "log_mean_bias"]).round(3)
```

## Supplementary Figure S4 (3 February and 1 April 2023)

The two additional events of supplement S4 side by side: Kantorovich distance (top) and log bias (bottom), from the
`scores` above. The panels match the per-case Figure 3 layouts of `20230203_1200` and `20230401_1100`.

```python
S4_EVENTS = [("20230203_1200", "3 Feb 2023, 12 UTC"), ("20230401_1100", "1 Apr 2023, 11 UTC")]
S4_STYLES = {"Persistence": "k-", "TabPFN-Hybrid": "g-", "TabPFN-HRRR": "r-"}

fig, axes = plt.subplots(2, 2, figsize=(16, 9), sharex=True)
for col, (tag, title) in enumerate(S4_EVENTS):
    ev_scores = scores[scores.tag == tag]
    for name, style in S4_STYLES.items():
        s = ev_scores[ev_scores.model == name]
        axes[0, col].plot(s.lead_min / 60, s.kantorovich_km, style, label=name)
        axes[1, col].plot(s.lead_min / 60, s.log_mean_bias, style, label=name)
    k_top = 10 * np.ceil(ev_scores.kantorovich_km.max() / 10) + 10
    axes[0, col].set(ylim=(0, k_top))
    axes[0, col].set_title(f"Kantorovich distance: {title}", fontsize=16)
    axes[1, col].set(ylim=(-0.5, 0.5))
    axes[1, col].set_title(f"Log bias: {title}", fontsize=16)
    axes[1, col].set_xlabel("Forecast Time (Hrs)", fontsize=14)
axes[0, 0].set_ylabel("Kantorovich distance (km)", fontsize=14)
axes[1, 0].set_ylabel("Log bias ratio", fontsize=14)
for ax, letter in zip(axes.flat, "abcd"):
    panel_label(ax, letter, x=0, y=1.02, fontsize=18)
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(loc="upper left" if ax in axes[0] else "lower left", fontsize=11)
fig.tight_layout(h_pad=2.5, w_pad=2.0)
out = OUT / "S4_feb_apr"
out.mkdir(parents=True, exist_ok=True)
fig.savefig(out / "figS4_case_events.png", dpi=200, bbox_inches="tight")
fig.savefig(out / "figS4_case_events.pdf", bbox_inches="tight")
plt.close(fig)
```
