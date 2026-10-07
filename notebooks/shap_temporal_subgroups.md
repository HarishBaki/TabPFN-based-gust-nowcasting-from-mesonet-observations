# Seasonal and solar day/night SHAP contrasts

Supplement to Figure 4 using the complete 5,000-case SHAP records at T+60, T+180, and T+360.
Figure 4 separately uses a shared 480-case subset at all 24 production leads.

Points show the percentage departure from the corresponding all-case grouped importance. Whiskers
are 95% percentile intervals from 2,000 season-stratified local-calendar-day cluster-bootstrap
replicates. At each lead, up to five features per predictor category are selected using all 5,000
cases and then held fixed across every subgroup; the temporal and geographic categories contain only
four and two features, respectively. These intervals describe resampling uncertainty for the
constructed 2023 test distribution and are not population-level significance tests.

Seasons use the forecast-initialization date in `America/New_York`. Day and night are classified at
the target station and initialization time from solar elevation: day is elevation at least 0 degrees
and night is below 0 degrees. Lead times are discrete and are not connected.

```python
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from gustnow.config import load_paths

paths = load_paths()
root = paths.results_dir / "shap_temporal_subgroups"
summary = pd.read_csv(root / "summary.csv")
manifest = json.loads((root / "manifest.json").read_text())

assert len(summary) == 72
assert sorted(summary.lead_min.unique()) == manifest["lead_minutes"]
assert set(summary.summary_type) == {"season", "day_night"}
assert np.isfinite(summary.select_dtypes("number")).all().all()
summary.head()
```

## Combined subgroup figure

```python
CATEGORIES = ["NYSM", "HRRR", "temporal", "geographic"]
GROUPS = {
    "season": ["DJF", "MAM", "JJA", "SON"],
    "day_night": ["day", "night"],
}
COLORS = {
    "DJF": "#377eb8", "MAM": "#4daf4a", "JJA": "#ff9f1c", "SON": "#984ea3",
    "day": "#e6a700", "night": "#253494",
}
MARKERS = {"DJF": "o", "MAM": "s", "JJA": "^", "SON": "D", "day": "o", "night": "s"}

limit = 5 * np.ceil(max(abs(summary["departure_lower_2.5"].min()),
                        abs(summary["departure_upper_97.5"].max())) / 5)
fig, axes = plt.subplots(2, 3, figsize=(15, 8.5), sharex=True, sharey=True)
y_base = np.arange(len(CATEGORIES))[::-1]

for row_i, summary_type in enumerate(("season", "day_night")):
    groups = GROUPS[summary_type]
    offsets = np.linspace(-0.24, 0.24, len(groups))
    if len(groups) == 2:
        offsets = np.array([-0.12, 0.12])
    for col_i, lead in enumerate(manifest["lead_minutes"]):
        ax = axes[row_i, col_i]
        panel = summary[(summary.summary_type == summary_type) & (summary.lead_min == lead)]
        for offset, group in zip(offsets, groups):
            rows = panel[panel.group == group].set_index("category").loc[CATEGORIES]
            center = rows.departure_percent.to_numpy()
            lower = rows["departure_lower_2.5"].to_numpy()
            upper = rows["departure_upper_97.5"].to_numpy()
            ax.errorbar(
                center, y_base + offset,
                xerr=np.vstack([center - lower, upper - center]),
                fmt=MARKERS[group], color=COLORS[group], label=group,
                markersize=5.5, capsize=2.5, elinewidth=1.3, linewidth=0,
            )
        ax.axvline(0, color="0.35", linestyle="--", linewidth=1)
        ax.set_xlim(-limit, limit)
        ax.set_yticks(y_base, CATEGORIES)
        ax.grid(axis="x", linestyle=":", alpha=0.45)
        if row_i == 0:
            ax.set_title(f"T+{lead} min", fontsize=14)
        if row_i == 1:
            ax.set_xlabel("Departure from all-case importance (%)", fontsize=11)
        if col_i == 2:
            ax.legend(title="Season" if row_i == 0 else "Solar regime",
                      loc="upper right", fontsize=9, title_fontsize=9)

fig.text(0.012, 0.72, "Season", rotation=90, va="center", fontsize=13, weight="bold")
fig.text(0.012, 0.29, "Day/night", rotation=90, va="center", fontsize=13, weight="bold")
fig.suptitle("Temporal variation in grouped SHAP importance", fontsize=17, y=0.995)
fig.tight_layout(rect=(0.035, 0, 1, 0.97), h_pad=2.2)
paths.figures_dir.mkdir(parents=True, exist_ok=True)
out = paths.figures_dir / "figS_shap_temporal_subgroups.png"
fig.savefig(out, dpi=220, bbox_inches="tight")
out
```

### Interpretation

This figure shows the percentage deviation of each subgroup from the corresponding all-case SHAP
importance at T+60, T+180, and T+360 minutes. The all-case importance itself is not plotted here; it
is the reference represented by the vertical zero line in each panel. A point to the right of zero
means that the subgroup importance is above its all-case reference at that lead, while a point to the
left means that it is below the reference. The distance from zero gives the size of that relative
deviation, not the absolute importance of the predictor category. The whiskers show uncertainty in
the estimated deviation from resampling calendar days and describe variability within the 2023 test
distribution.

The comparison within each lead is not driven by different feature selection among subgroups. The
same features, chosen using all cases, are used for every season and for both day and night. NYSM and
HRRR contribute their five highest-ranked features, while all four temporal features (sine and cosine
of day-of-year and hour-of-day) and both geographic features (longitude and latitude) are included.
Consequently, nonzero deviations in the temporal and geographic categories indicate that their mean
absolute SHAP importance within a subgroup differs from the corresponding all-case reference.
Temporal deviations are expected in part because season and day/night are directly related to the
encoded time variables. Geographic deviations can arise because latitude and longitude represent
spatial differences among stations and can interact with weather conditions, season, and solar
regime. These relative deviations describe subgroup differences in model reliance and should not be
interpreted as absolute importance or as independent causal effects of time or location.

## Absolute subgroup importance across anchor leads

Unlike the percentage-departure figure above, this figure shows the absolute mean |SHAP| importance
for each subgroup in the same units as Figure 4(a). Each panel corresponds to one season or solar
regime, and the four lines show how the predictor-category importance changes across the three
available anchor leads. All panels share the same vertical scale. Whiskers are the corresponding 95%
calendar-day cluster-bootstrap intervals. Lines connect the three discrete estimates only as a visual
guide; subgroup SHAP values were not computed at the intervening lead times.

```python
LINE_STYLE = {
    "NYSM": {"color": "red", "linestyle": "-", "marker": "o"},
    "HRRR": {"color": "blue", "linestyle": "-", "marker": "s"},
    "geographic": {"color": "black", "linestyle": "--", "marker": "D"},
    "temporal": {"color": "black", "linestyle": "-", "marker": "^"},
}
PANELS = [
    ("season", "DJF", "DJF"),
    ("season", "MAM", "MAM"),
    ("season", "JJA", "JJA"),
    ("season", "SON", "SON"),
    ("day_night", "day", "Day"),
    ("day_night", "night", "Night"),
]

fig, axes = plt.subplots(2, 3, figsize=(14, 8), sharex=True, sharey=True)
for panel_i, (ax, (summary_type, group, title)) in enumerate(zip(axes.flat, PANELS)):
    panel = summary[(summary.summary_type == summary_type) & (summary.group == group)]
    for category, style in LINE_STYLE.items():
        rows = panel[panel.category == category].sort_values("lead_min")
        center = rows.importance.to_numpy()
        lower = rows["importance_lower_2.5"].to_numpy()
        upper = rows["importance_upper_97.5"].to_numpy()
        ax.errorbar(
            rows.lead_min, center,
            yerr=np.vstack([center - lower, upper - center]),
            label=category, markersize=5, capsize=2.5, linewidth=1.6,
            elinewidth=1, **style,
        )
    ax.set_title(title, fontsize=13)
    ax.set_xticks(manifest["lead_minutes"])
    ax.set_ylim(bottom=0)
    ax.grid(True, linestyle=":", alpha=0.45)
    ax.text(-0.12, 1.04, f"({chr(97 + panel_i)})", transform=ax.transAxes,
            fontsize=13, fontweight="bold")
    if panel_i // 3 == 1:
        ax.set_xlabel("Forecast lead (min)")
    if panel_i % 3 == 0:
        ax.set_ylabel(r"Mean $|\mathrm{SHAP}|$ (m s$^{-1}$)")

handles, labels = axes.flat[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False,
           bbox_to_anchor=(0.5, -0.01))
fig.tight_layout(rect=(0, 0.055, 1, 1), h_pad=2.0, w_pad=1.4)
out_absolute = paths.figures_dir / "figS_shap_temporal_subgroups_absolute.png"
fig.savefig(out_absolute, dpi=220, bbox_inches="tight")
out_absolute
```

### Numerical values and sample counts

The absolute values plotted above and their sample counts are retained in the companion table.

```python
summary[[
    "lead_min", "summary_type", "group", "category", "sample_count", "date_count",
    "importance", "importance_lower_2.5", "importance_upper_97.5", "overall_importance",
    "departure_percent", "departure_lower_2.5", "departure_upper_97.5",
]].round(4)
```
