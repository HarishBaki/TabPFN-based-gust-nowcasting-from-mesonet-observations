# Combined SHAP figure: overall, season, and solar regime

Row 1: overall predictor-type importance at all 24 leads (Figure 4a) with 95% case-bootstrap shading
(2,000 resamples of the 480 explained cases). Row 2: winter (DJF) and summer (JJA). Row 3: day and night. Rows 2-3 use the
5,000-case records at the three anchor leads (T+60, T+180, T+360); shading is the 95% calendar-day
cluster-bootstrap interval, and the lines connect discrete estimates only as a guide.

```python
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from gustnow.config import load_paths
from gustnow.features import feature_category

paths = load_paths()
MPS = r"$\mathrm{m\,s^{-1}}$"
STYLE = {"NYSM": ("red", "-"), "HRRR": ("blue", "-"), "geographic": ("k", "--"), "temporal": ("k", "-")}
TOP_K = 5

shap_dir = paths.results_dir / "shap_production"
manifest = json.loads((shap_dir / "manifest.json").read_text())
recs = [np.load(shap_dir / f"step_{s:02d}" / "merged.npz", allow_pickle=False) for s in manifest["steps"]]
names = recs[0]["feature_names"]
cats = np.array([feature_category(n) for n in names])
leads = np.array([int(r["lead_min"]) for r in recs])
assert len(recs) == 24

rng = np.random.default_rng(0)
N_BOOT = 2000
mean = {c: [] for c in STYLE}
lo = {c: [] for c in STYLE}
hi = {c: [] for c in STYLE}
for r in recs:
    a = np.abs(r["values"])                      # (cases, features)
    imp = a.mean(axis=0)
    for c in STYLE:
        top = np.flatnonzero(cats == c)[np.argsort(imp[cats == c])[-TOP_K:]]
        per_case = a[:, top].mean(axis=1)        # top-5 mean |SHAP| for each case
        boot = per_case[rng.integers(0, len(per_case), (N_BOOT, len(per_case)))].mean(axis=1)
        mean[c].append(per_case.mean())
        lo[c].append(np.percentile(boot, 2.5))
        hi[c].append(np.percentile(boot, 97.5))

summary = pd.read_csv(paths.results_dir / "shap_temporal_subgroups" / "summary.csv")
assert np.isfinite(summary.select_dtypes("number")).all().all()
anchors = sorted(summary.lead_min.unique())
```

```python
PANELS = [("season", "DJF", "Winter (DJF)"), ("season", "JJA", "Summer (JJA)"),
          ("day_night", "day", "Day"), ("day_night", "night", "Night")]

fig = plt.figure(figsize=(12, 13))
gs = fig.add_gridspec(3, 2, height_ratios=[1.1, 1, 1], hspace=0.38, wspace=0.12)

ax0 = fig.add_subplot(gs[0, :])
for c, (color, ls) in STYLE.items():
    m = np.array(mean[c])
    ax0.plot(leads, m, color=color, linestyle=ls, linewidth=1.8, label=c)
    ax0.fill_between(leads, lo[c], hi[c], color=color, alpha=0.18, linewidth=0)
ax0.set(xlim=(leads.min(), leads.max()), ylim=(0, None))
ax0.set_xlabel("Forecast lead (min)", fontsize=13)
ax0.set_ylabel(f"Mean |SHAP| of top-{TOP_K} features ({MPS})", fontsize=12)
ax0.set_title("Overall", fontsize=15)
ax0.grid(True, linestyle=":", alpha=0.5)
ax0.text(0, 1.03, "(a)", transform=ax0.transAxes, fontsize=16, fontweight="bold")

axes = [fig.add_subplot(gs[1 + i // 2, i % 2]) for i in range(4)]
for ax, (typ, grp, title), letter in zip(axes, PANELS, "bcde"):
    panel = summary[(summary.summary_type == typ) & (summary.group == grp)]
    for c, (color, ls) in STYLE.items():
        rows = panel[panel.category == c].sort_values("lead_min")
        ax.plot(rows.lead_min, rows.importance, color=color, linestyle=ls, linewidth=1.8,
                marker="o", markersize=4)
        ax.fill_between(rows.lead_min, rows["importance_lower_2.5"], rows["importance_upper_97.5"],
                        color=color, alpha=0.18, linewidth=0)
    ax.set_xlim(anchors[0], anchors[-1])
    ax.set_xticks(anchors)
    ax.set_title(title, fontsize=14)
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.text(0, 1.03, f"({letter})", transform=ax.transAxes, fontsize=16, fontweight="bold")
top = max(a.get_ylim()[1] for a in axes)
for i, ax in enumerate(axes):
    ax.set_ylim(0, top)
    if i % 2:
        ax.tick_params(labelleft=False)
    else:
        ax.set_ylabel(f"Mean |SHAP| ({MPS})", fontsize=12)
    if i >= 2:
        ax.set_xlabel("Forecast lead (min)", fontsize=13)

handles, labels = ax0.get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=12,
           bbox_to_anchor=(0.5, 0.04))
out_dir = paths.figures_dir.resolve().parents[2] / "visualizations" / "shap_combined"
out_dir.mkdir(parents=True, exist_ok=True)
fig.savefig(out_dir / "fig_shap_combined.png", dpi=200, bbox_inches="tight")
fig.savefig(out_dir / "fig_shap_combined.pdf", bbox_inches="tight")
print(out_dir)
```
