---
jupyter:
  jupytext:
    formats: md:myst,ipynb
  kernelspec:
    display_name: gustnow-next
    language: python
    name: python3
---

# SHAP budget sensitivity

Diagnostics for the frozen OddSHAP experiment in `results/shap_sensitivity/`. This notebook does not
run SHAP; it visualizes the validated tables written by `scripts/07_summarize_shap_sensitivity.py`.

```{code-cell} ipython3
import json
import matplotlib.pyplot as plt
import pandas as pd

from gustnow.config import load_paths

paths = load_paths()
root = paths.results_dir / "shap_sensitivity"
summary = pd.read_csv(root / "summary.csv")
stability = pd.read_csv(root / "seed_stability.csv")
decision = json.loads((root / "decision.json").read_text())
decision
```

## Lower budget versus the 2,048 reference

```{code-cell} ipython3
metrics = [
    ("rank_spearman", "Feature-ranking correlation", 0.90),
    ("top10_overlap", "Top-10 overlap", 8),
    ("max_category_relative_difference", "Maximum category relative difference", 0.10),
]
fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
for ax, (column, label, threshold) in zip(axes, metrics):
    means = summary.groupby(["lead_min", "budget"])[column].mean().unstack()
    means.plot(marker="o", ax=ax)
    ax.axhline(threshold, color="0.4", linestyle="--", linewidth=1)
    ax.set(xlabel="Lead time (min)", ylabel=label)
    ax.grid(True, linestyle=":", alpha=0.4)
axes[0].legend(title="Budget", loc="best")
for ax in axes[1:]:
    ax.get_legend().remove()
fig.tight_layout()
paths.figures_dir.mkdir(parents=True, exist_ok=True)
fig.savefig(paths.figures_dir / "shap_sensitivity.png", dpi=180, bbox_inches="tight")
```

## Seed stability and pass table

```{code-cell} ipython3
stability.round(3)
```

```{code-cell} ipython3
summary.groupby(["lead_min", "budget"]).agg(
    all_seeds_pass=("passes", "all"),
    min_rank_correlation=("rank_spearman", "min"),
    min_top10_overlap=("top10_overlap", "min"),
    max_category_difference=("max_category_relative_difference", "max"),
).round(3)
```
