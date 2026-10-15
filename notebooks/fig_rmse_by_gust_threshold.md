# RMSE by lead time, conditioned on the maximum observed gust

Extension of Figure 1. Panel (a) is the 2023 test set of Figure 1. Panels (b)-(d) are each a separate
5,000-sample 2023 test set (not subsets of (a)), drawn only from windows whose maximum observed gust over the
6-hour target period exceeds 5, 10 or 14 m/s, and thinned so that no two samples at one station start less
than 12 h apart (`scripts/04_build_datasets.py --which test --min-target-gust X --min-separation-hours 12`).
Forecasts come from `scripts/05_train_predict.py --case <setup> --test <set>` with the unchanged training set.

Shading is the 95% percentile interval of 2,000 bootstrap resamples of whole forecast-issue days (the date
of `t0 + 6 h`), which keeps samples that share a weather event together. Raw HRRR is defined every 15 min.

```python
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from gustnow.config import load_paths
from gustnow.dataset import dataset_file, load_dataset
from gustnow.metrics import HRRR_OBS_STEPS

paths = load_paths()
MPS = r"$\mathrm{m\,s^{-1}}$"
PANELS = [("test_2023", "All samples", "test_2023_t0"),
          ("test_2023_gust5_sep12h", f"Max. gust > 5 {MPS}", None),
          ("test_2023_gust10_sep12h", f"Max. gust > 10 {MPS}", None),
          ("test_2023_gust14_sep12h", f"Max. gust > 14 {MPS}", None)]
SETUPS = ("hrrr", "nysm", "hybrid")
STYLE = {"Persistence": ("k", "-"), "HRRR": ("r", "--"), "TabPFN-HRRR": ("r", "-"),
         "TabPFN-NYSM": ("b", "-"), "TabPFN-Hybrid": ("g", "-")}
N_BOOT = 2000
LEAD = np.arange(1, 73) * 5
HRRR_LEAD = (np.array(HRRR_OBS_STEPS) + 1) * 5


def panel_errors(test, t0_file):
    """Squared errors (samples, leads) per curve, the issue day of each sample, and the sample count."""
    pred = {s: np.load(paths.results_dir / f"{s}__{test}" / "predictions.npz") for s in SETUPS}
    y = pred["hybrid"]["y"]
    for s in SETUPS:
        assert np.array_equal(pred[s]["y"], y) and np.array_equal(pred[s]["sites"], pred["hybrid"]["sites"])
        assert np.array_equal(pred[s]["persistence"], pred["hybrid"]["persistence"])
    meta = load_dataset(dataset_file(paths.derived_dir, t0_file or test))
    assert np.array_equal(meta["sites"], pred["hybrid"]["sites"]), "t0 must follow the prediction sample order"
    day = (meta["t0"].astype("datetime64[m]") + np.timedelta64(6, "h")).astype("datetime64[D]")
    hrrr = pred["hrrr"]["hrrr_target"][:, 1:]
    se = {"Persistence": (y - pred["hybrid"]["persistence"][:, None]) ** 2,
          "HRRR": (y[:, HRRR_OBS_STEPS] - hrrr) ** 2,
          **{f"TabPFN-{s.upper() if s != 'hybrid' else 'Hybrid'}": (y - pred[s]["mean"]) ** 2 for s in SETUPS}}
    return se, day, len(y)


def day_bootstrap_rmse(se, day, rng):
    """RMSE per lead and its 2.5/97.5 percentiles over resampled issue days."""
    days, idx = np.unique(day, return_inverse=True)
    counts = rng.multinomial(len(days), np.full(len(days), 1 / len(days)), size=N_BOOT)   # (boot, days)
    n_day = np.bincount(idx, minlength=len(days))
    out = {}
    for name, e in se.items():
        sse_day = np.zeros((len(days), e.shape[1]))
        np.add.at(sse_day, idx, e)
        boot = np.sqrt((counts @ sse_day) / (counts @ n_day)[:, None])
        out[name] = (np.sqrt(e.mean(axis=0)), *np.percentile(boot, [2.5, 97.5], axis=0))
    return out, len(days)


rng = np.random.default_rng(0)
res = {}
for test, title, t0_file in PANELS:
    se, day, n = panel_errors(test, t0_file)
    res[test] = (*day_bootstrap_rmse(se, day, rng), n)

# point estimates must equal the RMSE written by 05_train_predict.py
for test, *_ in PANELS:
    m = {s: pd.read_csv(paths.results_dir / f"{s}__{test}" / "metrics.csv") for s in SETUPS}
    r = res[test][0]
    for s in SETUPS:
        name = f"TabPFN-{s.upper() if s != 'hybrid' else 'Hybrid'}"
        assert np.allclose(r[name][0], m[s][m[s].model == "tabpfn"].rmse, rtol=1e-5)
    assert np.allclose(r["Persistence"][0], m["hybrid"][m["hybrid"].model == "persistence"].rmse, rtol=1e-5)
    assert np.allclose(r["HRRR"][0], m["hrrr"][m["hrrr"].model == "hrrr"].rmse, rtol=1e-5)
print({test: f"n={res[test][2]}, issue days={res[test][1]}" for test, *_ in PANELS})
```

```python
fig = plt.figure(figsize=(12, 9))
gs = fig.add_gridspec(2, 2, hspace=0.3, wspace=0.08)
axes = []
for k, (test, title, _) in enumerate(PANELS):
    ax = fig.add_subplot(gs[k // 2, k % 2], sharex=axes[0] if axes else None, sharey=axes[0] if axes else None)
    axes.append(ax)
    curves, n_days, n = res[test]
    for name, (color, ls) in STYLE.items():
        mid, lo, hi = curves[name]
        x = HRRR_LEAD if name == "HRRR" else LEAD
        ax.fill_between(x, lo, hi, color=color, alpha=0.15, linewidth=0)
        ax.plot(x, mid, color=color, linestyle=ls, linewidth=1.5, label=name)
    ax.set_title(f"{title} (sample size: {n:,})", fontsize=13)
    ax.text(-0.02, 1.03, f"({'abcd'[k]})", transform=ax.transAxes, fontsize=16, ha="right", va="bottom")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.set_xlim(0, 365)
    ax.set_xticks(range(0, 361, 60))
    if k >= 2:
        ax.set_xlabel("Forecast time (min)", fontsize=13)
    else:
        ax.tick_params(labelbottom=False)
    if k % 2 == 0:
        ax.set_ylabel(f"RMSE ({MPS})", fontsize=13)
    else:
        ax.tick_params(labelleft=False)
axes[0].set_ylim(0, None)
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=5, fontsize=12, frameon=False, bbox_to_anchor=(0.5, -0.01))
fig.subplots_adjust(bottom=0.11)

out_dir = paths.figures_dir.resolve().parents[2] / "visualizations" / "rmse_by_gust_threshold"
out_dir.mkdir(parents=True, exist_ok=True)
fig.savefig(out_dir / "fig_rmse_by_gust_threshold.png", dpi=200, bbox_inches="tight")
fig.savefig(out_dir / "fig_rmse_by_gust_threshold.pdf", bbox_inches="tight")
print(out_dir)
```

### RMSE at T+60, T+180 and T+360 min (m/s; 95% day-bootstrap interval)

```python
rows = []
for test, title, _ in PANELS:
    curves = res[test][0]
    for name in STYLE:
        mid, lo, hi = curves[name]
        lead = HRRR_LEAD if name == "HRRR" else LEAD
        for t in (60, 180, 360):
            j = int(np.flatnonzero(lead == t)[0])
            rows.append({"panel": test, "curve": name, "lead_min": t,
                         "rmse": f"{mid[j]:.2f} [{lo[j]:.2f}, {hi[j]:.2f}]"})
table = pd.DataFrame(rows).pivot_table(index=["panel", "curve"], columns="lead_min", values="rmse", aggfunc="first")
table = table.reindex([p for p, *_ in PANELS], level=0).reindex(list(STYLE), level=1)
table.to_csv(out_dir / "rmse_table.csv")
table
```

### Caption draft

RMSE of 6-hour wind-gust nowcasts against forecast time for persistence, raw HRRR (available every 15 min) and
TabPFN with HRRR, NYSM or both (Hybrid) predictors. (a) The 2023 test set of Figure 1. (b)-(d) Separate 2023 test
sets of 5,000 samples each, drawn from windows whose maximum observed gust over the 6-hour target period exceeds
5, 10 or 14 m s⁻¹, with samples at the same station starting at least 12 h apart; they are not subsets of (a).
Shading shows 95% intervals from 2,000 bootstrap resamples of forecast-issue days; panels (c) and (d) cover 323 and
256 issue days, so their strong-gust samples come from fewer weather events than panel (a) (365 days).
