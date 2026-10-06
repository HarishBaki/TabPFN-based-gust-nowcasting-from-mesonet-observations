"""Analyze nested sample-count convergence from the three complete 5,000-case SHAP records."""

from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from gustnow.config import load_paths
from gustnow.dataset import dataset_file, load_dataset
from gustnow.features import feature_category
from gustnow.shap_sensitivity import (
    atomic_savez,
    grouped_top_importance,
    nested_proportional_indices,
    temporal_strata,
    top_feature_indices,
    write_json_atomic,
)


SAMPLE_SIZES = (96, 192, 480, 960, 1920, 3840)
N_REPLICATES = 100
CHAIN_SEED = 20261006
TOP_K = 5
TOP_N = 10
MAX_CATEGORY_RELATIVE_DIFFERENCE = 0.10
MIN_TOP10_OVERLAP = 8
MIN_PASS_REPLICATES = 95
RANK_STEPS = {11, 71}
CATEGORIES = ("HRRR", "NYSM", "geographic", "temporal")


def category_scores(abs_values: np.ndarray, index: np.ndarray, categories: np.ndarray) -> dict[str, float]:
    importance = abs_values[index].mean(axis=0)
    return grouped_top_importance(importance, categories, top_k=TOP_K)


def ordered_categories(scores: dict[str, float]) -> tuple[str, ...]:
    return tuple(sorted(scores, key=lambda name: (-scores[name], name)))


def validate_and_load(root, manifest):
    expected_index = np.asarray(manifest["sample_index"], dtype="int64")
    records, names = {}, None
    for step in manifest["steps"]:
        path = root / f"step_{step:02d}" / "merged.npz"
        with np.load(path, allow_pickle=False) as data:
            required = {"values", "sample_index", "feature_names", "step", "lead_min", "budget", "seed"}
            missing = required - set(data.files)
            if missing:
                raise ValueError(f"{path} is missing {sorted(missing)}")
            if data["values"].shape != (manifest["n_samples"], manifest["n_features"]):
                raise ValueError(f"{path}: unexpected SHAP shape {data['values'].shape}")
            if not np.isfinite(data["values"]).all():
                raise ValueError(f"{path}: non-finite SHAP values")
            if not np.array_equal(data["sample_index"], expected_index):
                raise ValueError(f"{path}: sample indices differ from the frozen manifest")
            expected = {"step": step, "lead_min": (step + 1) * 5,
                        "budget": manifest["budget"], "seed": manifest["seed"]}
            for key, value in expected.items():
                if int(data[key]) != value:
                    raise ValueError(f"{path}: {key}={int(data[key])}, expected {value}")
            current_names = data["feature_names"].copy()
            if names is None:
                names = current_names
            elif not np.array_equal(names, current_names):
                raise ValueError(f"{path}: feature names differ between leads")
            records[step] = np.abs(data["values"].astype("float32", copy=False))
    return records, names


def temporal_labels(x_static: np.ndarray):
    day, hour_utc, season, _ = temporal_strata(x_static)
    stratum = np.asarray([f"{s}__{h:02d}" for s, h in zip(season, hour_utc)])
    timestamps = (pd.Timestamp("2023-01-01", tz="UTC")
                  + pd.to_timedelta(day - 1, unit="D")
                  + pd.to_timedelta(hour_utc, unit="h"))
    local_hour = np.asarray(timestamps.tz_convert("America/New_York").hour, dtype="int16")
    # Sensitivity-only proxy. G3 still decides fixed-clock versus solar day/night for production.
    day_night = np.where((local_hour >= 6) & (local_hour < 18), "day", "night")
    return day, hour_utc, season, stratum, local_hour, day_night


def main():
    paths = load_paths()
    root = paths.results_dir / "shap_sample_sensitivity"
    manifest = json.loads((root / "manifest.json").read_text())
    records, names = validate_and_load(root, manifest)
    categories = np.asarray([feature_category(name) for name in names])
    if set(categories) != set(CATEGORIES):
        raise ValueError(f"unexpected predictor categories: {sorted(set(categories))}")

    test = load_dataset(dataset_file(paths.derived_dir, "test_2023"))
    day, hour_utc, season, stratum, local_hour, day_night = temporal_labels(test["x_static"])
    if len(np.unique(stratum)) != 96:
        raise ValueError(f"expected 96 season-by-hour strata, found {len(np.unique(stratum))}")
    chains = nested_proportional_indices(stratum, SAMPLE_SIZES, N_REPLICATES, CHAIN_SEED)
    atomic_savez(
        root / "nested_samples.npz",
        **{f"sample_{size:04d}": index for size, index in chains.items()},
        sample_sizes=np.asarray(SAMPLE_SIZES), replicate=np.arange(N_REPLICATES),
        stratum=stratum, day_of_year=day, hour_utc=hour_utc, season=season,
        local_hour=local_hour, day_night=day_night, seed=CHAIN_SEED,
    )

    reference = {}
    for step, values in records.items():
        importance = values.mean(axis=0)
        scores = grouped_top_importance(importance, categories, top_k=TOP_K)
        reference[step] = {
            "category": scores,
            "order": ordered_categories(scores),
            "top": set(top_feature_indices(importance, TOP_N)),
        }

    group_labels = {
        "overall": np.repeat("all", manifest["n_samples"]),
        "season": season,
        "hour_utc": np.asarray([f"{hour:02d}" for hour in hour_utc]),
        "day_night_fixed_local_06_18": day_night,
    }
    group_reference = {}
    for step, values in records.items():
        for summary_type, labels in group_labels.items():
            for group in sorted(np.unique(labels)):
                idx = np.flatnonzero(labels == group)
                scores = category_scores(values, idx, categories)
                for category, score in scores.items():
                    group_reference[(step, summary_type, str(group), category)] = score

    metric_rows = []
    group_estimates: dict[tuple, list[float]] = {}
    for size in SAMPLE_SIZES:
        for replicate, index in enumerate(chains[size]):
            for step, values in records.items():
                importance = values[index].mean(axis=0)
                scores = grouped_top_importance(importance, categories, top_k=TOP_K)
                ref = reference[step]
                differences = {
                    category: abs(scores[category] - ref["category"][category])
                              / max(abs(ref["category"][category]), 1e-12)
                    for category in CATEGORIES
                }
                category_rank_same = ordered_categories(scores) == ref["order"]
                overlap = (len(set(top_feature_indices(importance, TOP_N)) & ref["top"])
                           if step in RANK_STEPS else np.nan)
                category_pass = max(differences.values()) <= MAX_CATEGORY_RELATIVE_DIFFERENCE
                top10_pass = bool(overlap >= MIN_TOP10_OVERLAP) if step in RANK_STEPS else np.nan
                rank_requirement_passes = bool(top10_pass) if step in RANK_STEPS else True
                row = {
                    "sample_count": size, "replicate": replicate, "step": step,
                    "lead_min": (step + 1) * 5,
                    "max_category_relative_difference": max(differences.values()),
                    "category_rank_same": category_rank_same, "top10_overlap": overlap,
                    "category_pass": category_pass, "top10_pass": top10_pass,
                    "joint_pass": category_pass and category_rank_same and rank_requirement_passes,
                }
                for category in CATEGORIES:
                    row[f"{category}_importance"] = scores[category]
                    row[f"{category}_reference"] = ref["category"][category]
                    row[f"{category}_relative_difference"] = differences[category]
                metric_rows.append(row)

                for summary_type, labels in group_labels.items():
                    selected_labels = labels[index]
                    for group in sorted(np.unique(labels)):
                        group_index = index[selected_labels == group]
                        if len(group_index) == 0:
                            continue
                        group_scores = category_scores(values, group_index, categories)
                        for category, score in group_scores.items():
                            key = (size, step, (step + 1) * 5, summary_type, str(group), category)
                            group_estimates.setdefault(key, []).append(score)

    metrics = pd.DataFrame(metric_rows)
    metrics.to_csv(root / "replicate_metrics.csv", index=False)
    summary = metrics.groupby(["sample_count", "step", "lead_min"], as_index=False).agg(
        joint_passes=("joint_pass", "sum"),
        joint_pass_rate=("joint_pass", "mean"),
        category_pass_rate=("category_pass", "mean"),
        category_order_rate=("category_rank_same", "mean"),
        top10_pass_rate=("top10_pass", "mean"),
        median_max_category_relative_difference=("max_category_relative_difference", "median"),
        p95_max_category_relative_difference=("max_category_relative_difference", lambda x: np.quantile(x, 0.95)),
        median_top10_overlap=("top10_overlap", "median"),
        p05_top10_overlap=("top10_overlap", lambda x: np.quantile(x.dropna(), 0.05) if x.notna().any() else np.nan),
    )
    summary["passes"] = summary["joint_passes"] >= MIN_PASS_REPLICATES
    summary.to_csv(root / "convergence_summary.csv", index=False)

    interval_rows = []
    for key, estimates in sorted(group_estimates.items()):
        size, step, lead_min, summary_type, group, category = key
        values = np.asarray(estimates)
        lower, median, upper = np.quantile(values, [0.025, 0.5, 0.975])
        ref = group_reference[(step, summary_type, group, category)]
        interval_rows.append({
            "sample_count": size, "step": step, "lead_min": lead_min,
            "summary_type": summary_type, "group": group, "category": category,
            "n_replicates": len(values), "lower_2.5": lower, "median": median,
            "upper_97.5": upper, "interval_width": upper - lower,
            "reference_importance": ref,
            "relative_interval_width": (upper - lower) / max(abs(ref), 1e-12),
            "interval_method": "empirical percentile across nested stratified replicates",
        })
    intervals = pd.DataFrame(interval_rows)
    intervals.to_csv(root / "group_interval_widths.csv", index=False)

    pass_by_count, pass_by_lead = {}, {}
    for size in SAMPLE_SIZES:
        rows = summary[summary.sample_count == size]
        lead_status = {str(int(row.lead_min)): bool(row.passes) for row in rows.itertuples()}
        pass_by_lead[str(size)] = lead_status
        pass_by_count[str(size)] = all(lead_status.values())
    recommended = next((size for size in SAMPLE_SIZES if pass_by_count[str(size)]), manifest["n_samples"])
    decision = {
        "reference_sample_count": manifest["n_samples"],
        "tested_sample_counts": list(SAMPLE_SIZES),
        "n_replicates": N_REPLICATES,
        "chain_seed": CHAIN_SEED,
        "criteria": {
            "minimum_passing_replicates": MIN_PASS_REPLICATES,
            "maximum_category_relative_difference": MAX_CATEGORY_RELATIVE_DIFFERENCE,
            "minimum_top10_overlap": MIN_TOP10_OVERLAP,
            "category_order_unchanged": True,
            "top10_leads_min": [60, 360],
        },
        "pass_by_sample_count": pass_by_count,
        "pass_by_lead_min": pass_by_lead,
        "recommended_sample_count": int(recommended),
        "fallback_used": bool(recommended == manifest["n_samples"]),
        "day_night_sensitivity_definition": (
            "Provisional fixed-clock day=06:00-17:59 America/New_York; ancillary interval widths only; "
            "G3 remains open for the production definition."
        ),
    }
    write_json_atomic(root / "decision.json", decision)

    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5))
    for lead, rows in summary.groupby("lead_min"):
        axes[0, 0].plot(rows.sample_count, rows.joint_pass_rate, marker="o", label=f"T+{lead}")
        axes[0, 1].plot(rows.sample_count, rows.p95_max_category_relative_difference,
                        marker="o", label=f"T+{lead}")
    axes[0, 0].axhline(0.95, color="0.3", linestyle="--")
    axes[0, 0].set(ylabel="Joint pass fraction", title="Prespecified convergence decision")
    axes[0, 1].axhline(0.10, color="0.3", linestyle="--")
    axes[0, 1].set(ylabel="95th percentile relative error", title="Worst category error")
    rank_rows = summary[summary.lead_min.isin([60, 360])]
    for lead, rows in rank_rows.groupby("lead_min"):
        axes[1, 0].plot(rows.sample_count, rows.p05_top10_overlap, marker="o", label=f"T+{lead}")
    axes[1, 0].axhline(8, color="0.3", linestyle="--")
    axes[1, 0].set(ylabel="5th percentile top-10 overlap", title="Individual-feature stability")
    width_summary = intervals.groupby(["sample_count", "summary_type"])["relative_interval_width"].quantile(0.90)
    for summary_type in group_labels:
        rows = width_summary.xs(summary_type, level="summary_type")
        axes[1, 1].plot(rows.index, rows.values, marker="o", label=summary_type)
    axes[1, 1].set(ylabel="90th percentile relative interval width",
                   title="Grouped-summary sampling uncertainty")
    for ax in axes.flat:
        ax.set_xscale("log")
        ax.set_xlabel("SHAP sample count")
        ax.grid(True, linestyle=":", alpha=0.45)
        ax.legend(fontsize=8)
    fig.tight_layout()
    paths.figures_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(paths.figures_dir / "shap_sample_sensitivity.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    print(summary.to_string(index=False))
    print(json.dumps(decision, indent=2))


if __name__ == "__main__":
    main()
