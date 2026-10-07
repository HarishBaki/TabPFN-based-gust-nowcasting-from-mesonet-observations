"""Seasonal and solar day/night SHAP contrasts at the three 5,000-case anchor leads."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from gustnow.config import load_experiment, load_paths
from gustnow.dataset import dataset_file, load_dataset
from gustnow.features import feature_category
from gustnow.shap_sensitivity import sha256_file, temporal_strata, write_json_atomic


STEPS = (11, 35, 71)
LEADS = (60, 180, 360)
CATEGORIES = ("NYSM", "HRRR", "temporal", "geographic")
SEASONS = ("DJF", "MAM", "JJA", "SON")
DAY_NIGHT = ("day", "night")
TOP_K = 5
N_BOOTSTRAP = 2000
BOOTSTRAP_SEED = 20261007
TIME_ZONE = "America/New_York"


def solar_elevation(timestamp_utc: pd.DatetimeIndex, latitude, longitude) -> np.ndarray:
    """Approximate solar elevation in degrees using NOAA's fractional-year equations."""
    latitude = np.asarray(latitude, dtype=float)
    longitude = np.asarray(longitude, dtype=float)
    if len(timestamp_utc) != len(latitude) or latitude.shape != longitude.shape:
        raise ValueError("timestamps, latitude and longitude must have aligned one-dimensional shapes")
    day = np.asarray(timestamp_utc.dayofyear, dtype=float)
    hour = (np.asarray(timestamp_utc.hour, dtype=float)
            + np.asarray(timestamp_utc.minute, dtype=float) / 60
            + np.asarray(timestamp_utc.second, dtype=float) / 3600)
    gamma = 2 * np.pi / 365 * (day - 1 + (hour - 12) / 24)
    equation_of_time = 229.18 * (
        0.000075 + 0.001868 * np.cos(gamma) - 0.032077 * np.sin(gamma)
        - 0.014615 * np.cos(2 * gamma) - 0.040849 * np.sin(2 * gamma)
    )
    declination = (
        0.006918 - 0.399912 * np.cos(gamma) + 0.070257 * np.sin(gamma)
        - 0.006758 * np.cos(2 * gamma) + 0.000907 * np.sin(2 * gamma)
        - 0.002697 * np.cos(3 * gamma) + 0.00148 * np.sin(3 * gamma)
    )
    true_solar_minutes = np.mod(hour * 60 + equation_of_time + 4 * longitude, 1440)
    hour_angle = np.deg2rad(true_solar_minutes / 4 - 180)
    latitude_rad = np.deg2rad(latitude)
    cosine_zenith = (np.sin(latitude_rad) * np.sin(declination)
                      + np.cos(latitude_rad) * np.cos(declination) * np.cos(hour_angle))
    return 90 - np.rad2deg(np.arccos(np.clip(cosine_zenith, -1, 1)))


def initialization_metadata(x_static: np.ndarray, cfg: dict) -> pd.DataFrame:
    """Recover initialization timestamps and approved G3 labels from saved static features."""
    day_utc, hour_utc, _, _ = temporal_strata(x_static)
    recovered = np.column_stack([
        np.cos(day_utc / 365 * 2 * np.pi), np.sin(day_utc / 365 * 2 * np.pi),
        np.cos(hour_utc / 24 * 2 * np.pi), np.sin(hour_utc / 24 * 2 * np.pi),
    ])
    if not np.allclose(x_static[:, 2:6], recovered, atol=1e-5):
        raise ValueError("saved cyclic features do not round-trip to recovered 2023 day/hour labels")
    timestamp_utc = (pd.Timestamp("2023-01-01", tz="UTC")
                     + pd.to_timedelta(day_utc - 1, unit="D")
                     + pd.to_timedelta(hour_utc, unit="h"))
    timestamp_local = timestamp_utc.tz_convert(TIME_ZONE)
    month = np.asarray(timestamp_local.month)
    season_index = np.select(
        (np.isin(month, (3, 4, 5)), np.isin(month, (6, 7, 8)), np.isin(month, (9, 10, 11))),
        (1, 2, 3), default=0,
    )
    longitude = np.asarray(x_static[:, 0], dtype=float) + cfg["ref_lon"]
    latitude = np.asarray(x_static[:, 1], dtype=float) + cfg["ref_lat"]
    elevation = solar_elevation(timestamp_utc, latitude, longitude)
    return pd.DataFrame({
        "timestamp_utc": timestamp_utc,
        "timestamp_local": timestamp_local,
        "local_date": np.asarray(timestamp_local.date, dtype=str),
        "season": np.asarray(SEASONS)[season_index],
        "solar_elevation_deg": elevation,
        "day_night": np.where(elevation >= 0, "day", "night"),
        "latitude": latitude,
        "longitude": longitude,
    })


def fixed_top_features(abs_values: np.ndarray, categories: np.ndarray, top_k: int = TOP_K):
    """Feature indices fixed from all cases, ordered by decreasing all-case importance."""
    importance = np.asarray(abs_values).mean(axis=0)
    selected = {}
    for category in CATEGORIES:
        members = np.flatnonzero(categories == category)
        if len(members) == 0:
            raise ValueError(f"category {category!r} has no features")
        order = np.argsort(importance[members], kind="stable")[-min(top_k, len(members)):][::-1]
        selected[category] = members[order]
    return selected


def stratified_cluster_weights(local_date, season, n_replicates=N_BOOTSTRAP,
                               seed=BOOTSTRAP_SEED):
    """Bootstrap local calendar dates within seasons; return dates, inverse map and weights."""
    local_date, season = np.asarray(local_date), np.asarray(season)
    dates, inverse = np.unique(local_date, return_inverse=True)
    date_season = np.empty(len(dates), dtype="U3")
    for date_id in range(len(dates)):
        labels = np.unique(season[inverse == date_id])
        if len(labels) != 1:
            raise ValueError(f"date {dates[date_id]} belongs to multiple seasons: {labels}")
        date_season[date_id] = labels[0]
    rng = np.random.default_rng(seed)
    weights = np.zeros((n_replicates, len(dates)), dtype="int16")
    for label in SEASONS:
        members = np.flatnonzero(date_season == label)
        if len(members) == 0:
            raise ValueError(f"season {label} has no calendar-date clusters")
        weights[:, members] = rng.multinomial(
            len(members), np.full(len(members), 1 / len(members)), size=n_replicates
        )
    return dates, inverse, date_season, weights


def aggregate_by_date(case_scores: np.ndarray, date_inverse: np.ndarray, mask=None):
    """Counts and category-score sums for each calendar-date cluster."""
    case_scores = np.asarray(case_scores, dtype=float)
    date_inverse = np.asarray(date_inverse)
    if mask is None:
        mask = np.ones(len(case_scores), dtype=bool)
    else:
        mask = np.asarray(mask, dtype=bool)
    n_dates = int(date_inverse.max()) + 1
    counts = np.bincount(date_inverse[mask], minlength=n_dates).astype(float)
    sums = np.zeros((n_dates, case_scores.shape[1]), dtype=float)
    np.add.at(sums, date_inverse[mask], case_scores[mask])
    return counts, sums


def bootstrap_means(weights: np.ndarray, counts: np.ndarray, sums: np.ndarray) -> np.ndarray:
    denominator = weights @ counts
    if np.any(denominator == 0):
        raise ValueError("a bootstrap replicate contains an empty subgroup")
    return (weights @ sums) / denominator[:, None]


def summarize_lead(abs_values, categories, names, metadata, date_inverse, weights, step):
    selected = fixed_top_features(abs_values, categories)
    case_scores = np.column_stack([abs_values[:, selected[category]].mean(axis=1)
                                   for category in CATEGORIES])
    overall_counts, overall_sums = aggregate_by_date(case_scores, date_inverse)
    overall = case_scores.mean(axis=0)
    overall_bootstrap = bootstrap_means(weights, overall_counts, overall_sums)
    rows = []
    group_sets = (("season", "season", SEASONS), ("day_night", "day_night", DAY_NIGHT))
    for summary_type, column, groups in group_sets:
        labels = metadata[column].to_numpy()
        for group in groups:
            mask = labels == group
            counts, sums = aggregate_by_date(case_scores, date_inverse, mask)
            subgroup = case_scores[mask].mean(axis=0)
            subgroup_bootstrap = bootstrap_means(weights, counts, sums)
            departure = 100 * (subgroup - overall) / overall
            departure_bootstrap = 100 * (subgroup_bootstrap - overall_bootstrap) / overall_bootstrap
            for category_i, category in enumerate(CATEGORIES):
                abs_lower, abs_upper = np.quantile(subgroup_bootstrap[:, category_i], (0.025, 0.975))
                dep_lower, dep_upper = np.quantile(departure_bootstrap[:, category_i], (0.025, 0.975))
                rows.append({
                    "step": step,
                    "lead_min": (step + 1) * 5,
                    "summary_type": summary_type,
                    "group": group,
                    "category": category,
                    "sample_count": int(mask.sum()),
                    "date_count": int(np.count_nonzero(counts)),
                    "importance": subgroup[category_i],
                    "importance_lower_2.5": abs_lower,
                    "importance_upper_97.5": abs_upper,
                    "overall_importance": overall[category_i],
                    "departure_percent": departure[category_i],
                    "departure_lower_2.5": dep_lower,
                    "departure_upper_97.5": dep_upper,
                    "top_features": "|".join(str(names[i]) for i in selected[category]),
                    "n_bootstrap": len(weights),
                    "bootstrap_seed": BOOTSTRAP_SEED,
                })
    return rows, selected


def validate_and_load(root: Path, manifest: dict):
    expected_index = np.asarray(manifest["sample_index"], dtype="int64")
    records, names = {}, None
    for step in STEPS:
        path = root / f"step_{step:02d}" / "merged.npz"
        with np.load(path, allow_pickle=False) as data:
            if data["values"].shape != (5000, manifest["n_features"]):
                raise ValueError(f"{path}: unexpected SHAP shape {data['values'].shape}")
            if not np.array_equal(data["sample_index"], expected_index):
                raise ValueError(f"{path}: sample indices differ from the manifest")
            if int(data["step"]) != step or int(data["lead_min"]) != (step + 1) * 5:
                raise ValueError(f"{path}: incorrect lead metadata")
            if int(data["budget"]) != manifest["budget"] or int(data["seed"]) != manifest["seed"]:
                raise ValueError(f"{path}: budget or seed differs from the manifest")
            if not np.isfinite(data["values"]).all():
                raise ValueError(f"{path}: non-finite SHAP values")
            current_names = data["feature_names"].copy()
            if names is None:
                names = current_names
            elif not np.array_equal(names, current_names):
                raise ValueError(f"{path}: feature names differ between leads")
            records[step] = np.abs(data["values"].astype("float32", copy=False))
    return records, names


def write_csv_atomic(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    frame.to_csv(temporary, index=False)
    os.replace(temporary, path)


def main():
    paths, cfg = load_paths(), load_experiment()
    source_root = paths.results_dir / "shap_sample_sensitivity"
    output_root = paths.results_dir / "shap_temporal_subgroups"
    source_manifest = json.loads((source_root / "manifest.json").read_text())
    if source_manifest["steps"] != list(STEPS) or source_manifest["n_samples"] != 5000:
        raise ValueError("the source manifest is not the frozen three-lead, 5,000-case experiment")
    records, names = validate_and_load(source_root, source_manifest)
    categories = np.asarray([feature_category(name) for name in names])
    if set(categories) != set(CATEGORIES):
        raise ValueError(f"unexpected predictor categories: {sorted(set(categories))}")

    test_path = dataset_file(paths.derived_dir, "test_2023")
    test = load_dataset(test_path)
    if len(test["x_static"]) != 5000:
        raise ValueError("test_2023 does not contain 5,000 cases")
    metadata = initialization_metadata(test["x_static"], cfg)
    dates, date_inverse, date_season, weights = stratified_cluster_weights(
        metadata["local_date"], metadata["season"]
    )

    rows, top_features = [], {}
    for step in STEPS:
        lead_rows, selected = summarize_lead(
            records[step], categories, names, metadata, date_inverse, weights, step
        )
        rows.extend(lead_rows)
        top_features[str((step + 1) * 5)] = {
            category: [str(names[i]) for i in selected[category]] for category in CATEGORIES
        }
    summary = pd.DataFrame(rows)
    expected_rows = len(STEPS) * (len(SEASONS) + len(DAY_NIGHT)) * len(CATEGORIES)
    if len(summary) != expected_rows or not np.isfinite(summary.select_dtypes("number")).all().all():
        raise ValueError("subgroup summary is incomplete or contains non-finite values")

    output_manifest = {
        "schema_version": 1,
        "source": "three 5,000-case SHAP anchor records",
        "steps": list(STEPS),
        "lead_minutes": list(LEADS),
        "n_samples": 5000,
        "categories": list(CATEGORIES),
        "top_k": TOP_K,
        "top_feature_policy": (
            "up to five selected once per lead/category from all 5,000 cases and frozen across "
            "subgroups; all available features are used when a category has fewer than five"
        ),
        "season_definition": "DJF/MAM/JJA/SON from America/New_York forecast-initialization date",
        "day_night_definition": "target-station solar elevation at initialization; day >= 0 degrees, night < 0 degrees",
        "time_zone": TIME_ZONE,
        "time_reference": "forecast initialization (last observed step; model temporal-feature reference)",
        "bootstrap": {
            "method": "season-stratified local-calendar-day cluster bootstrap",
            "n_replicates": N_BOOTSTRAP,
            "seed": BOOTSTRAP_SEED,
            "interval": "percentile 95%",
            "n_unique_dates": len(dates),
            "dates_by_season": {label: int(np.sum(date_season == label)) for label in SEASONS},
        },
        "source_sha256": {
            "test_2023": sha256_file(test_path),
            **{f"step_{step:02d}": sha256_file(source_root / f"step_{step:02d}" / "merged.npz")
               for step in STEPS},
        },
        "top_features": top_features,
    }
    write_csv_atomic(summary, output_root / "summary.csv")
    write_json_atomic(output_root / "manifest.json", output_manifest)
    print(summary.to_string(index=False))
    print(f"wrote {len(summary)} rows -> {output_root / 'summary.csv'}")


if __name__ == "__main__":
    main()
