import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


SCRIPT = Path(__file__).parents[1] / "scripts" / "11_analyze_shap_temporal_subgroups.py"
SPEC = importlib.util.spec_from_file_location("shap_temporal_subgroups", SCRIPT)
ANALYSIS = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(ANALYSIS)


def test_solar_elevation_distinguishes_day_and_night():
    timestamps = pd.DatetimeIndex(["2023-06-21 17:00Z", "2023-06-21 05:00Z"])
    elevation = ANALYSIS.solar_elevation(timestamps, [42.8, 42.8], [-75.4, -75.4])
    assert elevation[0] > 60
    assert elevation[1] < -20


def test_initialization_metadata_uses_local_date_and_solar_day_night():
    timestamps = pd.DatetimeIndex(["2023-01-01 02:00Z", "2023-06-21 17:00Z"])
    day = np.asarray(timestamps.dayofyear)
    hour = np.asarray(timestamps.hour)
    x_static = np.column_stack([
        np.zeros(2), np.zeros(2),
        np.cos(day / 365 * 2 * np.pi), np.sin(day / 365 * 2 * np.pi),
        np.cos(hour / 24 * 2 * np.pi), np.sin(hour / 24 * 2 * np.pi),
    ])
    metadata = ANALYSIS.initialization_metadata(
        x_static, {"ref_lon": -75.4, "ref_lat": 42.8}
    )
    assert metadata.local_date.tolist() == ["2022-12-31", "2023-06-21"]
    assert metadata.season.tolist() == ["DJF", "JJA"]
    assert metadata.day_night.tolist() == ["night", "day"]

    corrupted = x_static.copy()
    corrupted[0, 2] += 0.1
    with pytest.raises(ValueError, match="round-trip"):
        ANALYSIS.initialization_metadata(corrupted, {"ref_lon": -75.4, "ref_lat": 42.8})


def test_fixed_top_features_are_selected_from_all_cases():
    values = np.array([
        [1, 2, 3, 4, 5, 6, 7, 8],
        [1, 2, 3, 4, 5, 6, 7, 8],
    ], dtype=float)
    categories = np.array(["NYSM", "NYSM", "HRRR", "HRRR",
                           "temporal", "temporal", "geographic", "geographic"])
    selected = ANALYSIS.fixed_top_features(values, categories, top_k=1)
    assert {category: index.tolist() for category, index in selected.items()} == {
        "NYSM": [1], "HRRR": [3], "temporal": [5], "geographic": [7]
    }
    all_available = ANALYSIS.fixed_top_features(values, categories, top_k=5)
    assert all(len(index) == 2 for index in all_available.values())


def test_cluster_bootstrap_is_deterministic_and_stratified():
    dates = np.array(["2023-01-01", "2023-01-01", "2023-01-02", "2023-01-02",
                      "2023-04-01", "2023-04-02", "2023-07-01", "2023-07-02",
                      "2023-10-01", "2023-10-02"])
    season = np.array(["DJF", "DJF", "DJF", "DJF", "MAM", "MAM",
                       "JJA", "JJA", "SON", "SON"])
    first = ANALYSIS.stratified_cluster_weights(dates, season, n_replicates=20, seed=9)
    second = ANALYSIS.stratified_cluster_weights(dates, season, n_replicates=20, seed=9)
    unique_dates, inverse, date_season, weights = first
    np.testing.assert_array_equal(weights, second[3])
    np.testing.assert_array_equal(unique_dates[inverse], dates)
    for label in ANALYSIS.SEASONS:
        members = date_season == label
        np.testing.assert_array_equal(weights[:, members].sum(axis=1), np.full(20, members.sum()))


def test_aggregate_and_bootstrap_means_preserve_constant_scores():
    scores = np.tile(np.array([1.0, 2.0, 3.0, 4.0]), (6, 1))
    inverse = np.array([0, 0, 1, 1, 2, 2])
    counts, sums = ANALYSIS.aggregate_by_date(scores, inverse)
    weights = np.array([[1, 1, 1], [0, 2, 1]], dtype=int)
    means = ANALYSIS.bootstrap_means(weights, counts, sums)
    np.testing.assert_allclose(means, np.tile([1, 2, 3, 4], (2, 1)))
