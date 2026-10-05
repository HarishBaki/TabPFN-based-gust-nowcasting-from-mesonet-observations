import numpy as np
import pytest

from gustnow.shap_sensitivity import (
    atomic_savez,
    stratified_sample_indices,
    temporal_strata,
    validate_sensitivity_file,
)


def static_from_day_hour(days, hours):
    days, hours = np.asarray(days), np.asarray(hours)
    return np.column_stack([
        np.zeros(len(days)), np.zeros(len(days)),
        np.cos(days / 365 * 2 * np.pi), np.sin(days / 365 * 2 * np.pi),
        np.cos(hours / 24 * 2 * np.pi), np.sin(hours / 24 * 2 * np.pi),
    ])


def test_temporal_strata_and_balanced_selection():
    days = np.repeat([15, 100, 200, 280], 40)
    hours = np.tile(np.repeat([0, 6, 12, 18], 10), 4)
    x_static = static_from_day_hour(days, hours)
    recovered_day, recovered_hour, season, utc_bin = temporal_strata(x_static)
    np.testing.assert_array_equal(recovered_day, days)
    np.testing.assert_array_equal(recovered_hour, hours)
    assert set(season) == {"DJF", "MAM", "JJA", "SON"}
    assert set(utc_bin) == {"UTC00_05", "UTC06_11", "UTC12_17", "UTC18_23"}

    index, labels = stratified_sample_indices(x_static, 50, seed=7)
    repeat_index, repeat_labels = stratified_sample_indices(x_static, 50, seed=7)
    np.testing.assert_array_equal(index, repeat_index)
    np.testing.assert_array_equal(labels, repeat_labels)
    counts = np.unique(labels, return_counts=True)[1]
    assert counts.max() - counts.min() <= 1


def test_atomic_archive_and_restart_validation(tmp_path):
    path = tmp_path / "step.npz"
    sample_index = np.array([2, 7, 9])
    values = np.arange(12, dtype="float32").reshape(3, 4)
    baseline = np.ones(3, dtype="float32")
    prediction = baseline + values.sum(axis=1)
    atomic_savez(
        path, values=values, baseline=baseline, prediction=prediction,
        efficiency_residual=np.zeros(3, dtype="float32"), sample_index=sample_index,
        feature_names=np.array(["a", "b", "c", "d"]), stratum=np.array(["x", "y", "z"]),
        step=11, lead_min=60, budget=512, seed=0,
    )
    validate_sensitivity_file(path, n_samples=3, n_features=4, step=11, budget=512, seed=0,
                              sample_index=sample_index)
    with pytest.raises(ValueError, match="budget"):
        validate_sensitivity_file(path, n_samples=3, n_features=4, step=11, budget=1024, seed=0,
                                  sample_index=sample_index)
