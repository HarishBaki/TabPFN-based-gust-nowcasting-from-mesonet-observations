import numpy as np
import pytest

from gustnow.shap_sensitivity import (
    grouped_top_importance,
    nested_proportional_indices,
    top_feature_indices,
)


def test_nested_proportional_indices_are_deterministic_and_nested():
    labels = np.repeat(np.array(["a", "b", "c", "d"]), [10, 20, 30, 40])
    sizes = [4, 20, 60]
    chains = nested_proportional_indices(labels, sizes, n_replicates=5, seed=13)
    repeated = nested_proportional_indices(labels, sizes, n_replicates=5, seed=13)

    for size in sizes:
        assert chains[size].shape == (5, size)
        np.testing.assert_array_equal(chains[size], repeated[size])
        assert all(len(np.unique(row)) == size for row in chains[size])
    for replicate in range(5):
        assert set(chains[4][replicate]) <= set(chains[20][replicate])
        assert set(chains[20][replicate]) <= set(chains[60][replicate])
        assert set(labels[chains[4][replicate]]) == {"a", "b", "c", "d"}
        np.testing.assert_array_equal(
            np.unique(labels[chains[20][replicate]], return_counts=True)[1],
            np.array([2, 4, 6, 8]),
        )


def test_nested_proportional_indices_reject_invalid_design():
    labels = np.repeat(["a", "b"], 5)
    with pytest.raises(ValueError, match="one case per stratum"):
        nested_proportional_indices(labels, [1, 5])
    with pytest.raises(ValueError, match="unique and increasing"):
        nested_proportional_indices(labels, [5, 3])


def test_feature_and_group_importance_helpers():
    importance = np.arange(12, dtype=float)
    categories = np.repeat(["a", "b"], 6)
    np.testing.assert_array_equal(top_feature_indices(importance, 3), [11, 10, 9])
    grouped = grouped_top_importance(importance, categories, top_k=2)
    assert grouped == {"a": 4.5, "b": 10.5}
    assert grouped_top_importance(np.array([1.0, 3.0]), np.array(["small", "small"]), top_k=5) == {
        "small": 2.0,
    }
