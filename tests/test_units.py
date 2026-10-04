"""New code vs. the legacy notebook code on synthetic inputs (no data needed)."""

import datetime
import pickle
import textwrap

import numpy as np
import pytest

from gustnow.dataset import lag_correlation_file, load_cross_lag
from gustnow.features import build_design_matrix, compress_lookback, flatten_feature_major
from gustnow.lag_correlation import cross_lag_matrix, cross_lag_matrix_threshold
from gustnow.neighbors import select_correlated_sites
from gustnow.sampling import window_within_period

from legacy_code import LAG_NOTEBOOK, MAIN_NOTEBOOK, cell_containing, load_functions

rng = np.random.default_rng(0)


@pytest.fixture(scope="module")
def legacy_lag():
    return load_functions(LAG_NOTEBOOK)


def test_complete_sample_window_must_remain_in_period():
    start = datetime.datetime(2021, 1, 1, 0, 0)
    end = datetime.datetime(2022, 12, 31, 23, 0)
    assert window_within_period(
        datetime.datetime(2022, 12, 31, 11, 5),
        datetime.datetime(2022, 12, 31, 23, 5),
        start,
        end,
    )
    assert not window_within_period(
        datetime.datetime(2022, 12, 31, 12, 5),
        datetime.datetime(2023, 1, 1, 0, 5),
        start,
        end,
    )


def test_stale_lag_configuration_is_rejected(tmp_path):
    path = lag_correlation_file(tmp_path)
    with open(path, "wb") as f:
        pickle.dump({"years": [2017, 2018, 2019, 2020, 2021, 2022]}, f)
    expected = {
        "years": [2021, 2022],
        "threshold": 0,
        "windows": {"0_1h": [0, 12], "1_2h": [12, 24], "2_4h": [24, 48], "4_6h": [48, 72]},
    }
    with pytest.raises(RuntimeError, match="rerun scripts/02_lag_correlation.py"):
        load_cross_lag(tmp_path, expected)


def test_lag_correlation_matches_legacy(legacy_lag):
    gust = np.ma.masked_invalid(np.abs(rng.normal(5, 3, size=(600, 12))))
    for lo, hi in [(0, 72), (12, 24), (48, 72)]:
        np.testing.assert_array_equal(
            cross_lag_matrix_threshold(gust, gust, lo, hi, threshold=0),
            legacy_lag["compute_cross_variable_lag_matrix_threshold"](gust, gust, min_lag=lo, max_lag=hi, threshold=0))
    np.testing.assert_array_equal(cross_lag_matrix(gust, gust, 0, 10),
                                  legacy_lag["compute_cross_variable_lag_matrix"](gust, gust, 0, 10))


def test_correlated_site_selection_matches_legacy():
    matrices = [rng.random((40, 40)) for _ in range(4)]
    legacy = cell_containing(MAIN_NOTEBOOK, "def load_NYSM_sample_v3_binned")
    # the selection block as written in the legacy loaders
    start = legacy.rindex("\n", 0, legacy.index("tasks = [")) + 1
    end = legacy.index("# This is the list of station included")
    block = "import numpy as np\n" + textwrap.dedent(legacy[start:end])
    for target in (0, 7, 39):
        ns = {"cross_lag_matrix": matrices, "cross_lag_index": target}
        exec(block, ns)
        np.testing.assert_array_equal(select_correlated_sites(matrices, target), ns["site_included_index"])


def test_design_matrix_matches_legacy_cell():
    n, n_sites = 25, 21
    x = rng.normal(size=(n, 72, n_sites + 2))
    static = rng.normal(size=(n, 6))
    hrrr = rng.normal(size=(n, 25, 13)).astype("float32")

    compressed = np.column_stack([x[:, :6 * 12, :].reshape(n, 6, 12, x.shape[2]).max(axis=2), x[:, x.shape[1] - 12:, :]])
    nysm_flat = compressed.transpose(0, 2, 1).reshape(n, compressed.shape[1] * compressed.shape[2])
    hrrr_flat = hrrr.transpose(0, 2, 1).reshape(n, 25 * 13)
    expected = {
        "hybrid": np.concatenate([nysm_flat, hrrr_flat, static.astype("float32")], axis=1),
        "nysm": np.concatenate([nysm_flat, static.astype("float32")], axis=1),
        "hrrr": np.concatenate([hrrr_flat, static.astype("float32")], axis=1),
    }
    np.testing.assert_array_equal(compress_lookback(x), compressed)
    np.testing.assert_array_equal(flatten_feature_major(compressed), nysm_flat)
    for case, want in expected.items():
        got, _ = build_design_matrix(x, static, hrrr, case)
        np.testing.assert_array_equal(got, want.astype("float32"))
