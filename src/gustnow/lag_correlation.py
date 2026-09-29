"""Maximum absolute lagged cross-correlation between station time series."""

from __future__ import annotations

import numpy as np


def _standardize(arr):
    mu = np.nanmean(arr, axis=0)
    sigma = np.nanstd(arr, axis=0)
    sigma[sigma == 0] = 1
    return np.nan_to_num((arr - mu) / sigma)


def _filled(arr):
    return arr.filled(np.nan) if hasattr(arr, "filled") else arr


def cross_lag_matrix(var1, var2, min_lag: int = 0, max_lag: int = 15) -> np.ndarray:
    """max over lags k in [min_lag, max_lag] of |corr(var1[t-k, i], var2[t, j])|.

    var1, var2: arrays of shape (T, N). Entry [i, j] is for site i of var1 leading site j of var2.
    """
    var1, var2 = _filled(var1), _filled(var2)
    T, N = var1.shape
    v1, v2 = _standardize(var1), _standardize(var2)

    result = np.zeros((N, N))
    for k in range(min_lag, max_lag + 1):
        if k == 0:
            corr_k = (v1.T @ v2) / T
        else:
            corr_k = (v1[:-k, :].T @ v2[k:, :]) / (T - k)
        result = np.maximum(result, np.abs(corr_k))
    return result


def cross_lag_matrix_threshold(var1, var2, min_lag: int = 0, max_lag: int = 15, threshold: float = 0) -> np.ndarray:
    """Like `cross_lag_matrix`, but only times where var2 >= threshold contribute.

    Each lag's correlation is normalised by the number of var2 values at or above
    the threshold (at least 1), not by T.
    """
    var1, var2 = _filled(var1), _filled(var2)
    T, N = var1.shape
    v1, v2 = _standardize(var1), _standardize(var2)

    v2_strong = v2.copy()
    v2_strong[var2 < threshold] = 0
    strong = (var2 >= threshold).astype(float)

    result = np.zeros((N, N))
    for k in range(min_lag, max_lag + 1):
        if k == 0:
            num = v1.T @ v2_strong
            counts = np.sum(strong, axis=0)
        else:
            num = v1[:-k, :].T @ v2_strong[k:, :]
            counts = np.sum(strong[k:, :], axis=0)
        result = np.maximum(result, np.abs(num / np.maximum(counts, 1)))
    return result
