"""Per-sample feature construction and the flattened TabPFN design matrix."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .io_nysm import EPOCH

# Experiment names as used in result files and the paper.
CASES = {
    "hybrid": "BCnowcasting",    # NYSM observations + HRRR forecasts
    "nysm": "NYSMnowcasting",    # NYSM observations only
    "hrrr": "HRRRBC",            # HRRR forecasts only (bias correction)
}


def cyclic_time(time_s):
    """cos/sin of day-of-year and hour-of-day for epoch-second times.

    The year length is taken from the first timestamp (leap if year % 4 == 0).
    """
    stamps = pd.to_datetime(EPOCH + time_s.astype("timedelta64[s]"))
    doy = np.asarray(stamps.dayofyear)
    hour = np.asarray(stamps.hour)
    days_in_year = 366 if stamps[0].year % 4 == 0 else 365
    return (np.cos(doy / days_in_year * 2 * np.pi), np.sin(doy / days_in_year * 2 * np.pi),
            np.cos(hour / 24 * 2 * np.pi), np.sin(hour / 24 * 2 * np.pi))


def assemble_sample(wdir, gust, time_s, lon, lat, lookback_len, ref_lon, ref_lat):
    """Turn one [lookback + horizon] window into model inputs and target.

    Row 0 of `wdir`/`gust` is the target station, the rest its selected neighbours;
    `lon`/`lat` are the target's coordinates.
    Returns (x_features[lookback, n_sites + 2], x_static[6], y[horizon]), or None if
    any input or target value is missing.
    """
    rad = wdir / 360 * 2 * np.pi
    wdir_cos, wdir_sin = np.cos(rad), np.sin(rad)
    cos_day, sin_day, cos_hr, sin_hr = cyclic_time(time_s)
    L = lookback_len

    x_features = np.transpose(np.ma.vstack([gust[:, :L], wdir_cos[0, :L], wdir_sin[0, :L]]))
    # static features are taken at the last observed step ("now")
    x_static = np.hstack([lon - ref_lon, lat - ref_lat,
                          cos_day[L - 1], sin_day[L - 1], cos_hr[L - 1], sin_hr[L - 1]])
    y = gust[0, L:]
    if np.all(~x_features.mask) and np.all(~y.mask):
        return x_features, x_static, y
    return None


def compress_lookback(x, n_hours: int = 6, steps_per_hour: int = 12):
    """(N, T, F) -> (N, n_hours + steps_per_hour, F): hourly maxima of the first
    n_hours, then the last hour at full 5-min resolution."""
    n = n_hours * steps_per_hour
    hourly = x[:, :n, :].reshape(x.shape[0], n_hours, steps_per_hour, x.shape[2]).max(axis=2)
    return np.column_stack([hourly, x[:, x.shape[1] - steps_per_hour:, :]])


def flatten_feature_major(x):
    """(N, T, F) -> (N, F*T), grouping each feature's time steps together."""
    return x.transpose(0, 2, 1).reshape(x.shape[0], x.shape[1] * x.shape[2])


def build_design_matrix(x_features, x_static, hrrr, case: str):
    """Flattened float32 TabPFN inputs for one experiment, plus the compressed NYSM block
    (whose last step, feature 0, is the persistence forecast)."""
    compressed = compress_lookback(x_features)
    nysm = flatten_feature_major(compressed)
    hrrr_flat = flatten_feature_major(hrrr)
    static = x_static.astype("float32")
    if case == "hybrid":
        parts = [nysm, hrrr_flat, static]
    elif case == "nysm":
        parts = [nysm, static]
    elif case == "hrrr":
        parts = [hrrr_flat, static]
    else:
        raise ValueError(f"Unknown case {case!r}; expected one of {list(CASES)}")
    return np.concatenate(parts, axis=1).astype("float32"), compressed


def persistence(compressed):
    """Last observed target gust, used as the forecast at every lead time."""
    return compressed[:, -1, 0]


def lead_minutes(steps, step_minutes: int = 5):
    return (np.asarray(steps) + 1) * step_minutes


STATIC_NAMES = ["geo-lon", "geo-lat", "time-cos_doy", "time-sin_doy", "time-cos_hour", "time-sin_hour"]


def _nysm_names(n_sites: int, n_hours: int = 6, steps_per_hour: int = 12):
    # time slots of the compressed lookback: hourly maxima, then the last hour every 5 min
    slots = [f"max{h}h" for h in range(n_hours, 0, -1)] + [f"t-{5 * k}min" for k in range(steps_per_hour - 1, -1, -1)]
    variables = [f"site{k}-gust" for k in range(n_sites)] + ["site0-wdir_cos", "site0-wdir_sin"]
    return [f"NYSM-{v}-{s}" for v in variables for s in slots]


def _hrrr_names(n_neighbors: int, n_steps: int = 25):
    slots = [f"+{15 * k}min" for k in range(n_steps)]
    variables = [f"site{k}-gust" for k in range(n_neighbors)] + ["site0-wdir_cos", "site0-wdir_sin"]
    return [f"hrrr-{v}-{s}" for v in variables for s in slots]


def feature_names(case: str, n_sites: int = 21, n_hrrr_neighbors: int = 11) -> list[str]:
    """Column names of `build_design_matrix(..., case)`, in order."""
    parts = {"nysm": _nysm_names(n_sites), "hrrr": _hrrr_names(n_hrrr_neighbors), "static": STATIC_NAMES}
    order = {"hybrid": ["nysm", "hrrr", "static"], "nysm": ["nysm", "static"], "hrrr": ["hrrr", "static"]}[case]
    return [name for part in order for name in parts[part]]


def feature_category(name: str) -> str:
    """Predictor type used to group SHAP values: NYSM, HRRR, temporal or geographic."""
    prefix = name.split("-")[0]
    return {"NYSM": "NYSM", "hrrr": "HRRR", "time": "temporal", "geo": "geographic"}[prefix]
