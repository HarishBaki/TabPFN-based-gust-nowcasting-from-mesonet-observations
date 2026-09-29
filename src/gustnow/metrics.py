"""Verification metrics per lead time, and the persistence and raw-HRRR baselines."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error

# HRRR outputs every 15 min: observation step 2 (T+15 min) matches HRRR index 1,
# step 5 matches index 2, ... ; HRRR index 0 is the analysis at forecast time.
HRRR_OBS_STEPS = list(range(2, 72, 3))


def hrrr_target_series(hrrr):
    """Target-station HRRR gust (N, 25) from the sample HRRR array (N, 25, n_neighbors + 2)."""
    return hrrr[:, :, 0]


def per_step_errors(y_true, y_pred):
    """MSE and MAE per column."""
    mse = np.array([mean_squared_error(y_true[:, j], y_pred[:, j]) for j in range(y_true.shape[1])])
    mae = np.array([mean_absolute_error(y_true[:, j], y_pred[:, j]) for j in range(y_true.shape[1])])
    return mse, mae


def metrics_table(y, pred_mean, persistence, hrrr_target, steps) -> pd.DataFrame:
    """Long table: model, lead_min, mse, rmse, mae for the TabPFN model and both baselines.

    `hrrr_target` is the target-station HRRR gust series (N, 25); see `hrrr_target_series`.
    Pass None to leave out the HRRR baseline.
    """
    rows = []

    def add(model, lead_min, mse, mae):
        rows.append(pd.DataFrame({"model": model, "lead_min": lead_min, "mse": mse, "rmse": np.sqrt(mse), "mae": mae}))

    lead = (np.asarray(steps) + 1) * 5
    add("tabpfn", lead, *per_step_errors(y[:, steps], pred_mean))
    add("persistence", lead, *per_step_errors(y[:, steps], np.repeat(persistence[:, None], len(steps), axis=1)))
    if hrrr_target is not None:
        add("hrrr", (np.asarray(HRRR_OBS_STEPS) + 1) * 5, *per_step_errors(y[:, HRRR_OBS_STEPS], hrrr_target[:, 1:]))
    return pd.concat(rows, ignore_index=True)


EARTH_RADIUS_KM = 6371.0


def station_distance_km(lat, lon):
    """Great-circle distance matrix (km) between stations."""
    lat, lon = np.radians(np.asarray(lat, float)), np.radians(np.asarray(lon, float))
    dlat = lat[:, None] - lat[None, :]
    dlon = lon[:, None] - lon[None, :]
    a = np.sin(dlat / 2) ** 2 + np.cos(lat[:, None]) * np.cos(lat[None, :]) * np.sin(dlon / 2) ** 2
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def kantorovich_distance(pred, obs, distance_km):
    """First-order Kantorovich (earth mover's) distance, in km, between two gust fields.

    Both fields (one value per station) are normalised to unit total mass, so the
    distance measures how far gust "mass" must move between stations and is
    insensitive to the overall magnitude (see `log_mean_bias` for that).
    """
    import ot

    a = np.clip(np.asarray(pred, float), 0, None)
    b = np.clip(np.asarray(obs, float), 0, None)
    return float(ot.emd2(a / a.sum(), b / b.sum(), distance_km))


def log_mean_bias(pred, obs):
    """log(mean prediction / mean observation): > 0 over-, < 0 under-prediction."""
    return float(np.log(np.mean(pred) / np.mean(obs)))
