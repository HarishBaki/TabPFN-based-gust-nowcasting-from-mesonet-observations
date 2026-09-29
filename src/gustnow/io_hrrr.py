"""Readers for HRRR point forecasts at NYSM stations (<STATION>/YYYYMMDD_HH.parquet, 15-min output)."""

from __future__ import annotations

import datetime
from enum import Enum
from pathlib import Path

import numpy as np
import pandas as pd


class HrrrStatus(Enum):
    OK = "ok"
    MISSING_FILES = "missing_files"   # at least one neighbour file does not exist
    INCOMPLETE = "incomplete"         # files exist but some are empty, short, or contain NaNs


def forecast_file(hrrr_dir: Path, station: str, init: datetime.datetime) -> Path:
    return Path(hrrr_dir) / station / f"{init:%Y%m%d_%H}.parquet"


def _deg_to_cos_sin(deg):
    rad = deg / 360 * 2 * np.pi
    return np.cos(rad), np.sin(rad)


def read_hrrr_neighbors(hrrr_dir: Path, neighbors, init: datetime.datetime, n_steps: int = 25):
    """HRRR gust at every neighbour plus wind direction at the first (target) station.

    Returns (array[n_steps, n_neighbors + 2], status). Columns are the neighbours' gusts,
    then cos and sin of the target's wind direction. The array is None unless status is OK.
    """
    files = [forecast_file(hrrr_dir, site, init) for site in neighbors]
    if not all(f.is_file() for f in files):
        return None, HrrrStatus.MISSING_FILES

    gusts, wdir_cos, wdir_sin = [], [], []
    for i, f in enumerate(files):
        df = pd.read_parquet(f, columns=["valid_time", "gust", "wind_direction"])
        if df.empty or len(df) != n_steps or df.isna().any().any():
            continue
        gusts.append(np.array(df.gust))
        if i == 0:
            c, s = _deg_to_cos_sin(df.wind_direction.values)
            wdir_cos.append(np.array(c))
            wdir_sin.append(np.array(s))
    # A bad file is skipped rather than aborting, so a bad target file leaves
    # wind direction empty; the count check below rejects that case too.
    if len(gusts) != len(files):
        return None, HrrrStatus.INCOMPLETE

    array = np.transpose(np.ma.vstack([np.array(gusts), np.array(wdir_cos), np.array(wdir_sin)]))
    return array, HrrrStatus.OK
