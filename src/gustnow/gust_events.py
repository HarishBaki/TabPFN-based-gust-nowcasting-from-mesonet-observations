"""Strong-gust event tables: station-hours whose hourly max gust falls in a speed bin."""

from __future__ import annotations

import numpy as np
import pandas as pd


def hourly_max(gust, time, stations) -> pd.DataFrame:
    """Hourly max gust per station; NaN unless all twelve 5-min values are present."""
    df = pd.DataFrame(gust, index=pd.to_datetime(time), columns=stations)
    return df.resample("h").max().where(df.resample("h").count() == 12, np.nan)


def bin_name(low, up) -> str:
    return f"{low}_above" if up >= 999 else f"{low}_{up}ms"


def events_in_bin(hourly: pd.DataFrame, low: float, up: float) -> pd.DataFrame:
    """Station-hours with low < gust <= up, plus the max gust within ±6 h (for capping bins)."""
    values = hourly.values
    rows, cols = np.where((values > low) & (values <= up))
    n_hours = values.shape[0]
    window_max = [np.nanmax(values[max(r - 6, 0):min(r + 6, n_hours), c]) for r, c in zip(rows, cols)]
    return pd.DataFrame({
        "datetime": hourly.index[rows],
        "site_id": hourly.columns[cols],
        "gust_max": values[rows, cols],
        "gust_window_max": window_max,
    })


def event_file(derived_dir, name: str, year: int):
    return derived_dir / "gust_events" / f"gust_{name}_{year}.csv"


def load_events(derived_dir, name: str, years, cap: float | None) -> pd.DataFrame:
    """Concatenate a bin's yearly tables, dropping events with a stronger gust within ±6 h."""
    df = pd.concat(
        [pd.read_csv(event_file(derived_dir, name, y), parse_dates=["datetime"]) for y in years],
        axis=0, ignore_index=True,
    )
    if cap is not None:
        df = df[df.gust_window_max.values <= cap]
    return df
