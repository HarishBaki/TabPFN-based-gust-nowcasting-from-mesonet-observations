"""Readers for the daily NYS Mesonet netCDF files (YYYY/MM/YYYYMMDD.nc, 5-min data)."""

from __future__ import annotations

import datetime
import logging
import os
from pathlib import Path

import netCDF4
import numpy as np

log = logging.getLogger(__name__)

EPOCH = np.datetime64("1970-01-01T00:00:00")


def daily_file(nysm_dir: Path, t: datetime.datetime) -> Path:
    return Path(nysm_dir) / f"{t:%Y}" / f"{t:%m}" / f"{t:%Y%m%d}.nc"


def _decode(names) -> list[str]:
    return [s.decode() if isinstance(s, bytes) else s for s in names]


def station_info(nc_file: Path) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Station ids, latitudes and longitudes, in file order."""
    with netCDF4.Dataset(nc_file, "r") as nc:
        stations = _decode(nc.variables["station"][:])
        lat = np.array(list(nc.variables["lat"][:]))
        lon = np.array(list(nc.variables["lon"][:]))
    return stations, lat, lon


def reference_stations(nc_file: Path, excluded) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Station list of a reference file with `excluded` sites dropped: (lat, lon, stations)."""
    with netCDF4.Dataset(nc_file, "r") as nc:
        all_stations = _decode(nc.variables["station"][:])
        drop = [i for i, name in enumerate(all_stations) if name in set(excluded)]
        lat = np.delete(nc.variables["lat"][:], drop)
        lon = np.delete(nc.variables["lon"][:], drop)
    stations = [name for i, name in enumerate(all_stations) if i not in drop]
    return lat, lon, stations


def window_files(nysm_dir: Path, t0: datetime.datetime, t1: datetime.datetime) -> list[Path]:
    """Daily files covering [t0, t1]; the window is at most 12 h so spans at most two days."""
    if t0.day == t1.day:
        return [daily_file(nysm_dir, t0)]
    return [daily_file(nysm_dir, t0), daily_file(nysm_dir, t1)]


def read_window(files: list[Path], station_idx, t0: datetime.datetime, t1: datetime.datetime):
    """Wind direction, gust and epoch-second time for rows `station_idx`, sliced to [t0, t1).

    `station_idx` indexes the first file's station order and is applied to every file,
    as in the published pipeline. Arrays are masked where the file has missing values.
    """
    wdir, gust, time = [], [], []
    for nc_file in files:
        with netCDF4.Dataset(nc_file, "r") as nc:
            for name in ("wdir_merge", "wmax_merge", "time_5M"):
                if name not in nc.variables:
                    raise KeyError(f"Variable {name!r} not found in {nc_file}")
            wdir.append(nc.variables["wdir_merge"][:][station_idx, :])
            gust.append(nc.variables["wmax_merge"][:][station_idx, :])
            time.append(nc.variables["time_5M"][:])

    wdir = np.ma.column_stack(wdir)
    gust = np.ma.column_stack(gust)
    time = np.ma.column_stack(time).transpose().flatten()

    stamps = EPOCH + time.astype("timedelta64[s]")
    i0 = np.where(stamps - np.datetime64(t0).astype("datetime64[ns]") == 0)[0][0]
    i1 = np.where(stamps - np.datetime64(t1).astype("datetime64[ns]") == 0)[0][0]
    return wdir[:, i0:i1], gust[:, i0:i1], time[i0:i1]


def load_variable_series(nysm_dir: Path, var: str, years, stations: list[str]):
    """Concatenate `var` over `years` at the 5-min steps where every station in `stations` is valid.

    Days missing any of the stations are skipped. `var="StatStab"` gives ta9m - tair.
    Returns (data[T, n_stations], time[T] as datetime64).
    """
    data_all, time_all = [], []
    for year in years:
        year_path = os.path.join(nysm_dir, str(year))
        log.info("reading %s %s", var, year_path)
        months = sorted(d for d in os.listdir(year_path) if os.path.isdir(os.path.join(year_path, d)))
        for month in months:
            month_path = os.path.join(year_path, month)
            for nc_name in sorted(f for f in os.listdir(month_path) if f.endswith(".nc")):
                file_path = os.path.join(month_path, nc_name)
                with netCDF4.Dataset(file_path, "r") as nc:
                    present = _decode(nc.variables["station"][:])
                if not all(site in present for site in stations):
                    continue
                site_idx = [present.index(site) for site in stations]
                try:
                    with netCDF4.Dataset(file_path, "r") as nc:
                        if var == "StatStab":
                            data = nc.variables["ta9m"][:] - nc.variables["tair"][:]
                        else:
                            data = nc.variables[var][:]
                        data = data[site_idx, :]
                        time = EPOCH + nc.variables["time_5M"][:].astype("timedelta64[s]")

                    # A day with no masked values has a scalar mask, so this raises and the
                    # day is skipped below -- same as the published loader.
                    valid = np.all(~data.mask, axis=0)
                    if np.any(valid):
                        block = np.squeeze(data[:, valid].T)
                        stamps = np.squeeze(time[valid].T)
                        # a single valid step squeezes to 1-D/0-D; the published loader dropped those
                        if block.ndim == 2:
                            data_all.append(block)
                        if stamps.ndim == 1:
                            time_all.append(stamps)
                except Exception as exc:  # corrupt daily files are skipped, as before
                    log.warning("Error processing %s: %s", file_path, exc)

    if not data_all:
        raise RuntimeError(f"No {var} data loaded from {nysm_dir} for {years}")
    return np.concatenate(data_all, axis=0), np.concatenate(time_all, axis=0)
