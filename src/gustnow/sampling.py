"""Draw nowcasting samples (6 h of observations -> 6 h of target gusts) from NYSM + HRRR.

One `SampleBuilder` reads and assembles a sample for a given start time and target
station. Three drivers decide which (time, station) pairs to draw:

- `sample_random_binned`   random hours and stations over a period (training / test sets);
                           with `min_target_gust`, random hourly windows whose max target gust exceeds it
- `sample_from_events`     around listed strong-gust events (oversampling strong bins)
- `sample_fixed_times_all_sites`   every station at fixed times (case studies)

Reproducibility: the drivers use Python's global `random` module and retain the legacy
draw order. The corrected default rejects windows that cross the configured period;
`allow_period_crossing=True` restores the legacy random-sampler behavior for regression
comparisons. Reordering or adding other draws changes the datasets.
"""

from __future__ import annotations

import datetime
import logging
import random
from dataclasses import dataclass, field
from pathlib import Path

import netCDF4
import numpy as np

from .features import assemble_sample
from .io_hrrr import HrrrStatus, read_hrrr_neighbors
from .io_nysm import daily_file, read_window, station_info, window_files
from .neighbors import select_correlated_sites, select_distance_sites

log = logging.getLogger(__name__)

FIVE_MIN = datetime.timedelta(minutes=5)


def window_within_period(t0, t1, period_start, period_end) -> bool:
    """Whether every 5-min timestamp in the half-open window [t0, t1) is in the period.

    Experiment periods use inclusive endpoints (for example, 2022-12-31 23:00). Because
    `t1` itself is excluded, the last timestamp read from a window is `t1 - FIVE_MIN`.
    """
    return t0 >= period_start and t1 - FIVE_MIN <= period_end


@dataclass
class SampleSet:
    """Stacked samples. Shapes: x_features (N, lookback, n_sites + 2), x_static (N, 6),
    y (N, horizon), hrrr (N, hrrr_steps, n_hrrr_neighbors + 2), sites (N,).

    `t0` (lookback start of each sample) is stored only when every sample recorded it;
    `info` holds sampler statistics that are not arrays."""

    x_features: list = field(default_factory=list)
    x_static: list = field(default_factory=list)
    y: list = field(default_factory=list)
    hrrr: list = field(default_factory=list)
    sites: list = field(default_factory=list)
    t0: list = field(default_factory=list)
    info: dict = field(default_factory=dict)

    def __len__(self):
        return len(self.y)

    def append(self, x_features, x_static, y, hrrr, site, t0=None):
        self.x_features.append(x_features)
        self.x_static.append(x_static)
        self.y.append(y)
        self.hrrr.append(hrrr)
        self.sites.append(site)
        self.t0.append(t0)

    def stacked(self) -> dict[str, np.ndarray]:
        out = {
            "x_features": np.array(self.x_features),
            "x_static": np.array(self.x_static),
            "y": np.array(self.y),
            "hrrr": np.array(self.hrrr),
            "sites": np.array(self.sites, dtype=str),
        }
        if self.t0 and all(t is not None for t in self.t0):
            out["t0"] = np.array(self.t0, dtype="datetime64[m]")
        return out


class SampleBuilder:
    def __init__(self, paths, cfg: dict, cross_lag: dict, site_neighbor_map: dict):
        """`cross_lag` holds 'matrices' (one per lag window) and 'stations' (their order)."""
        self.nysm_dir = Path(paths.nysm_dir)
        self.hrrr_dir = Path(paths.hrrr_dir)
        self.lookback_len = cfg["lookback_len"]
        self.horizon_len = cfg["horizon_len"]
        self.ref_lat, self.ref_lon = cfg["ref_lat"], cfg["ref_lon"]
        nb = cfg["neighbors"]
        self.correlated_counts = nb["correlated_counts"]
        self.distance_fallback = nb["distance_fallback"]
        self.hrrr_neighbors = nb["hrrr_neighbors"]
        self.hrrr_steps = nb["hrrr_steps"]
        self.cross_matrices = cross_lag["matrices"]
        self.cross_stations = list(cross_lag["stations"])
        self.site_neighbor_map = site_neighbor_map

    # 5-min steps -> hours
    @property
    def total_hours(self):
        return (self.lookback_len + self.horizon_len) / 12

    @property
    def lookback_hours(self):
        return self.lookback_len / 12

    def window(self, t0):
        t1 = t0 + datetime.timedelta(hours=self.total_hours)
        return window_files(self.nysm_dir, t0, t1), t1

    def neighbor_rows(self, stations, lat, lon, site_i) -> list[int]:
        """Rows (in `stations` order) of the target and its selected neighbours, target first."""
        site = stations[site_i]
        if site in self.cross_stations:
            picks = select_correlated_sites(self.cross_matrices, self.cross_stations.index(site), self.correlated_counts)
            return [stations.index(self.cross_stations[k]) for k in picks]
        return list(select_distance_sites(lat, lon, site_i, self.distance_fallback))

    def read(self, t0, files, t1, stations, rows):
        """NYSM window and HRRR forecasts for one sample: ((wdir, gust, time), hrrr, status)."""
        window = read_window(files, rows, t0, t1)
        t_now = t0 + datetime.timedelta(hours=self.lookback_hours)
        neighbors = self.site_neighbor_map[stations[rows[0]]][: self.hrrr_neighbors]
        hrrr, status = read_hrrr_neighbors(self.hrrr_dir, neighbors, t_now, self.hrrr_steps)
        return window, hrrr, status

    def assemble(self, window, lat, lon, rows):
        wdir, gust, time_s = window
        return assemble_sample(wdir, gust, time_s, lon[rows[0]], lat[rows[0]],
                               self.lookback_len, self.ref_lon, self.ref_lat)

    def gust_bin(self, window) -> int:
        """2 m/s bin of the max target gust over the forecast window, capped at bin 10."""
        gust_max = np.max(window[1][0, self.lookback_len:])
        return min(int(np.int32(gust_max / 2)), 10)


def sample_random_binned(builder: SampleBuilder, t_start, t_end, n: int, site_list=(), seed: int = 42,
                         allow_period_crossing: bool = False, min_target_gust: float | None = None,
                         min_separation_hours: float | None = None):
    """Draw `n` valid samples at random hours and random stations.

    Stations are drawn from `site_list` when given (only those present that day),
    otherwise from every station. Also returns a 12-slot histogram of the max target
    gust in 2 m/s bins (slot 10 collects >= 20 m/s; slot 11 is never filled).

    By default, every timestamp in the complete lookback-plus-forecast window must fall
    in the inclusive period [t_start, t_end]. `allow_period_crossing=True` reproduces the
    legacy notebook, which constrained only the randomly drawn window start and therefore
    allowed late-December windows to extend into the next year.

    With `min_target_gust`, only windows whose max observed target gust exceeds it are drawn
    (see `sample_gust_exceedance`, which also takes `min_separation_hours`); the default path
    and its draw order are unchanged.
    """
    if min_target_gust is not None:
        if allow_period_crossing:
            raise ValueError("min_target_gust requires complete windows within the period")
        return sample_gust_exceedance(builder, t_start, t_end, n, site_list, seed, min_target_gust,
                                      min_separation_hours)
    if min_separation_hours is not None:
        raise ValueError("min_separation_hours is only supported with min_target_gust")
    if not allow_period_crossing and t_start + datetime.timedelta(hours=builder.total_hours) > t_end:
        raise ValueError("Sampling period is shorter than one complete lookback-plus-forecast window")
    random.seed(seed)
    n_hours = int(np.int32((t_end - t_start).total_seconds() / 3600))
    out = SampleSet()
    bin_sizes = np.zeros(12)
    while len(out) < n:
        t0 = t_start + datetime.timedelta(hours=random.randint(0, n_hours - 1)) + FIVE_MIN
        if len(out) % 100 == 0:
            log.info("sample %d: %s", len(out), t0)
        files, t1 = builder.window(t0)
        if not allow_period_crossing and not window_within_period(t0, t1, t_start, t_end):
            continue
        if not all(f.is_file() for f in files):
            log.warning("missing NYSM files: %s", files)
            continue

        stations, lat, lon = station_info(files[0])
        if len(site_list) == 0:
            site_i = random.sample(range(len(stations)), 1)[0]
        else:
            available = [stations.index(s) for s in site_list if s in stations]
            if not available:
                raise ValueError("None of the requested sites are in the station list")
            site_i = available[random.sample(range(len(available)), 1)[0]]

        rows = builder.neighbor_rows(stations, lat, lon, site_i)
        window, hrrr, status = builder.read(t0, files, t1, stations, rows)
        if status is not HrrrStatus.OK:
            continue
        sample = builder.assemble(window, lat, lon, rows)
        if sample is None:
            continue
        out.append(*sample, hrrr, stations[site_i], t0)
        bin_sizes[builder.gust_bin(window)] += 1
    return out, bin_sizes


def gust_exceedance_candidates(builder: SampleBuilder, t_start, t_end, site_list, min_target_gust: float):
    """(t0, station) pairs, hourly t0 = hh:05, whose window lies in [t_start, t_end], has no
    missing gust at the station, and whose max target gust exceeds `min_target_gust`.

    Reads only the stations' gust series from the daily NYSM files, assuming 288 5-min steps
    from 00:00 per file (as written). HRRR and neighbour validity are checked later.
    """
    L, H = builder.lookback_len, builder.horizon_len
    day0 = datetime.datetime(t_start.year, t_start.month, t_start.day)
    n_days = (t_end.date() - day0.date()).days + 1
    sites = list(site_list)
    gust = np.full((len(sites), n_days * 288), np.nan)
    for d in range(n_days):
        f = daily_file(builder.nysm_dir, day0 + datetime.timedelta(days=d))
        if not f.is_file():
            continue
        stations, _, _ = station_info(f)
        rows = [stations.index(s) if s in stations else -1 for s in sites]
        with netCDF4.Dataset(f, "r") as nc:
            g = np.ma.filled(nc.variables["wmax_merge"][:].astype(float), np.nan)
        for k, r in enumerate(rows):
            if r >= 0:
                gust[k, d * 288:d * 288 + g.shape[1]] = g[r]

    starts = np.arange(1, gust.shape[1] - (L + H) + 1, 12)       # 5-min indices of hh:05 from day0
    starts = np.array([i for i in starts
                       if window_within_period(day0 + int(i) * FIVE_MIN, day0 + int(i + L + H) * FIVE_MIN, t_start, t_end)],
                      dtype=int)
    idx = starts[:, None] + np.arange(L + H)[None, :]
    out = []
    for k, s in enumerate(sites):
        w = gust[k][idx]
        keep = np.isfinite(w).all(axis=1) & (w[:, L:].max(axis=1) > min_target_gust)
        out.extend((day0 + int(i) * FIVE_MIN, s) for i in starts[keep])
    out.sort()
    return out


def sample_gust_exceedance(builder: SampleBuilder, t_start, t_end, n: int, site_list, seed: int,
                           min_target_gust: float, min_separation_hours: float | None = None):
    """Draw `n` valid samples whose max observed target gust exceeds `min_target_gust`.

    Rejection sampling with random hours is too slow at high thresholds, so the candidate
    windows are listed first (`gust_exceedance_candidates`), shuffled with `seed`, and walked
    through the usual read / HRRR / assemble path until `n` samples are valid. Statistics on
    candidates and skips are stored in `out.info`.

    `min_separation_hours` thins the draw: a candidate is skipped when its station already has
    an accepted sample whose start is closer than this (12 h: no shared hour between windows).
    Thinning in the shuffled order keeps the lead of the target peak distributed as in the full
    pool; thinning in time order would favour each event's first window, whose peak is late.
    """
    if len(site_list) == 0:
        raise ValueError("min_target_gust sampling needs an explicit site_list")
    candidates = gust_exceedance_candidates(builder, t_start, t_end, site_list, min_target_gust)
    random.seed(seed)
    random.shuffle(candidates)
    log.info("%d candidate windows with max target gust > %s m/s", len(candidates), min_target_gust)
    out = SampleSet()
    bin_sizes = np.zeros(12)
    skips = {"thinned": 0, "missing_nysm_files": 0, "station_absent": 0, "hrrr": 0, "assemble": 0,
             "threshold_mismatch": 0}
    separation = None if min_separation_hours is None else datetime.timedelta(hours=min_separation_hours)
    accepted = {}
    consumed = 0
    for t0, site in candidates:
        if len(out) >= n:
            break
        consumed += 1
        if separation is not None and any(abs(t0 - t) < separation for t in accepted.get(site, ())):
            skips["thinned"] += 1
            continue
        if len(out) % 100 == 0:
            log.info("sample %d (candidate %d): %s %s", len(out), consumed, t0, site)
        files, t1 = builder.window(t0)
        if not all(f.is_file() for f in files):
            skips["missing_nysm_files"] += 1
            continue
        stations, lat, lon = station_info(files[0])
        if site not in stations:
            skips["station_absent"] += 1
            continue
        site_i = stations.index(site)
        rows = builder.neighbor_rows(stations, lat, lon, site_i)
        window, hrrr, status = builder.read(t0, files, t1, stations, rows)
        if status is not HrrrStatus.OK:
            skips["hrrr"] += 1
            continue
        if not np.max(window[1][0, builder.lookback_len:]) > min_target_gust:
            skips["threshold_mismatch"] += 1
            continue
        sample = builder.assemble(window, lat, lon, rows)
        if sample is None:
            skips["assemble"] += 1
            continue
        out.append(*sample, hrrr, site, t0)
        accepted.setdefault(site, []).append(t0)
        bin_sizes[builder.gust_bin(window)] += 1
    if len(out) < n:
        raise RuntimeError(f"only {len(out)} of {n} valid samples above {min_target_gust} m/s "
                           f"from {len(candidates)} candidates; skips {skips}")
    out.info = {"candidates_total": len(candidates), "candidates_consumed": consumed, **skips}
    log.info("gust > %s m/s: %s", min_target_gust, out.info)
    return out, bin_sizes


def sample_from_events(builder: SampleBuilder, events, seed: int = 42, n_max=10**20,
                       period_start=None, period_end=None):
    """Samples whose forecast window contains a listed event (columns datetime, site_id).

    Each event's forecast start is shifted by a random 6-11 h before the event hour, so
    the event hour lands 0-5 h into the forecast. Stops after `n_max` valid samples. When
    `period_start` and `period_end` are supplied, the complete sample window must remain
    within that inclusive period.
    """
    if (period_start is None) != (period_end is None):
        raise ValueError("period_start and period_end must be provided together")
    random.seed(seed)
    out = SampleSet()
    i = 0
    while len(out) < n_max and i < events.shape[0]:
        event = events.iloc[i]
        t0 = event.datetime + datetime.timedelta(hours=random.randint(-11, -6)) + FIVE_MIN
        if i % 100 == 0:
            log.info("event %d: %s", i, t0)
        files, t1 = builder.window(t0)
        if period_start is not None and not window_within_period(t0, t1, period_start, period_end):
            i += 1
            continue
        if not all(f.is_file() for f in files):
            log.warning("missing NYSM files: %s", files)
            i += 1
            continue

        stations, lat, lon = station_info(files[0])
        site_i = stations.index(event.site_id)
        rows = builder.neighbor_rows(stations, lat, lon, site_i)
        window, hrrr, status = builder.read(t0, files, t1, stations, rows)
        if status is HrrrStatus.OK:
            sample = builder.assemble(window, lat, lon, rows)
            if sample is not None:
                out.append(*sample, hrrr, stations[site_i])
        i += 1
    return out


def sample_fixed_times_all_sites(builder: SampleBuilder, t_starts, reuse_stale_hrrr: bool = True):
    """Every station with lag-correlation neighbours, for each lookback start in `t_starts`.

    reuse_stale_hrrr=True matches the published case study: when a station's HRRR files
    are missing, the previous station's HRRR forecasts are reused (logged as a warning).
    Set False to skip such stations instead.
    Returns the samples and, per sample, the index of its start time.
    """
    out = SampleSet()
    time_index = []
    last_hrrr = None
    for k, t_start in enumerate(t_starts):
        t0 = t_start + FIVE_MIN
        files, t1 = builder.window(t0)
        stations, lat, lon = station_info(files[0])
        if not all(f.is_file() for f in files):
            log.warning("missing NYSM files: %s", files)
            continue

        for site_i, site in enumerate(stations):
            if site not in builder.cross_stations:
                continue
            rows = builder.neighbor_rows(stations, lat, lon, site_i)
            window, hrrr, status = builder.read(t0, files, t1, stations, rows)
            if status is HrrrStatus.MISSING_FILES and reuse_stale_hrrr and last_hrrr is not None:
                log.warning("%s %s: HRRR files missing, reusing previous station's forecasts", t0, site)
                hrrr = last_hrrr
            elif status is not HrrrStatus.OK:
                continue
            last_hrrr = hrrr
            sample = builder.assemble(window, lat, lon, rows)
            if sample is not None:
                out.append(*sample, hrrr, site)
                time_index.append(k)
    return out, np.array(time_index)
