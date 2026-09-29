"""Build, save and load the training, test and case-study sample sets."""

from __future__ import annotations

import logging
import pickle
import random
from pathlib import Path

import numpy as np

from .config import parse_time
from .gust_events import load_events
from .sampling import SampleBuilder, sample_fixed_times_all_sites, sample_from_events, sample_random_binned

log = logging.getLogger(__name__)

ARRAY_KEYS = ("x_features", "x_static", "y", "hrrr", "sites")


def neighbor_map_file(derived_dir: Path) -> Path:
    return Path(derived_dir) / "site_neighbor_map_20231231.pkl"


def lag_correlation_file(derived_dir: Path) -> Path:
    return Path(derived_dir) / "NYSM_gust_cross_lag_correlation.pkl"


def dataset_file(derived_dir: Path, name: str) -> Path:
    return Path(derived_dir) / "datasets" / f"{name}.npz"


def load_cross_lag(derived_dir: Path) -> dict:
    """Lag-correlation bundle as {'matrices': [0-1h, 1-2h, 2-4h, 4-6h], 'stations', 'lat', 'lon'}."""
    with open(lag_correlation_file(derived_dir), "rb") as f:
        bundle = pickle.load(f)
    windows = ("0_1h", "1_2h", "2_4h", "4_6h")
    return {
        "matrices": [bundle[f"cross_lag_correlation_{w}"] for w in windows],
        "stations": list(bundle["station"]),
        "lat": bundle["lat"],
        "lon": bundle["lon"],
    }


def make_builder(paths, cfg) -> SampleBuilder:
    with open(neighbor_map_file(paths.derived_dir), "rb") as f:
        site_neighbor_map = pickle.load(f)
    return SampleBuilder(paths, cfg, load_cross_lag(paths.derived_dir), site_neighbor_map)


def _concat(parts):
    parts = [p for p in parts if p.size > 0]
    return np.concatenate(parts)


def build_training_set(builder: SampleBuilder, paths, cfg) -> tuple[dict, np.ndarray]:
    """Random 2021-2022 samples, then each strong-gust bin topped up from its event table.

    Order of operations (and so of random draws) follows the published notebook exactly.
    Returns the shuffled arrays and the random sampler's gust histogram.
    """
    tr = cfg["train"]
    stations = builder.cross_stations
    raw, bin_sizes = sample_random_binned(builder, parse_time(tr["start"]), parse_time(tr["end"]),
                                          tr["sample_n"], stations, seed=tr["seed"])
    log.info("random sample gust histogram: %s", bin_sizes)

    random.seed(tr["seed"])
    parts = [raw.stacked()]
    for b in tr["strong_bins"]:
        events = load_events(paths.derived_dir, b["name"], cfg["gust_events"]["years"], b["cap"])
        events = events.sample(frac=1, random_state=42).reset_index(drop=True)
        needed = tr["strong_bin_target"] - bin_sizes[b["bin_index"]]
        if needed > 0:
            needed = np.min([needed, events.shape[0]])
            log.info("reading %s samples of bin %s", needed, b["name"])
            parts.append(sample_from_events(builder, events, seed=tr["seed"], n_max=needed).stacked())
        else:
            log.info("bin %s already has enough samples", b["name"])

    data = {k: _concat([p[k] for p in parts]) for k in ARRAY_KEYS}
    n = data["y"].shape[0]
    shuffle = random.sample(list(range(n)), n)
    data = {k: v[shuffle] for k, v in data.items()}

    peak = data["y"].max(axis=1)
    log.info("strong (>20 m/s): %d; moderate (10-20): %d; weak: %d",
             np.sum(peak > 20), np.sum((peak > 10) & (peak <= 20)), np.sum(peak <= 10))
    return data, bin_sizes


def build_test_set(builder: SampleBuilder, cfg) -> tuple[dict, np.ndarray]:
    te = cfg["test"]
    samples, bin_sizes = sample_random_binned(builder, parse_time(te["start"]), parse_time(te["end"]),
                                              te["sample_n"], builder.cross_stations, seed=te["seed"])
    return samples.stacked(), bin_sizes


def build_case_study(builder: SampleBuilder, t_starts, reuse_stale_hrrr: bool = True) -> dict:
    samples, time_index = sample_fixed_times_all_sites(builder, [parse_time(t) for t in t_starts], reuse_stale_hrrr)
    return {**samples.stacked(), "time_index": time_index}


def save_dataset(path: Path, data: dict, **extra):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **data, **extra)
    log.info("wrote %s (%d samples)", path, data["y"].shape[0])


def load_dataset(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as f:
        return {k: f[k] for k in f.files}
