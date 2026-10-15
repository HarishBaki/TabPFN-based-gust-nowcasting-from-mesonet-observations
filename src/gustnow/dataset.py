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
STRICT_WINDOW_POLICY = "complete_window_within_period"


def neighbor_map_file(derived_dir: Path) -> Path:
    return Path(derived_dir) / "site_neighbor_map_20231231.pkl"


def lag_correlation_file(derived_dir: Path) -> Path:
    return Path(derived_dir) / "NYSM_gust_cross_lag_correlation.pkl"


def dataset_file(derived_dir: Path, name: str) -> Path:
    return Path(derived_dir) / "datasets" / f"{name}.npz"


def _format_period_bound(value) -> str:
    return parse_time(value).isoformat(sep=" ", timespec="minutes")


def dataset_metadata(cfg: dict, kind: str) -> dict:
    """Provenance saved with a generated train, test, or case-study dataset."""
    metadata = {
        "dataset_kind": kind,
        "lag_years": np.asarray(cfg["lag_correlation"]["years"], dtype="int16"),
    }
    if kind in ("train", "test"):
        period = cfg[kind]
        metadata.update(
            period_start=_format_period_bound(period["start"]),
            period_end=_format_period_bound(period["end"]),
            sampling_policy=STRICT_WINDOW_POLICY,
        )
    return metadata


def validate_dataset_metadata(data: dict, cfg: dict, expected_kind: str | None = None):
    """Reject datasets generated under stale or unknown temporal settings."""
    required = {"dataset_kind", "lag_years"}
    missing = required - data.keys()
    if missing:
        raise RuntimeError(f"Dataset provenance is missing {sorted(missing)}; rerun scripts/04_build_datasets.py")
    kind = str(data["dataset_kind"].item())
    if expected_kind is not None and kind != expected_kind:
        raise RuntimeError(f"Expected a {expected_kind} dataset, found {kind!r}")
    expected = dataset_metadata(cfg, kind)
    for key, value in expected.items():
        actual = data.get(key)
        if actual is None or not np.array_equal(np.asarray(actual), np.asarray(value)):
            raise RuntimeError(
                f"Dataset {key} does not match the current 2021-2022/2023 configuration; "
                "rerun scripts/04_build_datasets.py"
            )


def load_cross_lag(derived_dir: Path, expected_cfg: dict | None = None) -> dict:
    """Lag-correlation bundle as {'matrices': [0-1h, 1-2h, 2-4h, 4-6h], 'stations', 'lat', 'lon'}."""
    path = lag_correlation_file(derived_dir)
    with open(path, "rb") as f:
        bundle = pickle.load(f)
    if expected_cfg is not None:
        expected = {
            "years": list(expected_cfg["years"]),
            "threshold": expected_cfg["threshold"],
            "windows": {name: list(bounds) for name, bounds in expected_cfg["windows"].items()},
        }
        actual = {key: bundle.get(key) for key in expected}
        if actual != expected:
            raise RuntimeError(
                f"{path} was generated with different or missing lag-correlation settings; "
                "rerun scripts/02_lag_correlation.py"
            )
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
    return SampleBuilder(paths, cfg, load_cross_lag(paths.derived_dir, cfg["lag_correlation"]), site_neighbor_map)


def _concat(parts):
    parts = [p for p in parts if p.size > 0]
    return np.concatenate(parts)


def build_training_set(builder: SampleBuilder, paths, cfg) -> tuple[dict, np.ndarray]:
    """Random 2021-2022 samples, then each strong-gust bin topped up from its event table.

    Order of operations follows the published notebook, except that complete sample windows
    are confined to the configured training period. Returns the shuffled arrays and the random
    sampler's gust histogram.
    """
    tr = cfg["train"]
    period_start, period_end = parse_time(tr["start"]), parse_time(tr["end"])
    stations = builder.cross_stations
    raw, bin_sizes = sample_random_binned(builder, period_start, period_end, tr["sample_n"],
                                          stations, seed=tr["seed"])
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
            parts.append(sample_from_events(builder, events, seed=tr["seed"], n_max=needed,
                                            period_start=period_start, period_end=period_end).stacked())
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


def gust_threshold_seed(cfg: dict, min_target_gust: float) -> int:
    """Seed of a test set conditioned on the max target gust: test seed + 10 x threshold."""
    return int(cfg["test"]["seed"]) + int(round(10 * min_target_gust))


def gust_threshold_name(min_target_gust: float, min_separation_hours: float | None = None) -> str:
    """Dataset name of a gust-conditioned test set, e.g. (14, 12) -> test_2023_gust14_sep12h."""
    name = f"test_2023_gust{min_target_gust:g}"
    if min_separation_hours is not None:
        name += f"_sep{min_separation_hours:g}h"
    return name.replace(".", "p")


def build_test_set(builder: SampleBuilder, cfg, min_target_gust: float | None = None,
                   min_separation_hours: float | None = None) -> tuple[dict, np.ndarray, dict]:
    """Random test samples; with `min_target_gust`, only windows whose max observed target gust
    exceeds it, drawn with `gust_threshold_seed` and optionally thinned to `min_separation_hours`
    per station. Also returns metadata to save with the set."""
    te = cfg["test"]
    seed = te["seed"] if min_target_gust is None else gust_threshold_seed(cfg, min_target_gust)
    samples, bin_sizes = sample_random_binned(builder, parse_time(te["start"]), parse_time(te["end"]),
                                              te["sample_n"], builder.cross_stations, seed=seed,
                                              min_target_gust=min_target_gust,
                                              min_separation_hours=min_separation_hours)
    extra = {}
    if min_target_gust is not None:
        extra = {"min_target_gust": np.float64(min_target_gust), "sample_seed": np.int64(seed),
                 "min_separation_hours": np.float64(np.nan if min_separation_hours is None else min_separation_hours),
                 **{f"sampler_{k}": np.int64(v) for k, v in samples.info.items()}}
    return samples.stacked(), bin_sizes, extra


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
