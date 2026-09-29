"""New pipeline vs. the published notebooks and their outputs, on the real data.

Skipped unless the NYSM/HRRR directories are readable and scripts 01-03 have written derived/.
Run with -s to see progress.
"""

import os
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from gustnow.config import load_experiment, load_paths, parse_time
from gustnow.dataset import lag_correlation_file, load_cross_lag, make_builder, neighbor_map_file
from gustnow.gust_events import load_events
from gustnow.io_nysm import station_info
from gustnow.neighbors import build_site_neighbor_map, select_correlated_sites
from gustnow.sampling import sample_fixed_times_all_sites, sample_from_events, sample_random_binned

from legacy_code import LEGACY_DIR, MAIN_NOTEBOOK, load_functions

paths = load_paths()
cfg = load_experiment()
# the file the published runs used (see configs/experiment.yaml, lag_correlation)
PUBLISHED_LAG = Path("/home/chris/NYSM_PCA/NYSM_gust_2017-2022_cross_lag_correlation.pkl")

needs_data = pytest.mark.skipif(not os.access(paths.nysm_dir, os.R_OK) or not os.access(paths.hrrr_dir, os.R_OK),
                                reason="NYSM/HRRR data not readable")
needs_derived = pytest.mark.skipif(not (neighbor_map_file(paths.derived_dir).exists() and lag_correlation_file(paths.derived_dir).exists()),
                                   reason="run scripts 01-03 first")


def assert_same(new: dict, old: tuple):
    x_features, x_static, y, hrrr, sites = old[:5]
    np.testing.assert_array_equal(new["x_features"], x_features)
    np.testing.assert_array_equal(new["x_static"], x_static)
    np.testing.assert_array_equal(new["y"], y)
    np.testing.assert_array_equal(new["hrrr"], hrrr)
    assert list(new["sites"]) == list(sites)


@needs_data
def test_neighbor_map_matches_published():
    stations, lat, lon = station_info(paths.nysm_dir / cfg["neighbors"]["map_reference_file"])
    rebuilt = build_site_neighbor_map(stations, lat, lon)
    with open(LEGACY_DIR / "site_neighbor_map_20231231.pkl", "rb") as f:
        published = pickle.load(f)
    assert rebuilt.keys() == published.keys()
    for site in published:
        np.testing.assert_array_equal(rebuilt[site], published[site])


@needs_data
@needs_derived
@pytest.mark.skipif(not os.access(PUBLISHED_LAG, os.R_OK), reason="published lag correlation not readable")
def test_lag_correlation_matches_published():
    with open(PUBLISHED_LAG, "rb") as f:
        published = pickle.load(f)
    with open(lag_correlation_file(paths.derived_dir), "rb") as f:
        rebuilt = pickle.load(f)
    assert list(rebuilt["station"]) == list(published["station"])
    keys = [f"cross_lag_correlation_{w}" for w in cfg["lag_correlation"]["windows"]]
    # The published file (Feb 2026) differs by up to ~2e-4, most likely from NYSM files
    # updated since; the neighbour picks below are what the datasets depend on.
    for key in keys:
        np.testing.assert_allclose(rebuilt[key], published[key], rtol=0, atol=1e-3)
    # what matters downstream: every station gets the same neighbours
    for i in range(len(published["station"])):
        np.testing.assert_array_equal(select_correlated_sites([rebuilt[k] for k in keys], i),
                                      select_correlated_sites([published[k] for k in keys], i))


@needs_data
@pytest.mark.parametrize("name", ["16_18ms", "18_20ms", "20_22ms", "22_above"])
def test_gust_events_match_published(name):
    for year in cfg["gust_events"]["years"]:
        published = paths.nysm_dir / f"gust_{name}_{year}.csv"
        rebuilt = paths.derived_dir / "gust_events" / f"gust_{name}_{year}.csv"
        if not (published.exists() and rebuilt.exists()):
            pytest.skip(f"{published.name} missing")
        pd.testing.assert_frame_equal(pd.read_csv(rebuilt), pd.read_csv(published))


@pytest.fixture(scope="module")
def legacy():
    return load_functions(MAIN_NOTEBOOK, paths)


@pytest.fixture(scope="module")
def builder():
    return make_builder(paths, cfg)


@needs_data
@needs_derived
def test_random_binned_matches_legacy(legacy, builder):
    cl = load_cross_lag(paths.derived_dir)
    start, end = parse_time(cfg["test"]["start"]), parse_time(cfg["test"]["end"])
    new, new_bins = sample_random_binned(builder, start, end, 20, cl["stations"], seed=0)
    old = legacy["load_NYSM_sample_v3_binned"](start, end, 72, 72, 20, cl["matrices"], cl["stations"],
                                              cl["stations"], random_seed=0)
    assert_same(new.stacked(), old)
    np.testing.assert_array_equal(new_bins, old[5])


@needs_data
@needs_derived
def test_events_match_legacy(legacy, builder):
    cl = load_cross_lag(paths.derived_dir)
    events = load_events(paths.derived_dir, "18_20ms", cfg["gust_events"]["years"], 20)
    events = events.sample(frac=1, random_state=42).reset_index(drop=True)
    new = sample_from_events(builder, events, seed=42, n_max=15)
    old = legacy["load_NYSM_sample_v3_SpecificDateSite"](72, 72, cl["matrices"], cl["stations"], events, sampleN_max=15)
    assert_same(new.stacked(), old)


@needs_data
@needs_derived
def test_case_study_matches_legacy(legacy, builder):
    cl = load_cross_lag(paths.derived_dir)
    t_starts = [parse_time(t) for t in cfg["case_studies"]["20230326_0000"]]
    new, _ = sample_fixed_times_all_sites(builder, t_starts)
    # the legacy loader reads these notebook globals (unused apart from an hour count)
    legacy["reftime_start"], legacy["reftime_end"] = t_starts[0], t_starts[0]
    old = legacy["load_NYSM_sample_v3_allsites"](t_starts, t_starts, 72, 72, len(t_starts), cl["matrices"], cl["stations"])
    assert_same(new.stacked(), old)
