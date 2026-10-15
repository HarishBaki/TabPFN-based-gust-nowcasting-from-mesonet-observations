"""Run scripts 01-05 end to end on a small synthetic NYSM/HRRR dataset (no real data needed).

The TabPFN step fits two lead times on CPU with the (ungated) v2 checkpoint; it downloads the
weights on first use.
"""

import datetime
import os
import subprocess
import sys

import netCDF4
import numpy as np
import pandas as pd
import pytest
import yaml

from gustnow.config import CONFIG_DIR, REPO_ROOT

STATIONS = [f"S{i:03d}" for i in range(24)] + ["WHIT"]   # WHIT is on the excluded list
DAYS = {
    "reference": [datetime.date(2021, 12, 1), datetime.date(2023, 12, 31)],
    "train": [datetime.date(2021, 1, d) for d in range(1, 5)],
    "test": [datetime.date(2023, 1, d) for d in range(1, 5)],
    "case": [datetime.date(2023, 3, 25), datetime.date(2023, 3, 26)],
}


def write_nysm_day(nysm_dir, day, lat, lon, rng):
    out = nysm_dir / f"{day:%Y}" / f"{day:%m}" / f"{day:%Y%m%d}.nc"
    out.parent.mkdir(parents=True, exist_ok=True)
    start = datetime.datetime(day.year, day.month, day.day)
    times = [int((start + datetime.timedelta(minutes=5 * k) - datetime.datetime(1970, 1, 1)).total_seconds())
             for k in range(288)]
    gust = rng.gamma(2.0, 2.5, size=(len(STATIONS), 288)).astype("float32")
    gust[rng.random(gust.shape) < 0.01] += 14      # occasional strong gusts for the event bins
    wdir = rng.uniform(0, 360, size=gust.shape).astype("float32")
    gust[3, 5] = np.nan                             # a missing value, as in real files
    with netCDF4.Dataset(out, "w") as nc:
        nc.createDimension("station", len(STATIONS))
        nc.createDimension("time", 288)
        v = nc.createVariable("station", str, ("station",))
        v[:] = np.array(STATIONS, dtype=object)
        nc.createVariable("lat", "f4", ("station",))[:] = lat
        nc.createVariable("lon", "f4", ("station",))[:] = lon
        nc.createVariable("time_5M", "i8", ("time",))[:] = times
        nc.createVariable("wmax_merge", "f4", ("station", "time"), fill_value=np.nan)[:] = gust
        nc.createVariable("wdir_merge", "f4", ("station", "time"), fill_value=np.nan)[:] = wdir


def write_hrrr_day(hrrr_dir, day, rng):
    for hour in range(24):
        init = datetime.datetime(day.year, day.month, day.day, hour)
        valid = pd.date_range(init, periods=25, freq="15min")
        for site in STATIONS:
            out = hrrr_dir / site / f"{init:%Y%m%d_%H}.parquet"
            out.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame({"valid_time": valid, "gust": rng.gamma(2.0, 3.0, 25),
                          "wind_direction": rng.uniform(0, 360, 25)}).to_parquet(out)


@pytest.fixture(scope="module")
def synthetic(tmp_path_factory):
    root = tmp_path_factory.mktemp("synthetic")
    rng = np.random.default_rng(0)
    lat, lon = rng.uniform(40.5, 45, len(STATIONS)), rng.uniform(-79.7, -72, len(STATIONS))
    for days in DAYS.values():
        for day in days:
            write_nysm_day(root / "data" / "raw" / "nysm", day, lat, lon, rng)
    for key in ("train", "test", "case"):
        for day in DAYS[key]:
            write_hrrr_day(root / "data" / "raw" / "hrrr", day, rng)

    paths = {"nysm_dir": str(root / "data" / "raw" / "nysm"),
             "hrrr_dir": str(root / "data" / "raw" / "hrrr"),
             "derived_dir": str(root / "data" / "derived"),
             "results_dir": str(root / "results"), "figures_dir": str(root / "figures")}
    (root / "paths.yaml").write_text(yaml.safe_dump(paths))

    cfg = yaml.safe_load((CONFIG_DIR / "experiment.yaml").read_text())
    cfg["lag_correlation"]["years"] = [2021]
    cfg["gust_events"]["years"] = [2021]
    cfg["train"].update(start="2021-01-01 00:00", end="2021-01-03 00:00", sample_n=40, strong_bin_target=4)
    cfg["test"].update(start="2023-01-01 00:00", end="2023-01-03 00:00", sample_n=10)
    cfg["model"].update(version="v2", device="cpu")
    (root / "experiment.yaml").write_text(yaml.safe_dump(cfg))
    return root


def run(script, root, *args):
    env = {**os.environ, "GUSTNOW_PATHS": str(root / "paths.yaml"), "GUSTNOW_EXPERIMENT": str(root / "experiment.yaml")}
    result = subprocess.run([sys.executable, str(REPO_ROOT / "scripts" / script), *args],
                            env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr[-3000:]
    return result


def test_pipeline(synthetic):
    run("01_site_neighbor_map.py", synthetic)
    run("02_lag_correlation.py", synthetic)
    run("03_gust_events.py", synthetic)
    run("04_build_datasets.py", synthetic)

    derived = synthetic / "data" / "derived"
    train = np.load(derived / "datasets" / "train.npz")
    test = np.load(derived / "datasets" / "test_2023.npz")
    case = np.load(derived / "datasets" / "case_20230326_0000.npz")
    assert train["x_features"].shape[1:] == (72, 23)       # 21 stations + wind direction cos/sin
    assert train["hrrr"].shape[1:] == (25, 13)             # 11 HRRR points + target wind direction
    assert train["y"].shape[0] >= 40 and test["y"].shape == (10, 72)
    assert train["dataset_kind"].item() == "train" and test["dataset_kind"].item() == "test"
    np.testing.assert_array_equal(train["lag_years"], [2021])
    assert train["sampling_policy"].item() == "complete_window_within_period"
    # WHIT is excluded; S003 has a missing gust inside the case's forecast window
    assert set(case["sites"]) == set(STATIONS) - {"WHIT", "S003"}
    assert test["t0"].shape == (10,) and "min_target_gust" not in test.files

    # gust-conditioned test set: its own file, every sample above the threshold, default set untouched
    before = (derived / "datasets" / "test_2023.npz").read_bytes()
    run("04_build_datasets.py", synthetic, "--which", "test", "--min-target-gust", "12.5")
    assert (derived / "datasets" / "test_2023.npz").read_bytes() == before
    gusty = np.load(derived / "datasets" / "test_2023_gust12p5.npz")
    assert gusty["y"].shape == (10, 72) and gusty["dataset_kind"].item() == "test"
    assert (gusty["y"].max(axis=1) > 12.5).all()
    assert gusty["min_target_gust"] == 12.5 and gusty["sample_seed"] == 125
    assert gusty["sampler_candidates_consumed"] <= gusty["sampler_candidates_total"]
    t0 = gusty["t0"].astype("datetime64[m]").astype(object)
    assert all(t.minute == 5 for t in t0)
    assert all(datetime.datetime(2023, 1, 1) <= t and t + datetime.timedelta(hours=12) <= datetime.datetime(2023, 1, 3, 0, 5)
               for t in t0)
    assert len(set(zip(t0, gusty["sites"]))) == 10          # no window drawn twice

    # thinned: per station, starts at least 12 h apart
    run("04_build_datasets.py", synthetic, "--which", "test", "--min-target-gust", "12.5", "--min-separation-hours", "12")
    thin = np.load(derived / "datasets" / "test_2023_gust12p5_sep12h.npz")
    assert thin["min_separation_hours"] == 12 and thin["y"].shape == (10, 72)
    assert (thin["y"].max(axis=1) > 12.5).all()
    t0 = thin["t0"].astype("datetime64[m]")
    for site in set(thin["sites"]):
        gaps = np.diff(np.sort(t0[thin["sites"] == site]))
        assert (gaps >= np.timedelta64(12, "h")).all()
    assert np.isnan(gusty["min_separation_hours"])

    run("05_train_predict.py", synthetic, "--case", "hybrid", "--steps", "0", "1")
    out = synthetic / "results" / "hybrid__test_2023"
    metrics = pd.read_csv(out / "metrics.csv")
    assert set(metrics.model) == {"tabpfn", "persistence", "hrrr"}
    pred = np.load(out / "predictions.npz")
    assert pred["mean"].shape == (10, 2) and pred["quantiles"].shape == (9, 10, 2)

    run("05_train_predict.py", synthetic, "--case", "hybrid", "--steps", "0", "--test", "test_2023_gust12p5")
    assert np.load(synthetic / "results" / "hybrid__test_2023_gust12p5" / "predictions.npz")["mean"].shape == (10, 1)
