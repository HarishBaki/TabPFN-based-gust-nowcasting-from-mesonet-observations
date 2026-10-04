"""Lagged cross-correlation of 5-min gusts between all station pairs, for four lag windows."""

import argparse
import logging
import pickle

from gustnow.config import load_experiment, load_paths
from gustnow.dataset import lag_correlation_file
from gustnow.io_nysm import load_variable_series, reference_stations
from gustnow.lag_correlation import cross_lag_matrix_threshold


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paths", help="paths yaml (default: configs/paths.yaml)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    paths, cfg = load_paths(args.paths), load_experiment()
    lc = cfg["lag_correlation"]
    lat, lon, stations = reference_stations(paths.nysm_dir / cfg["stations"]["reference_file"], cfg["stations"]["excluded"])
    gust, _ = load_variable_series(paths.nysm_dir, "wmax_merge", lc["years"], stations)
    logging.info("gust series: %s", gust.shape)

    bundle = {
        "years": list(lc["years"]),
        "threshold": lc["threshold"],
        "windows": {name: list(bounds) for name, bounds in lc["windows"].items()},
    }
    for name, (min_lag, max_lag) in lc["windows"].items():
        logging.info("window %s: lags %d-%d", name, min_lag, max_lag)
        bundle[f"cross_lag_correlation_{name}"] = cross_lag_matrix_threshold(
            gust, gust, min_lag=min_lag, max_lag=max_lag, threshold=lc["threshold"])
    bundle.update(station=stations, lat=lat, lon=lon)

    out = lag_correlation_file(paths.derived_dir)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "wb") as f:
        pickle.dump(bundle, f)
    logging.info("wrote %s", out)


if __name__ == "__main__":
    main()
