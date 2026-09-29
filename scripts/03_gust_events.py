"""Tables of station-hours with strong gusts, one CSV per speed bin and year."""

import argparse
import logging

from gustnow.config import load_experiment, load_paths
from gustnow.gust_events import bin_name, event_file, events_in_bin, hourly_max
from gustnow.io_nysm import load_variable_series, reference_stations


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paths", help="paths yaml (default: configs/paths.yaml)")
    parser.add_argument("--years", type=int, nargs="+", help="default: gust_events.years in the experiment config")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    paths, cfg = load_paths(args.paths), load_experiment()
    ge = cfg["gust_events"]
    lat, lon, stations = reference_stations(paths.nysm_dir / cfg["stations"]["reference_file"], cfg["stations"]["excluded"])

    for year in args.years or ge["years"]:
        gust, time = load_variable_series(paths.nysm_dir, "wmax_merge", [year], stations)
        hourly = hourly_max(gust, time, stations)
        for low, up in zip(ge["bin_low"], ge["bin_up"]):
            events = events_in_bin(hourly, low, up)
            out = event_file(paths.derived_dir, bin_name(low, up), year)
            out.parent.mkdir(parents=True, exist_ok=True)
            events.to_csv(out, index=False)
            logging.info("%s: %d events -> %s", bin_name(low, up), len(events), out)


if __name__ == "__main__":
    main()
