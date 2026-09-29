"""Rank every NYSM station's neighbours by distance (used to pick HRRR forecast points)."""

import argparse
import logging
import pickle

from gustnow.config import load_experiment, load_paths
from gustnow.dataset import neighbor_map_file
from gustnow.io_nysm import station_info
from gustnow.neighbors import build_site_neighbor_map


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paths", help="paths yaml (default: configs/paths.yaml)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    paths, cfg = load_paths(args.paths), load_experiment()
    stations, lat, lon = station_info(paths.nysm_dir / cfg["neighbors"]["map_reference_file"])
    neighbor_map = build_site_neighbor_map(stations, lat, lon)

    out = neighbor_map_file(paths.derived_dir)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "wb") as f:
        pickle.dump(neighbor_map, f)
    logging.info("wrote %s (%d stations)", out, len(neighbor_map))


if __name__ == "__main__":
    main()
