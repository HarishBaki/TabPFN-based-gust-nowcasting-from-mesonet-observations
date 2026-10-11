"""Executed only by the separate S2G-DI interpreter."""

import json
from pathlib import Path
import sys

import numpy as np
import xarray as xr

root, input_path, report_path = map(Path, sys.argv[1:])
sys.path.insert(0, str(root))
from src.sparse_to_dense.stations import input_station_positions, map_input_stations, prepare_station_input

with xr.open_dataset(input_path) as source, xr.open_dataset(
        root / 'data/regions/New_York/reference/URMA/orography.nc') as grid:
    source = prepare_station_input(source)
    indices, _, y, x = map_input_stations(
        grid.latitude.values, grid.longitude.values, input_station_positions(source))
    values = source.i10fg.transpose('station', 'time').values
    retained = np.isfinite(values[indices]).sum(axis=0)
    if np.any(retained == 0):
        raise ValueError('No usable in-grid stations for a requested frame')
    report = {'input_stations': len(values), 'in_grid_stations': len(indices),
              'outside_grid_stations': len(values) - len(indices),
              'duplicate_grid_cells': len(indices) - len(set(zip(y.tolist(), x.tolist()))),
              'retained_per_frame': retained.tolist(),
              'missing_in_grid_per_frame': (~np.isfinite(values[indices])).sum(axis=0).tolist()}
    report_path.write_text(json.dumps(report, indent=2) + '\n')
