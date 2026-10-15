"""Count candidate 2023 test windows by max target gust (CPU only; no HRRR/neighbour validity check).

A candidate is a (station, hourly start t0 = hh:05) whose complete 6 h lookback + 6 h target window
lies in 2023 and has no missing gust values. Prints counts of windows whose max target gust
exceeds each threshold, an upper bound on what the full sampler (HRRR, neighbour checks) can draw.
"""
import argparse
import datetime
import json

import netCDF4
import numpy as np

from gustnow.config import load_paths
from gustnow.config import load_experiment
from gustnow.dataset import load_cross_lag
from gustnow.io_nysm import daily_file

ap = argparse.ArgumentParser()
ap.add_argument("--thresholds", type=float, nargs="+", default=[5, 10, 14, 17.5, 20])
ap.add_argument("--year", type=int, default=2023)
args = ap.parse_args()

paths = load_paths()
L = H = 72
start = datetime.datetime(args.year, 1, 1)
n_steps = (datetime.datetime(args.year + 1, 1, 1) - start).days * 288
gust, names = {}, []
day = start
while day.year == args.year:
    f = daily_file(paths.nysm_dir, day)
    if f.is_file():
        with netCDF4.Dataset(f) as nc:
            st = [s.decode() if isinstance(s, bytes) else s for s in nc.variables["station"][:]]
            g = np.ma.filled(nc.variables["wmax_merge"][:].astype(float), np.nan)
        k = (day - start).days * 288
        for i, s in enumerate(st):
            if s not in gust:
                gust[s] = np.full(n_steps, np.nan)
            gust[s][k:k + g.shape[1]] = g[i]
    day += datetime.timedelta(days=1)

allowed = set(load_cross_lag(paths.derived_dir, load_experiment()["lag_correlation"])["stations"])   # the sampler draws only these stations
stations = sorted(s for s in gust if s in allowed)
# hourly t0 = hh:05 -> first index of window is 1 + 12*h; window fits in the year
starts = np.arange(1, n_steps - (L + H) + 1, 12)
counts = {t: 0 for t in args.thresholds}
n_valid = 0
per_station = {}
for s in stations:
    x = gust[s]
    idx = starts[:, None] + np.arange(L + H)[None, :]
    w = x[idx]
    ok = np.isfinite(w).all(axis=1)
    mx = w[:, L:].max(axis=1)
    n_valid += ok.sum()
    for t in args.thresholds:
        counts[t] += int((ok & (mx > t)).sum())
    per_station[s] = int(ok.sum())
print(json.dumps({"stations": len(stations), "valid_windows": int(n_valid),
                  "exceed": {str(t): c for t, c in counts.items()}}, indent=1))
