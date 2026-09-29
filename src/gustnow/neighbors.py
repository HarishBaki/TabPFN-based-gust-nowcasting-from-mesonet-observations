"""Neighbour-station selection: distance ranking (for HRRR) and lag-correlation ranking (for NYSM)."""

from __future__ import annotations

import numpy as np


def build_site_neighbor_map(stations, lat, lon) -> dict[str, np.ndarray]:
    """For every station, all station ids ordered by lat/lon distance (the station itself first)."""
    stations_np, lat_np, lon_np = np.array(stations), np.array(lat), np.array(lon)
    neighbor_map = {}
    for i, site in enumerate(stations):
        d2 = (lat[i] - lat_np) ** 2 + (lon[i] - lon_np) ** 2
        neighbor_map[site] = stations_np[np.argsort(d2)]
    return neighbor_map


def select_correlated_sites(cross_lag_matrix, target_index: int, counts=(6, 5, 5, 5)) -> np.ndarray:
    """Pick neighbours by lag correlation with the target, one lag window at a time.

    From window k take the counts[k] highest-correlated stations not already picked,
    highest first. Returns indices into the correlation matrices' station order;
    the first pick is normally the target itself.
    """
    picked = np.array([], dtype=np.int32)
    for matrix, n in zip(cross_lag_matrix, counts):
        order = np.argsort(matrix[:, target_index])
        available = order[~np.isin(order, picked)]
        picked = np.concatenate((picked, available[-n:][::-1]))
    return picked


def select_distance_sites(lat, lon, target_index: int, n_neighbors: int = 20) -> np.ndarray:
    """The target plus its `n_neighbors` nearest stations, nearest first."""
    lat, lon = np.asarray(lat), np.asarray(lon)
    dist = ((lat - lat[target_index]) ** 2 + (lon - lon[target_index]) ** 2) ** 0.5
    return np.argsort(dist)[: n_neighbors + 1]
