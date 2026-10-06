"""Reproducible sampling and restart-safe files for SHAP sensitivity experiments."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path

import numpy as np


SEASONS = np.array(("DJF", "MAM", "JJA", "SON"))
UTC_BINS = np.array(("UTC00_05", "UTC06_11", "UTC12_17", "UTC18_23"))


def temporal_strata(x_static: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Recover 2023 day/hour and broad strata from the saved cyclic time encodings."""
    if x_static.ndim != 2 or x_static.shape[1] < 6:
        raise ValueError("x_static must have shape (samples, >=6)")
    day_angle = np.mod(np.arctan2(x_static[:, 3], x_static[:, 2]), 2 * np.pi)
    hour_angle = np.mod(np.arctan2(x_static[:, 5], x_static[:, 4]), 2 * np.pi)
    day_of_year = np.rint(day_angle / (2 * np.pi) * 365).astype(int)
    day_of_year[day_of_year == 0] = 365
    hour_utc = np.rint(hour_angle / (2 * np.pi) * 24).astype(int) % 24

    # Non-leap-year 2023 boundaries: Mar 1, Jun 1, Sep 1, Dec 1.
    season_index = np.select(
        ((day_of_year >= 60) & (day_of_year < 152),
         (day_of_year >= 152) & (day_of_year < 244),
         (day_of_year >= 244) & (day_of_year < 335)),
        (1, 2, 3), default=0,
    )
    return day_of_year, hour_utc, SEASONS[season_index], UTC_BINS[hour_utc // 6]


def stratified_sample_indices(x_static: np.ndarray, n_samples: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Round-robin sample across season x six-hour UTC strata."""
    if not 0 < n_samples <= len(x_static):
        raise ValueError("n_samples must be between 1 and the dataset size")
    _, _, season, utc_bin = temporal_strata(x_static)
    labels = np.char.add(np.char.add(season, "__"), utc_bin)
    rng = np.random.default_rng(seed)
    groups = []
    for label in sorted(np.unique(labels)):
        members = np.flatnonzero(labels == label)
        groups.append((label, rng.permutation(members).tolist()))
    selected = []
    while len(selected) < n_samples:
        advanced = False
        for _, members in groups:
            if members and len(selected) < n_samples:
                selected.append(members.pop())
                advanced = True
        if not advanced:
            raise RuntimeError("stratified sampling exhausted the test set")
    index = np.sort(np.asarray(selected, dtype="int64"))
    return index, labels[index]


def nested_proportional_indices(labels: np.ndarray, sample_sizes: list[int] | tuple[int, ...],
                                n_replicates: int = 100, seed: int = 0) -> dict[int, np.ndarray]:
    """Return reproducible nested, proportionally allocated stratified samples.

    The smallest subset contains at least one member of every stratum. Larger subsets retain all
    earlier members and add cases to the strata furthest below their full-population proportions.
    Rows of each returned array are independent replicate chains; columns contain sorted indices.
    """
    labels = np.asarray(labels)
    sizes = tuple(int(size) for size in sample_sizes)
    if labels.ndim != 1 or len(labels) == 0:
        raise ValueError("labels must be a non-empty one-dimensional array")
    if not sizes or any(size <= 0 or size > len(labels) for size in sizes):
        raise ValueError("sample sizes must be between 1 and the population size")
    if tuple(sorted(set(sizes))) != sizes:
        raise ValueError("sample sizes must be unique and increasing")
    if n_replicates <= 0:
        raise ValueError("n_replicates must be positive")

    unique = np.unique(labels)
    members = [np.flatnonzero(labels == label) for label in unique]
    counts = np.asarray([len(group) for group in members], dtype="int64")
    if sizes[0] < len(unique):
        raise ValueError("the smallest sample must contain at least one case per stratum")
    proportions = counts / counts.sum()

    # Quotas are shared across replicates; only the within-stratum permutations change.
    quotas_by_size = {}
    quota = np.ones(len(unique), dtype="int64")
    for size in sizes:
        while quota.sum() < size:
            available = quota < counts
            deficit = size * proportions - quota
            deficit[~available] = -np.inf
            quota[int(np.argmax(deficit))] += 1
        quotas_by_size[size] = quota.copy()

    result = {size: np.empty((n_replicates, size), dtype="int64") for size in sizes}
    for replicate in range(n_replicates):
        rng = np.random.default_rng(seed + replicate)
        permutations = [rng.permutation(group) for group in members]
        for size in sizes:
            selected = np.concatenate([order[:n] for order, n in zip(permutations, quotas_by_size[size])])
            result[size][replicate] = np.sort(selected)
    return result


def top_feature_indices(importance: np.ndarray, n_top: int = 10) -> np.ndarray:
    """Indices of the largest feature importances in descending order."""
    importance = np.asarray(importance)
    if importance.ndim != 1 or not 0 < n_top <= len(importance):
        raise ValueError("n_top must be valid for a one-dimensional importance vector")
    return np.argsort(importance, kind="stable")[-n_top:][::-1]


def grouped_top_importance(importance: np.ndarray, categories: np.ndarray,
                           top_k: int = 5) -> dict[str, float]:
    """Mean of the top-k feature importances within each predictor category."""
    importance, categories = np.asarray(importance), np.asarray(categories)
    if importance.ndim != 1 or categories.shape != importance.shape:
        raise ValueError("importance and categories must be aligned one-dimensional arrays")
    result = {}
    for category in sorted(np.unique(categories)):
        values = importance[categories == category]
        if len(values) == 0:
            raise ValueError(f"category {category!r} has no features")
        result[str(category)] = float(np.sort(values)[-top_k:].mean())
    return result


def sha256_file(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_savez(path: str | Path, **arrays) -> None:
    """Write a compressed NumPy archive atomically in its destination directory."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False) as handle:
            temporary = Path(handle.name)
            np.savez_compressed(handle, **arrays)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def validate_sensitivity_file(path: str | Path, *, n_samples: int, n_features: int,
                              step: int, budget: int, seed: int,
                              sample_index: np.ndarray) -> None:
    """Raise if a sensitivity archive is incomplete, corrupt, or from another run."""
    required = {"values", "baseline", "prediction", "sample_index", "feature_names", "stratum",
                "step", "lead_min", "budget", "seed", "efficiency_residual"}
    with np.load(path, allow_pickle=False) as data:
        missing = required - set(data.files)
        if missing:
            raise ValueError(f"{path} is missing {sorted(missing)}")
        expected_shapes = {
            "values": (n_samples, n_features), "baseline": (n_samples,),
            "prediction": (n_samples,), "efficiency_residual": (n_samples,),
            "sample_index": (n_samples,), "feature_names": (n_features,), "stratum": (n_samples,),
        }
        for key, shape in expected_shapes.items():
            if data[key].shape != shape:
                raise ValueError(f"{path}: {key} has shape {data[key].shape}, expected {shape}")
        for key in ("values", "baseline", "prediction", "efficiency_residual"):
            if not np.isfinite(data[key]).all():
                raise ValueError(f"{path}: {key} contains non-finite values")
        scalar_expected = {"step": step, "lead_min": (step + 1) * 5, "budget": budget, "seed": seed}
        for key, expected in scalar_expected.items():
            if int(data[key]) != expected:
                raise ValueError(f"{path}: {key}={int(data[key])}, expected {expected}")
        if not np.array_equal(data["sample_index"], sample_index):
            raise ValueError(f"{path}: sample indices do not match the frozen manifest")


def validate_sample_chunk(path: str | Path, *, sample_index: np.ndarray, n_features: int,
                          step: int, budget: int, seed: int, chunk_id: int) -> None:
    """Validate one independently seeded, restart-safe full-test chunk."""
    required = {"values", "baseline", "prediction", "efficiency_residual", "sample_index",
                "feature_names", "step", "lead_min", "budget", "seed", "chunk_id", "chunk_seed"}
    with np.load(path, allow_pickle=False) as data:
        missing = required - set(data.files)
        if missing:
            raise ValueError(f"{path} is missing {sorted(missing)}")
        n_samples = len(sample_index)
        expected_shapes = {
            "values": (n_samples, n_features), "baseline": (n_samples,),
            "prediction": (n_samples,), "efficiency_residual": (n_samples,),
            "sample_index": (n_samples,), "feature_names": (n_features,),
        }
        for key, shape in expected_shapes.items():
            if data[key].shape != shape:
                raise ValueError(f"{path}: {key} has shape {data[key].shape}, expected {shape}")
        for key in ("values", "baseline", "prediction", "efficiency_residual"):
            if not np.isfinite(data[key]).all():
                raise ValueError(f"{path}: {key} contains non-finite values")
        expected_scalars = {
            "step": step, "lead_min": (step + 1) * 5, "budget": budget,
            "seed": seed, "chunk_id": chunk_id, "chunk_seed": seed + chunk_id,
        }
        for key, expected in expected_scalars.items():
            if int(data[key]) != expected:
                raise ValueError(f"{path}: {key}={int(data[key])}, expected {expected}")
        if not np.array_equal(data["sample_index"], sample_index):
            raise ValueError(f"{path}: sample indices do not match the manifest chunk")


def merge_sample_chunks(chunk_paths: list[Path], out: str | Path, *, sample_index: np.ndarray,
                        n_features: int, step: int, budget: int, seed: int) -> None:
    """Validate and merge ordered full-test chunks into one atomic archive."""
    arrays = {key: [] for key in ("values", "baseline", "prediction", "efficiency_residual", "sample_index")}
    names = None
    for chunk_id, (path, expected_index) in enumerate(zip(chunk_paths, sample_index, strict=True)):
        validate_sample_chunk(path, sample_index=expected_index, n_features=n_features, step=step,
                              budget=budget, seed=seed, chunk_id=chunk_id)
        with np.load(path, allow_pickle=False) as data:
            for key in arrays:
                arrays[key].append(data[key])
            if names is None:
                names = data["feature_names"]
            elif not np.array_equal(names, data["feature_names"]):
                raise ValueError(f"{path}: feature names differ between chunks")
    merged = {key: np.concatenate(parts, axis=0) for key, parts in arrays.items()}
    expected_full_index = np.concatenate(sample_index)
    if not np.array_equal(merged["sample_index"], expected_full_index):
        raise ValueError("merged sample indices are not ordered as expected")
    atomic_savez(out, **merged, feature_names=names, step=step, lead_min=(step + 1) * 5,
                 budget=budget, seed=seed)


def write_json_atomic(path: str | Path, value: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)
