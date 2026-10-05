import importlib.util
from pathlib import Path

import numpy as np
import pytest

from gustnow.shap_sensitivity import atomic_savez, merge_sample_chunks, validate_sample_chunk


SCRIPT = Path(__file__).parents[1] / "scripts" / "08_shap_sample_sensitivity.py"
SPEC = importlib.util.spec_from_file_location("shap_sample_runner", SCRIPT)
RUNNER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(RUNNER)


def write_chunk(path, index, chunk_id, names):
    values = np.full((len(index), len(names)), chunk_id + 1, dtype="float32")
    baseline = np.ones(len(index), dtype="float32")
    prediction = baseline + values.sum(axis=1)
    atomic_savez(path, values=values, baseline=baseline, prediction=prediction,
                 efficiency_residual=np.zeros(len(index), dtype="float32"), sample_index=index,
                 feature_names=names, step=11, lead_min=60, budget=2048, seed=0,
                 chunk_id=chunk_id, chunk_seed=chunk_id)


def test_chunk_indices():
    chunks = RUNNER.chunk_indices(205, 100)
    assert [len(chunk) for chunk in chunks] == [100, 100, 5]
    np.testing.assert_array_equal(np.concatenate(chunks), np.arange(205))
    with pytest.raises(ValueError, match="positive"):
        RUNNER.chunk_indices(10, 0)


def test_validate_and_merge_chunks(tmp_path):
    names = np.array(["a", "b", "c"])
    indices = [np.arange(0, 2), np.arange(2, 5)]
    paths = []
    for chunk_id, index in enumerate(indices):
        path = tmp_path / f"chunk_{chunk_id}.npz"
        write_chunk(path, index, chunk_id, names)
        validate_sample_chunk(path, sample_index=index, n_features=3, step=11, budget=2048,
                              seed=0, chunk_id=chunk_id)
        paths.append(path)
    out = tmp_path / "merged.npz"
    merge_sample_chunks(paths, out, sample_index=indices, n_features=3, step=11, budget=2048, seed=0)
    with np.load(out) as merged:
        assert merged["values"].shape == (5, 3)
        np.testing.assert_array_equal(merged["sample_index"], np.arange(5))
        np.testing.assert_array_equal(merged["feature_names"], names)
