import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from gustnow.shap_sensitivity import atomic_savez


SCRIPT = Path(__file__).parents[1] / "scripts" / "10_shap_production.py"
SPEC = importlib.util.spec_from_file_location("shap_production_runner", SCRIPT)
RUNNER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(RUNNER)


def small_manifest(index):
    return {"steps": [2, 11, 14], "anchor_steps": [11], "computed_steps": [2, 14],
            "budget": 2048, "seed": 0, "n_samples": len(index), "n_features": 3,
            "sample_index": list(map(int, index))}


def write_record(path, index, step, names=("a", "b", "c")):
    values = np.arange(len(index) * len(names), dtype="float32").reshape(len(index), len(names))
    atomic_savez(path, values=values, baseline=np.zeros(len(index), dtype="float32"),
                 prediction=values.sum(axis=1), efficiency_residual=np.zeros(len(index), dtype="float32"),
                 sample_index=np.asarray(index, dtype="int64"), feature_names=np.asarray(names),
                 step=step, lead_min=(step + 1) * 5, budget=2048, seed=0)


def test_production_leads():
    assert len(RUNNER.PRODUCTION_STEPS) == 24
    assert set(RUNNER.ANCHOR_STEPS) <= set(RUNNER.PRODUCTION_STEPS)
    assert len(RUNNER.COMPUTED_STEPS) == 21
    assert [RUNNER.lead_minutes(s) for s in RUNNER.PRODUCTION_STEPS] == list(range(15, 361, 15))


def test_split_is_half_disjoint_and_complete():
    chaos = RUNNER.split_steps(RUNNER.COMPUTED_STEPS, "chaos")
    dgx = RUNNER.split_steps(RUNNER.COMPUTED_STEPS, "dgx")
    assert (len(chaos), len(dgx)) == (11, 10)
    assert not set(chaos) & set(dgx)
    assert sorted(chaos + dgx) == RUNNER.COMPUTED_STEPS
    with pytest.raises(ValueError):
        RUNNER.split_steps(RUNNER.COMPUTED_STEPS, "laptop")


def test_chunk_positions():
    assert RUNNER.chunk_positions(480, 96) == [(0, 96), (96, 192), (192, 288), (288, 384), (384, 480)]


def test_anchor_subset(tmp_path):
    full = np.arange(20)
    source = tmp_path / "anchor.npz"
    write_record(source, full, step=11)
    index = np.array([1, 4, 9, 17])
    manifest = small_manifest(index)
    out = tmp_path / "step_11" / "merged.npz"
    RUNNER.subset_anchor(source, out, manifest, 11)
    with np.load(source) as src, np.load(out) as sub:
        np.testing.assert_array_equal(sub["values"], src["values"][index])
        np.testing.assert_array_equal(sub["sample_index"], index)


def test_status_requires_valid_merged_file(tmp_path, monkeypatch):
    monkeypatch.setenv("SHAP_MACHINE", "dgx")
    monkeypatch.setenv("SLURM_JOB_ID", "77")
    index = np.array([0, 3, 5])
    manifest = small_manifest(index)
    write_record(tmp_path / "step_02" / "merged.npz", index, step=2)
    RUNNER.write_status(tmp_path, 2, "computed", "complete")
    RUNNER.write_status(tmp_path, 14, "computed", "running")
    write_record(tmp_path / "step_11" / "merged.npz", np.array([0, 3, 6]), step=11)  # wrong samples
    rows = {row["step"]: row for row in RUNNER.collect_status(tmp_path, manifest)}
    assert rows[2]["status"] == "complete" and rows[2]["machine"] == "dgx"
    assert rows[2]["slurm_job_id"] == "77"
    assert rows[11]["status"] == "invalid" and rows[11]["kind"] == "anchor"
    assert rows[14]["status"] == "running"
    RUNNER.write_status_csv(tmp_path / "status.csv", list(rows.values()))
    assert (tmp_path / "status.csv").read_text().splitlines()[0].startswith("lead_min,step,kind,status")


def test_status_marks_missing_lead_pending(tmp_path):
    manifest = small_manifest(np.array([0, 1]))
    (tmp_path / "step_14").mkdir()
    (tmp_path / "step_14" / "status.json").write_text(json.dumps({"status": "complete"}))
    rows = {row["step"]: row for row in RUNNER.collect_status(tmp_path, manifest)}
    assert rows[2]["status"] == "pending"
    assert rows[14]["status"] == "pending"   # claimed complete but no merged file
