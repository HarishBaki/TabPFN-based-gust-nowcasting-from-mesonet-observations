"""Run full-test SHAP at three leads in deterministic, restart-safe chunks."""

from __future__ import annotations

import argparse
import datetime as dt
import importlib.metadata
import json
import logging
import time
from pathlib import Path

import numpy as np

from gustnow.config import load_experiment, load_paths
from gustnow.dataset import dataset_file, load_dataset, validate_dataset_metadata
from gustnow.features import build_design_matrix, feature_names
from gustnow.model import make_regressor
from gustnow.shap_sensitivity import (
    atomic_savez,
    merge_sample_chunks,
    sha256_file,
    validate_sample_chunk,
    write_json_atomic,
)

DEFAULT_STEPS = [11, 35, 71]
DEFAULT_BUDGET = 2048
DEFAULT_SEED = 0
DEFAULT_CHUNK_SIZE = 100


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true", help="write and validate the manifest, then exit")
    parser.add_argument("--steps", type=int, nargs="+", default=DEFAULT_STEPS)
    parser.add_argument("--budget", type=int, default=DEFAULT_BUDGET)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE)
    parser.add_argument("--paths", help="paths yaml (default: configs/paths.yaml)")
    return parser.parse_args()


def chunk_indices(n_samples: int, chunk_size: int) -> list[np.ndarray]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    return [np.arange(start, min(start + chunk_size, n_samples), dtype="int64")
            for start in range(0, n_samples, chunk_size)]


def chunk_path(root: Path, step: int, chunk_id: int, index: np.ndarray) -> Path:
    return root / f"step_{step:02d}" / "chunks" / f"chunk_{chunk_id:03d}_{index[0]:04d}_{index[-1]:04d}.npz"


def build_manifest(cfg, train_path: Path, test_path: Path, test: dict, args) -> dict:
    chunks = chunk_indices(len(test["y"]), args.chunk_size)
    return {
        "schema_version": 1,
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "case": "hybrid", "test": "test_2023", "steps": args.steps,
        "lead_minutes": [(step + 1) * 5 for step in args.steps],
        "budget": args.budget, "seed": args.seed,
        "n_samples": len(test["y"]), "n_features": len(feature_names("hybrid")),
        "sample_index": list(range(len(test["y"]))), "chunk_size": args.chunk_size,
        "chunks": [{"chunk_id": i, "start": int(index[0]), "stop": int(index[-1]) + 1}
                   for i, index in enumerate(chunks)],
        "input_sha256": {"train": sha256_file(train_path), "test_2023": sha256_file(test_path)},
        "versions": {name: importlib.metadata.version(name) for name in
                     ("tabpfn", "tabpfn-extensions", "shapiq", "torch")},
        "lag_years": test["lag_years"].astype(int).tolist(),
        "sampling_policy": str(test["sampling_policy"].item()), "model": cfg["model"],
    }


def prepare_manifest(path: Path, manifest: dict) -> None:
    if path.exists():
        existing = json.loads(path.read_text())
        comparable = {key: value for key, value in manifest.items() if key != "created_utc"}
        old_comparable = {key: value for key, value in existing.items() if key != "created_utc"}
        if comparable != old_comparable:
            raise ValueError(f"existing manifest differs: {path}")
        logging.info("validated existing manifest %s", path)
    else:
        write_json_atomic(path, manifest)
        logging.info("wrote %s", path)


def validate_request(manifest: dict, args, train_path: Path, test_path: Path) -> None:
    for key, requested in (("budget", args.budget), ("seed", args.seed), ("chunk_size", args.chunk_size)):
        if manifest[key] != requested:
            raise ValueError(f"requested {key}={requested} differs from manifest {manifest[key]}")
    unknown = sorted(set(args.steps) - set(manifest["steps"]))
    if unknown:
        raise ValueError(f"steps {unknown} are not in the manifest")
    fingerprints = {"train": sha256_file(train_path), "test_2023": sha256_file(test_path)}
    if fingerprints != manifest["input_sha256"]:
        raise RuntimeError("dataset fingerprints differ from the frozen manifest")


def main():
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    paths, cfg = load_paths(args.paths), load_experiment()
    train_path, test_path = dataset_file(paths.derived_dir, "train"), dataset_file(paths.derived_dir, "test_2023")
    train, test = load_dataset(train_path), load_dataset(test_path)
    validate_dataset_metadata(train, cfg, "train")
    validate_dataset_metadata(test, cfg, "test")
    root = paths.results_dir / "shap_sample_sensitivity"
    manifest_path = root / "manifest.json"
    if args.prepare:
        prepare_manifest(manifest_path, build_manifest(cfg, train_path, test_path, test, args))
        return
    if not manifest_path.exists():
        raise FileNotFoundError(f"missing {manifest_path}; run with --prepare first")
    manifest = json.loads(manifest_path.read_text())
    validate_request(manifest, args, train_path, test_path)
    indices = chunk_indices(manifest["n_samples"], manifest["chunk_size"])
    names = np.asarray(feature_names("hybrid"))
    x_train, _ = build_design_matrix(train["x_features"], train["x_static"], train["hrrr"], "hybrid")
    x_test, _ = build_design_matrix(test["x_features"], test["x_static"], test["hrrr"], "hybrid")

    from tabpfn_extensions.interpretability.shapiq import get_tabpfn_inf_explainer

    for step in args.steps:
        run_start = time.time()
        logging.info("fitting step %d (T+%d min)", step, (step + 1) * 5)
        model = make_regressor(cfg["model"], fit_mode="fit_with_cache", inference_config={"PASSTHROUGH_INF": True})
        model.fit(x_train, train["y"][:, step].astype("float32"))
        model.executor_.keep_cache_on_device = True
        paths_for_step = []
        for chunk_id, index in enumerate(indices):
            out = chunk_path(root, step, chunk_id, index)
            paths_for_step.append(out)
            if out.exists():
                validate_sample_chunk(out, sample_index=index, n_features=len(names), step=step,
                                      budget=args.budget, seed=args.seed, chunk_id=chunk_id)
                logging.info("step %d chunk %d/%d valid; skipping", step, chunk_id + 1, len(indices))
                continue
            chunk_start = time.time()
            chunk_seed = args.seed + chunk_id
            explainer = get_tabpfn_inf_explainer(model, data=x_train, random_state=chunk_seed)
            values = np.zeros((len(index), len(names)), dtype="float32")
            baseline = np.zeros(len(index), dtype="float32")
            for local_i, sample_i in enumerate(index):
                iv = explainer.explain(x_test[sample_i], budget=args.budget)
                values[local_i] = iv.get_n_order_values(1)
                baseline[local_i] = iv.baseline_value
                if local_i == 0 or (local_i + 1) % 20 == 0:
                    logging.info("step %d chunk %d/%d: %d/%d samples, %.0f s", step, chunk_id + 1,
                                 len(indices), local_i + 1, len(index), time.time() - chunk_start)
            prediction = np.asarray(model.predict(x_test[index]), dtype="float32")
            residual = prediction - (baseline + values.sum(axis=1))
            atomic_savez(out, values=values, baseline=baseline, prediction=prediction,
                         efficiency_residual=residual.astype("float32"), sample_index=index,
                         feature_names=names, step=step, lead_min=(step + 1) * 5, budget=args.budget,
                         seed=args.seed, chunk_id=chunk_id, chunk_seed=chunk_seed)
            validate_sample_chunk(out, sample_index=index, n_features=len(names), step=step,
                                  budget=args.budget, seed=args.seed, chunk_id=chunk_id)
            logging.info("wrote %s in %.0f s", out, time.time() - chunk_start)
        merged = root / f"step_{step:02d}" / "merged.npz"
        merge_sample_chunks(paths_for_step, merged, sample_index=indices, n_features=len(names),
                            step=step, budget=args.budget, seed=args.seed)
        write_json_atomic(root / f"step_{step:02d}" / "run_summary.json", {
            "step": step, "lead_min": (step + 1) * 5, "budget": args.budget, "seed": args.seed,
            "n_samples": manifest["n_samples"], "n_features": manifest["n_features"],
            "chunks": len(indices), "elapsed_seconds": time.time() - run_start,
            "slurm_job_id": __import__("os").environ.get("SLURM_JOB_ID"), "status": "complete",
        })
        logging.info("step %d complete in %.0f s -> %s", step, time.time() - run_start, merged)


if __name__ == "__main__":
    main()
