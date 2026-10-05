"""Prepare or run the frozen OddSHAP budget-sensitivity experiment.

Run ``--prepare`` once to write the manifest, then run disjoint lead-time steps on separate GPUs.
One fitted TabPFN model is reused across every budget and estimator seed for each lead.
"""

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
    sha256_file,
    stratified_sample_indices,
    validate_sensitivity_file,
    write_json_atomic,
)

DEFAULT_STEPS = [11, 35, 71]
DEFAULT_BUDGETS = [512, 1024, 2048]
DEFAULT_SEEDS = [0, 1, 2]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true", help="write and validate the frozen manifest, then exit")
    parser.add_argument("--steps", type=int, nargs="+", default=DEFAULT_STEPS)
    parser.add_argument("--budgets", type=int, nargs="+", default=DEFAULT_BUDGETS)
    parser.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    parser.add_argument("--n-samples", type=int, default=50)
    parser.add_argument("--sample-seed", type=int, default=0)
    parser.add_argument("--paths", help="paths yaml (default: configs/paths.yaml)")
    return parser.parse_args()


def manifest_path(results_dir: Path) -> Path:
    return results_dir / "shap_sensitivity" / "manifest.json"


def build_manifest(paths, cfg, args, train_path: Path, test_path: Path, test: dict) -> dict:
    sample_index, stratum = stratified_sample_indices(test["x_static"], args.n_samples, args.sample_seed)
    unique, counts = np.unique(stratum, return_counts=True)
    return {
        "schema_version": 1,
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "case": "hybrid",
        "test": "test_2023",
        "steps": args.steps,
        "lead_minutes": [(step + 1) * 5 for step in args.steps],
        "budgets": args.budgets,
        "seeds": args.seeds,
        "n_samples": args.n_samples,
        "sample_seed": args.sample_seed,
        "sample_index": sample_index.tolist(),
        "stratum": stratum.tolist(),
        "stratum_counts": dict(zip(unique.tolist(), counts.tolist())),
        "n_features": len(feature_names("hybrid")),
        "input_sha256": {"train": sha256_file(train_path), "test_2023": sha256_file(test_path)},
        "versions": {name: importlib.metadata.version(name) for name in
                     ("tabpfn", "tabpfn-extensions", "shapiq", "torch")},
        "lag_years": test["lag_years"].astype(int).tolist(),
        "sampling_policy": str(test["sampling_policy"].item()),
        "model": cfg["model"],
    }


def load_frozen_manifest(path: Path, args) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"missing {path}; run this script with --prepare first")
    manifest = json.loads(path.read_text())
    requested = {"budgets": args.budgets, "seeds": args.seeds, "n_samples": args.n_samples,
                 "sample_seed": args.sample_seed}
    for key, value in requested.items():
        if manifest[key] != value:
            raise ValueError(f"requested {key}={value} differs from frozen manifest {manifest[key]}")
    unknown = sorted(set(args.steps) - set(manifest["steps"]))
    if unknown:
        raise ValueError(f"steps {unknown} are not in the frozen manifest")
    return manifest


def main():
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    paths, cfg = load_paths(args.paths), load_experiment()
    train_path = dataset_file(paths.derived_dir, "train")
    test_path = dataset_file(paths.derived_dir, "test_2023")
    train, test = load_dataset(train_path), load_dataset(test_path)
    validate_dataset_metadata(train, cfg, "train")
    validate_dataset_metadata(test, cfg, "test")
    out_root = paths.results_dir / "shap_sensitivity"
    frozen_path = manifest_path(paths.results_dir)

    if args.prepare:
        manifest = build_manifest(paths, cfg, args, train_path, test_path, test)
        if frozen_path.exists():
            existing = json.loads(frozen_path.read_text())
            comparable = {k: v for k, v in manifest.items() if k != "created_utc"}
            existing_comparable = {k: v for k, v in existing.items() if k != "created_utc"}
            if comparable != existing_comparable:
                raise ValueError(f"existing manifest differs: {frozen_path}")
            logging.info("validated existing manifest %s", frozen_path)
        else:
            write_json_atomic(frozen_path, manifest)
            logging.info("wrote %s", frozen_path)
        return

    manifest = load_frozen_manifest(frozen_path, args)
    if manifest["input_sha256"] != {"train": sha256_file(train_path), "test_2023": sha256_file(test_path)}:
        raise RuntimeError("dataset fingerprints differ from the frozen manifest")
    sample_index = np.asarray(manifest["sample_index"], dtype="int64")
    stratum = np.asarray(manifest["stratum"])
    x_train, _ = build_design_matrix(train["x_features"], train["x_static"], train["hrrr"], "hybrid")
    x_test, _ = build_design_matrix(test["x_features"], test["x_static"], test["hrrr"], "hybrid")
    x_explain = x_test[sample_index]
    names = np.asarray(feature_names("hybrid"))

    from tabpfn_extensions.interpretability.shapiq import get_tabpfn_inf_explainer

    for step in args.steps:
        start = time.time()
        logging.info("fitting step %d (T+%d min)", step, (step + 1) * 5)
        model = make_regressor(cfg["model"], fit_mode="fit_with_cache", inference_config={"PASSTHROUGH_INF": True})
        model.fit(x_train, train["y"][:, step].astype("float32"))
        model.executor_.keep_cache_on_device = True
        prediction = np.asarray(model.predict(x_explain), dtype="float32")

        for budget in args.budgets:
            for seed in args.seeds:
                out = out_root / f"step_{step:02d}" / f"budget_{budget:04d}_seed_{seed}.npz"
                if out.exists():
                    validate_sensitivity_file(out, n_samples=len(sample_index), n_features=len(names),
                                              step=step, budget=budget, seed=seed,
                                              sample_index=sample_index)
                    logging.info("validated existing %s", out)
                    continue
                explainer = get_tabpfn_inf_explainer(model, data=x_train, random_state=seed)
                values = np.zeros((len(sample_index), len(names)), dtype="float32")
                baseline = np.zeros(len(sample_index), dtype="float32")
                combo_start = time.time()
                for i, x in enumerate(x_explain):
                    iv = explainer.explain(x, budget=budget)
                    values[i] = iv.get_n_order_values(1)
                    baseline[i] = iv.baseline_value
                    if i == 0 or (i + 1) % 10 == 0:
                        logging.info("step %d budget %d seed %d: %d/%d samples, %.0f s",
                                     step, budget, seed, i + 1, len(sample_index), time.time() - combo_start)
                residual = prediction - (baseline + values.sum(axis=1))
                atomic_savez(out, values=values, baseline=baseline, prediction=prediction,
                             efficiency_residual=residual.astype("float32"), sample_index=sample_index,
                             feature_names=names, stratum=stratum, step=step, lead_min=(step + 1) * 5,
                             budget=budget, seed=seed)
                validate_sensitivity_file(out, n_samples=len(sample_index), n_features=len(names),
                                          step=step, budget=budget, seed=seed, sample_index=sample_index)
                logging.info("wrote %s", out)
        logging.info("step %d complete in %.0f s", step, time.time() - start)


if __name__ == "__main__":
    main()
