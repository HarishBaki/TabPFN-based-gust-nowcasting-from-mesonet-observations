"""Overall-importance production SHAP: 480 frozen test cases at all 24 production leads.

Steps 11/35/71 are subset from the 5,000-case sample-sensitivity records; the other 21 leads are
computed one lead per job in restart-safe chunks. Every lead keeps a status.json so the two
execution machines (Chaos, DGX) can report which leads are complete; see slurm/run_shap_production.sh.

  --prepare        write and validate results/shap_production/manifest.json, then exit
  --from-anchor    subset the three anchor leads from the 5,000-case records
  --steps S [S..]  compute these leads
  --status         print and write results/shap_production/status.csv
  --split MACHINE  print the computed leads assigned to chaos or dgx (used by the orchestrator)
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import importlib.metadata
import json
import logging
import math
import os
import signal
import socket
import sys
import time
from pathlib import Path

import numpy as np

from gustnow.config import load_experiment, load_paths
from gustnow.shap_sensitivity import (
    atomic_savez,
    merge_sample_chunks,
    sha256_file,
    validate_sample_chunk,
    write_json_atomic,
)

PRODUCTION_STEPS = list(range(2, 72, 3))     # T+15 ... T+360 every 15 min
ANCHOR_STEPS = [11, 35, 71]                  # already explained for all 5,000 test cases
COMPUTED_STEPS = [step for step in PRODUCTION_STEPS if step not in ANCHOR_STEPS]
N_SAMPLES = 480
REPLICATE = 0                                # prespecified nested-design chain, not chosen from results
BUDGET = 2048
SEED = 0
CHUNK_SIZE = 96
N_FEATURES = 745
MACHINES = ("chaos", "dgx")
VERSIONED_PACKAGES = ("tabpfn", "tabpfn-extensions", "shapiq")
STATUS_FIELDS = ("lead_min", "step", "kind", "status", "machine", "host", "slurm_job_id",
                 "started_utc", "finished_utc", "elapsed_seconds", "error")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare", action="store_true")
    mode.add_argument("--from-anchor", action="store_true")
    mode.add_argument("--steps", type=int, nargs="+")
    mode.add_argument("--status", action="store_true")
    mode.add_argument("--split", choices=MACHINES)
    parser.add_argument("--max-chunks", type=int, help="stop after this many new chunks (smoke tests)")
    parser.add_argument("--paths", help="paths yaml (default: configs/paths.yaml)")
    return parser.parse_args(argv)


def lead_minutes(step: int) -> int:
    return (step + 1) * 5


def split_steps(steps: list[int], machine: str) -> list[int]:
    """Half of the leads per machine; Chaos takes the extra lead because it starts without queueing."""
    if machine not in MACHINES:
        raise ValueError(f"machine must be one of {MACHINES}")
    ordered = sorted(set(steps))
    n_chaos = math.ceil(len(ordered) / 2)
    return ordered[:n_chaos] if machine == "chaos" else ordered[n_chaos:]


def chunk_positions(n_samples: int, chunk_size: int) -> list[tuple[int, int]]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    return [(start, min(start + chunk_size, n_samples)) for start in range(0, n_samples, chunk_size)]


def step_dir(root: Path, step: int) -> Path:
    return root / f"step_{step:02d}"


def installed_versions() -> dict:
    return {name: importlib.metadata.version(name) for name in VERSIONED_PACKAGES}


def build_manifest(nested_path: Path, train_path: Path, test_path: Path) -> dict:
    with np.load(nested_path, allow_pickle=False) as nested:
        index = nested[f"sample_{N_SAMPLES:04d}"][REPLICATE].astype("int64")
    if len(np.unique(index)) != N_SAMPLES or not np.all(np.diff(index) > 0):
        raise ValueError("production indices must be unique and sorted")
    return {
        "schema_version": 1,
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "estimand": "overall importance", "case": "hybrid", "test": "test_2023",
        "steps": PRODUCTION_STEPS, "lead_minutes": [lead_minutes(s) for s in PRODUCTION_STEPS],
        "anchor_steps": ANCHOR_STEPS, "computed_steps": COMPUTED_STEPS,
        "budget": BUDGET, "seed": SEED, "n_samples": N_SAMPLES, "n_features": N_FEATURES,
        "sample_index": index.tolist(),
        "sample_source": {"file": "results/shap_sample_sensitivity/nested_samples.npz",
                          "key": f"sample_{N_SAMPLES:04d}", "replicate": REPLICATE,
                          "sha256": sha256_file(nested_path)},
        "chunk_size": CHUNK_SIZE,
        "chunks": [{"chunk_id": i, "start": a, "stop": b}
                   for i, (a, b) in enumerate(chunk_positions(N_SAMPLES, CHUNK_SIZE))],
        "input_sha256": {"train": sha256_file(train_path), "test_2023": sha256_file(test_path)},
        "versions": installed_versions(),
    }


def prepare_manifest(path: Path, manifest: dict) -> None:
    if path.exists():
        existing = json.loads(path.read_text())
        drop = lambda m: {key: value for key, value in m.items() if key != "created_utc"}
        if drop(existing) != drop(manifest):
            raise ValueError(f"existing manifest differs: {path}")
        logging.info("validated existing manifest %s", path)
    else:
        write_json_atomic(path, manifest)
        logging.info("wrote %s", path)


def validate_environment(manifest: dict, train_path: Path, test_path: Path) -> None:
    fingerprints = {"train": sha256_file(train_path), "test_2023": sha256_file(test_path)}
    if fingerprints != manifest["input_sha256"]:
        raise RuntimeError("dataset fingerprints differ from the frozen manifest")
    if installed_versions() != manifest["versions"]:
        raise RuntimeError(f"installed {installed_versions()} differ from manifest {manifest['versions']}")


def validate_production_file(path: Path, manifest: dict, step: int) -> None:
    """Raise unless `path` is a complete merged lead for this manifest."""
    n, f = manifest["n_samples"], manifest["n_features"]
    with np.load(path, allow_pickle=False) as data:
        shapes = {"values": (n, f), "baseline": (n,), "prediction": (n,),
                  "efficiency_residual": (n,), "sample_index": (n,), "feature_names": (f,)}
        for key, shape in shapes.items():
            if key not in data.files:
                raise ValueError(f"{path} is missing {key}")
            if data[key].shape != shape:
                raise ValueError(f"{path}: {key} has shape {data[key].shape}, expected {shape}")
        for key in ("values", "baseline", "prediction", "efficiency_residual"):
            if not np.isfinite(data[key]).all():
                raise ValueError(f"{path}: {key} contains non-finite values")
        expected = {"step": step, "lead_min": lead_minutes(step), "budget": manifest["budget"],
                    "seed": manifest["seed"]}
        for key, value in expected.items():
            if int(data[key]) != value:
                raise ValueError(f"{path}: {key}={int(data[key])}, expected {value}")
        if not np.array_equal(data["sample_index"], np.asarray(manifest["sample_index"])):
            raise ValueError(f"{path}: sample indices do not match the manifest")


def write_status(root: Path, step: int, kind: str, status: str, **fields) -> None:
    record = {"lead_min": lead_minutes(step), "step": step, "kind": kind, "status": status,
              "machine": os.environ.get("SHAP_MACHINE", ""), "host": socket.gethostname(),
              "slurm_job_id": os.environ.get("SLURM_JOB_ID", "")}
    path = step_dir(root, step) / "status.json"
    if path.exists():
        previous = json.loads(path.read_text())
        if previous.get("slurm_job_id") == record["slurm_job_id"]:
            record["started_utc"] = previous.get("started_utc", "")
    record.update(fields)
    write_json_atomic(path, record)


def collect_status(root: Path, manifest: dict) -> list[dict]:
    """One row per production lead. A lead is complete only if its merged file validates."""
    rows = []
    for step in manifest["steps"]:
        status_path = step_dir(root, step) / "status.json"
        record = json.loads(status_path.read_text()) if status_path.exists() else {}
        row = {key: record.get(key, "") for key in STATUS_FIELDS}
        row.update(lead_min=lead_minutes(step), step=step,
                   kind="anchor" if step in manifest["anchor_steps"] else "computed")
        merged = step_dir(root, step) / "merged.npz"
        try:
            validate_production_file(merged, manifest, step)
            row["status"] = "complete"
        except (OSError, ValueError, KeyError) as error:
            if merged.exists():
                row.update(status="invalid", error=str(error))
            elif row["status"] in ("", "complete"):
                row["status"] = "pending"
        rows.append(row)
    return rows


def write_status_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    with open(temporary, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=STATUS_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def subset_anchor(source: Path, out: Path, manifest: dict, step: int) -> None:
    """Write the production cases of a 5,000-case anchor record as a production lead file."""
    index = np.asarray(manifest["sample_index"])
    with np.load(source, allow_pickle=False) as data:
        position = np.searchsorted(data["sample_index"], index)
        if not np.array_equal(data["sample_index"][position], index):
            raise ValueError(f"{source} does not contain every production sample")
        if int(data["budget"]) != manifest["budget"] or int(data["seed"]) != manifest["seed"]:
            raise ValueError(f"{source} budget/seed differ from the manifest")
        arrays = {key: data[key][position] for key in
                  ("values", "baseline", "prediction", "efficiency_residual", "sample_index")}
        atomic_savez(out, **arrays, feature_names=data["feature_names"], step=step,
                     lead_min=lead_minutes(step), budget=manifest["budget"], seed=manifest["seed"],
                     source=str(source))
    validate_production_file(out, manifest, step)


def run_step(step, manifest, root, x_train, y_train, x_test, names, cfg, max_chunks=None) -> bool:
    """Compute one lead; return True when its merged file is complete."""
    from tabpfn_extensions.interpretability.shapiq import get_tabpfn_inf_explainer
    from gustnow.model import make_regressor

    start = time.time()
    write_status(root, step, "computed", "running",
                 started_utc=dt.datetime.now(dt.timezone.utc).isoformat())
    budget, seed = manifest["budget"], manifest["seed"]
    index = np.asarray(manifest["sample_index"])
    chunks = [index[c["start"]:c["stop"]] for c in manifest["chunks"]]
    logging.info("fitting step %d (T+%d min)", step, lead_minutes(step))
    model = make_regressor(cfg["model"], fit_mode="fit_with_cache", inference_config={"PASSTHROUGH_INF": True})
    model.fit(x_train, y_train[:, step].astype("float32"))
    model.executor_.keep_cache_on_device = True
    paths, new_chunks = [], 0
    for chunk_id, chunk in enumerate(chunks):
        out = step_dir(root, step) / "chunks" / f"chunk_{chunk_id:02d}.npz"
        paths.append(out)
        if out.exists():
            validate_sample_chunk(out, sample_index=chunk, n_features=len(names), step=step,
                                  budget=budget, seed=seed, chunk_id=chunk_id)
            logging.info("step %d chunk %d/%d valid; skipping", step, chunk_id + 1, len(chunks))
            continue
        if max_chunks is not None and new_chunks >= max_chunks:
            logging.info("step %d: stopping after %d new chunk(s) (--max-chunks)", step, new_chunks)
            write_status(root, step, "computed", "partial", elapsed_seconds=round(time.time() - start, 1))
            return False
        chunk_start = time.time()
        chunk_seed = seed + chunk_id
        explainer = get_tabpfn_inf_explainer(model, data=x_train, random_state=chunk_seed)
        values = np.zeros((len(chunk), len(names)), dtype="float32")
        baseline = np.zeros(len(chunk), dtype="float32")
        for local_i, sample_i in enumerate(chunk):
            iv = explainer.explain(x_test[sample_i], budget=budget)
            values[local_i] = iv.get_n_order_values(1)
            baseline[local_i] = iv.baseline_value
            if local_i == 0 or (local_i + 1) % 24 == 0:
                logging.info("step %d chunk %d/%d: %d/%d samples, %.0f s", step, chunk_id + 1,
                             len(chunks), local_i + 1, len(chunk), time.time() - chunk_start)
        prediction = np.asarray(model.predict(x_test[chunk]), dtype="float32")
        residual = prediction - (baseline + values.sum(axis=1))
        atomic_savez(out, values=values, baseline=baseline, prediction=prediction,
                     efficiency_residual=residual.astype("float32"), sample_index=chunk,
                     feature_names=names, step=step, lead_min=lead_minutes(step), budget=budget,
                     seed=seed, chunk_id=chunk_id, chunk_seed=chunk_seed)
        validate_sample_chunk(out, sample_index=chunk, n_features=len(names), step=step,
                              budget=budget, seed=seed, chunk_id=chunk_id)
        new_chunks += 1
        logging.info("wrote %s in %.0f s (%.2f s/sample)", out, time.time() - chunk_start,
                     (time.time() - chunk_start) / len(chunk))
    merged = step_dir(root, step) / "merged.npz"
    merge_sample_chunks(paths, merged, sample_index=chunks, n_features=len(names), step=step,
                        budget=budget, seed=seed)
    validate_production_file(merged, manifest, step)
    import torch
    write_status(root, step, "computed", "complete",
                 finished_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
                 elapsed_seconds=round(time.time() - start, 1), torch=torch.__version__,
                 gpu=torch.cuda.get_device_name() if torch.cuda.is_available() else "")
    logging.info("step %d complete in %.0f s -> %s", step, time.time() - start, merged)
    return True


def main(argv=None):
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.split:
        print(" ".join(str(lead_minutes(s)) for s in split_steps(COMPUTED_STEPS, args.split)))
        return

    from gustnow.dataset import dataset_file, load_dataset, validate_dataset_metadata
    from gustnow.features import build_design_matrix, feature_names

    paths = load_paths(args.paths)
    root = paths.results_dir / "shap_production"
    manifest_path = root / "manifest.json"
    train_path = dataset_file(paths.derived_dir, "train")
    test_path = dataset_file(paths.derived_dir, "test_2023")
    if args.prepare:
        prepare_manifest(manifest_path, build_manifest(
            paths.results_dir / "shap_sample_sensitivity" / "nested_samples.npz", train_path, test_path))
        validate_environment(json.loads(manifest_path.read_text()), train_path, test_path)
        return
    if not manifest_path.exists():
        raise FileNotFoundError(f"missing {manifest_path}; run with --prepare first")
    manifest = json.loads(manifest_path.read_text())

    if args.status:
        rows = collect_status(root, manifest)
        write_status_csv(root / "status.csv", rows)
        for row in rows:
            print(f"T+{row['lead_min']:>3}  step {row['step']:>2}  {row['kind']:<8} {row['status']:<9} "
                  f"{row['machine'] or '-':<6} {row['slurm_job_id'] or '-'}")
        done = sum(row["status"] == "complete" for row in rows)
        print(f"{done}/{len(rows)} complete -> {root / 'status.csv'}")
        return

    validate_environment(manifest, train_path, test_path)
    if args.from_anchor:
        for step in manifest["anchor_steps"]:
            source = paths.results_dir / "shap_sample_sensitivity" / f"step_{step:02d}" / "merged.npz"
            subset_anchor(source, step_dir(root, step) / "merged.npz", manifest, step)
            write_status(root, step, "anchor", "complete", source=str(source.relative_to(paths.results_dir)),
                         finished_utc=dt.datetime.now(dt.timezone.utc).isoformat())
            logging.info("step %d subset from %s", step, source)
        return

    unknown = sorted(set(args.steps) - set(manifest["computed_steps"]))
    if unknown:
        raise ValueError(f"steps {unknown} are not computed production leads")
    cfg = load_experiment()
    train, test = load_dataset(train_path), load_dataset(test_path)
    validate_dataset_metadata(train, cfg, "train")
    validate_dataset_metadata(test, cfg, "test")
    names = np.asarray(feature_names("hybrid"))
    x_train, _ = build_design_matrix(train["x_features"], train["x_static"], train["hrrr"], "hybrid")
    x_test, _ = build_design_matrix(test["x_features"], test["x_static"], test["hrrr"], "hybrid")

    # scancel and Slurm time limits send SIGTERM; turn it into an exception so the status is recorded.
    signal.signal(signal.SIGTERM, lambda signum, frame: sys.exit(128 + signum))
    for step in args.steps:
        merged = step_dir(root, step) / "merged.npz"
        try:
            validate_production_file(merged, manifest, step)
            logging.info("step %d already complete; skipping", step)
            continue
        except (OSError, ValueError, KeyError):
            pass
        try:
            run_step(step, manifest, root, x_train, train["y"], x_test, names, cfg, args.max_chunks)
        except BaseException as error:
            write_status(root, step, "computed", "failed", error=f"{type(error).__name__}: {error}",
                         finished_utc=dt.datetime.now(dt.timezone.utc).isoformat())
            raise


if __name__ == "__main__":
    main()
