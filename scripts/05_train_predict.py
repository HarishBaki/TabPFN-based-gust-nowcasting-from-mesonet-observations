"""Fit one TabPFN model per lead time on the training set and predict a test set.

Writes results/<case>__<test>/metrics.csv and predictions.npz.
"""

import argparse
import json
import logging

import numpy as np

from gustnow.config import load_experiment, load_paths
from gustnow.dataset import dataset_file, load_dataset, validate_dataset_metadata
from gustnow.features import CASES, build_design_matrix, persistence
from gustnow.metrics import hrrr_target_series, metrics_table
from gustnow.model import QUANTILES, fit_predict_direct


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", required=True, choices=list(CASES))
    parser.add_argument("--test", default="test_2023",
                        help="dataset name in data/derived/datasets (e.g. case_20230326_0000)")
    parser.add_argument("--keep-distribution", action="store_true",
                        help="also save the full predictive distribution (logits + borders); large for big test sets")
    parser.add_argument("--steps", type=int, nargs="+", help="lead-time step indices (default: all)")
    parser.add_argument("--paths", help="paths yaml (default: configs/paths.yaml)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    paths, cfg = load_paths(args.paths), load_experiment()
    train = load_dataset(dataset_file(paths.derived_dir, "train"))
    test = load_dataset(dataset_file(paths.derived_dir, args.test))
    validate_dataset_metadata(train, cfg, "train")
    validate_dataset_metadata(test, cfg, "case" if args.test.startswith("case_") else "test")
    steps = args.steps or list(range(cfg["horizon_len"]))

    x_train, _ = build_design_matrix(train["x_features"], train["x_static"], train["hrrr"], args.case)
    x_test, compressed_test = build_design_matrix(test["x_features"], test["x_static"], test["hrrr"], args.case)
    y_train = train["y"].astype("float32")
    y_test = test["y"].astype("float32")
    logging.info("case %s (%s): train %s, test %s", args.case, CASES[args.case], x_train.shape, x_test.shape)

    pred = fit_predict_direct(x_train, y_train, x_test, steps, cfg["model"], keep_distribution=args.keep_distribution)

    out_dir = paths.results_dir / f"{args.case}__{args.test}"
    out_dir.mkdir(parents=True, exist_ok=True)
    pers = persistence(compressed_test)
    hrrr_target = hrrr_target_series(test["hrrr"])
    metrics_table(y_test, pred["mean"], pers, hrrr_target, steps).to_csv(out_dir / "metrics.csv", index=False)
    np.savez_compressed(
        out_dir / "predictions.npz", **pred, steps=np.array(steps), quantile_levels=QUANTILES,
        y=y_test, persistence=pers, hrrr_target=hrrr_target, sites=test["sites"], x_static=test["x_static"],
    )
    (out_dir / "run.json").write_text(json.dumps({"case": args.case, "test": args.test, "steps": steps, "config": cfg}, indent=2, default=str))
    logging.info("wrote %s", out_dir)


if __name__ == "__main__":
    main()
