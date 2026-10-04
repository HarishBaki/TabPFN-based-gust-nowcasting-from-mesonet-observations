"""Draw the training set (2021-2022), test set (2023) and case-study samples into derived/datasets/."""

import argparse
import logging

from gustnow.config import load_experiment, load_paths
from gustnow.dataset import (build_case_study, build_test_set, build_training_set, dataset_file,
                             dataset_metadata, make_builder, save_dataset)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paths", help="paths yaml (default: configs/paths.yaml)")
    parser.add_argument("--which", nargs="+", default=["train", "test", "case"], choices=["train", "test", "case"])
    parser.add_argument("--skip-stale-hrrr", action="store_true",
                        help="case studies: skip stations with missing HRRR files instead of reusing "
                             "the previous station's forecasts (the published behaviour)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    paths, cfg = load_paths(args.paths), load_experiment()
    builder = make_builder(paths, cfg)

    if "train" in args.which:
        data, bin_sizes = build_training_set(builder, paths, cfg)
        save_dataset(dataset_file(paths.derived_dir, "train"), data, bin_sizes=bin_sizes,
                     **dataset_metadata(cfg, "train"))
    if "test" in args.which:
        data, bin_sizes = build_test_set(builder, cfg)
        save_dataset(dataset_file(paths.derived_dir, "test_2023"), data, bin_sizes=bin_sizes,
                     **dataset_metadata(cfg, "test"))
    if "case" in args.which:
        for name, t_starts in cfg["case_studies"].items():
            data = build_case_study(builder, t_starts, reuse_stale_hrrr=not args.skip_stale_hrrr)
            save_dataset(dataset_file(paths.derived_dir, f"case_{name}"), data, **dataset_metadata(cfg, "case"))


if __name__ == "__main__":
    main()
