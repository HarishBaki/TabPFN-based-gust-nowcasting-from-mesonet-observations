"""Draw training, test and case-study samples into data/derived/datasets/."""

import argparse
import logging

from gustnow.config import load_experiment, load_paths
from gustnow.dataset import (build_case_study, build_test_set, build_training_set, dataset_file,
                             dataset_metadata, gust_threshold_name, make_builder, save_dataset)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paths", help="paths yaml (default: configs/paths.yaml)")
    parser.add_argument("--which", nargs="+", default=["train", "test", "case"], choices=["train", "test", "case"])
    parser.add_argument("--skip-stale-hrrr", action="store_true",
                        help="case studies: skip stations with missing HRRR files instead of reusing "
                             "the previous station's forecasts (the published behaviour)")
    parser.add_argument("--cases", nargs="+", help="case studies to build (default: all in case_studies)")
    parser.add_argument("--min-target-gust", type=float,
                        help="test only: draw windows whose max observed target gust exceeds this (m/s); "
                             "written to test_2023_gust<X>.npz, test_2023.npz is left alone")
    parser.add_argument("--min-separation-hours", type=float,
                        help="with --min-target-gust: per station, skip windows starting closer than this "
                             "to an accepted one (12 = no shared hour)")
    parser.add_argument("--name", help="dataset name for --min-target-gust (default test_2023_gust<X>[_sep<H>h])")
    args = parser.parse_args()
    if args.min_target_gust is not None and args.which != ["test"]:
        parser.error("--min-target-gust needs --which test")
    if args.min_separation_hours is not None and args.min_target_gust is None:
        parser.error("--min-separation-hours needs --min-target-gust")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    paths, cfg = load_paths(args.paths), load_experiment()
    builder = make_builder(paths, cfg)

    if "train" in args.which:
        data, bin_sizes = build_training_set(builder, paths, cfg)
        save_dataset(dataset_file(paths.derived_dir, "train"), data, bin_sizes=bin_sizes,
                     **dataset_metadata(cfg, "train"))
    if "test" in args.which:
        data, bin_sizes, extra = build_test_set(builder, cfg, args.min_target_gust, args.min_separation_hours)
        name = "test_2023" if args.min_target_gust is None else (
            args.name or gust_threshold_name(args.min_target_gust, args.min_separation_hours))
        save_dataset(dataset_file(paths.derived_dir, name), data, bin_sizes=bin_sizes,
                     **dataset_metadata(cfg, "test"), **extra)
    if "case" in args.which:
        unknown = set(args.cases or ()) - set(cfg["case_studies"])
        if unknown:
            parser.error(f"unknown case studies: {sorted(unknown)}")
        for name, t_starts in cfg["case_studies"].items():
            if args.cases and name not in args.cases:
                continue
            data = build_case_study(builder, t_starts, reuse_stale_hrrr=not args.skip_stale_hrrr)
            save_dataset(dataset_file(paths.derived_dir, f"case_{name}"), data, **dataset_metadata(cfg, "case"))


if __name__ == "__main__":
    main()
