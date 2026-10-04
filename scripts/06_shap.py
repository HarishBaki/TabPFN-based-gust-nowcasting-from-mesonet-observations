"""SHAP values of the TabPFN model per lead time (Fig. 4), using TabPFN v3's native missing-value handling.

For each lead time, fits the model once (KV cache kept on the GPU) and explains a random subset of
test samples with tabpfn-extensions' +inf-masking explainer: a feature left out of a coalition is
passed as missing rather than imputed. Writes results/shap/<case>__<test>/step_XX.npz per lead time.

Cost grows with --n-samples x --budget per lead time; start small to time it.
"""

import argparse
import logging
import time

import numpy as np

from gustnow.config import load_experiment, load_paths
from gustnow.dataset import dataset_file, load_dataset, validate_dataset_metadata
from gustnow.features import CASES, build_design_matrix, feature_names
from gustnow.model import make_regressor


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--case", default="hybrid", choices=list(CASES))
    parser.add_argument("--test", default="test_2023")
    parser.add_argument("--steps", type=int, nargs="+", default=list(range(2, 72, 3)),
                        help="lead-time step indices (default: every 15 min)")
    parser.add_argument("--n-samples", type=int, default=200, help="test samples to explain per lead time")
    parser.add_argument("--budget", type=int, default=2048, help="coalitions evaluated per sample")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--paths", help="paths yaml (default: configs/paths.yaml)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    from tabpfn_extensions.interpretability.shapiq import get_tabpfn_inf_explainer

    paths, cfg = load_paths(args.paths), load_experiment()
    train = load_dataset(dataset_file(paths.derived_dir, "train"))
    test = load_dataset(dataset_file(paths.derived_dir, args.test))
    validate_dataset_metadata(train, cfg, "train")
    validate_dataset_metadata(test, cfg, "test" if args.test == "test_2023" else "case")
    x_train, _ = build_design_matrix(train["x_features"], train["x_static"], train["hrrr"], args.case)
    x_test, _ = build_design_matrix(test["x_features"], test["x_static"], test["hrrr"], args.case)
    names = np.array(feature_names(args.case))
    assert len(names) == x_train.shape[1]

    rng = np.random.default_rng(args.seed)
    sample_index = np.sort(rng.choice(x_test.shape[0], size=min(args.n_samples, x_test.shape[0]), replace=False))
    x_explain = x_test[sample_index]

    out_dir = paths.results_dir / "shap" / f"{args.case}__{args.test}"
    out_dir.mkdir(parents=True, exist_ok=True)
    for h in args.steps:
        out = out_dir / f"step_{h:02d}.npz"
        if out.exists():
            logging.info("step %d exists, skipping", h)
            continue
        start = time.time()
        model = make_regressor(cfg["model"], fit_mode="fit_with_cache", inference_config={"PASSTHROUGH_INF": True})
        model.fit(x_train, train["y"][:, h].astype("float32"))
        model.executor_.keep_cache_on_device = True
        explainer = get_tabpfn_inf_explainer(model, data=x_train, random_state=args.seed)

        values = np.zeros((len(sample_index), len(names)), dtype="float32")
        baseline = np.zeros(len(sample_index), dtype="float32")
        for i, x in enumerate(x_explain):
            iv = explainer.explain(x, budget=args.budget)
            values[i] = iv.get_n_order_values(1)
            baseline[i] = iv.baseline_value
            if i % 20 == 0:
                logging.info("step %d: sample %d/%d, %.0f s", h, i, len(sample_index), time.time() - start)

        np.savez_compressed(out, values=values, baseline=baseline, sample_index=sample_index,
                            feature_names=names, step=h, lead_min=(h + 1) * 5, budget=args.budget)
        logging.info("step %d (T+%d min) done in %.0f s -> %s", h, (h + 1) * 5, time.time() - start, out)


if __name__ == "__main__":
    main()
