"""Convert the lead author's result pickles (legacy/*.pkl, ~7 GB each) into small result files.

Writes results/legacy/<case>__test_2023/{metrics.csv, predictions.npz} in the same layout as
05_train_predict.py, and checks the recomputed metrics against the ones stored in the pickle.
Needs tabpfn<=8.0.8 installed to unpickle.
"""

import argparse
import logging
import pickle
from pathlib import Path

import numpy as np

from gustnow.config import REPO_ROOT, load_paths
from gustnow.metrics import metrics_table
from gustnow.model import QUANTILES

LEGACY_FILES = {
    "hybrid": "tabpfn_BCnowcasting_2023_20000samples_v3.0_fine.pkl",
    "nysm": "tabpfn_NYSMnowcasting_2023_20000samples_v3.0_fine.pkl",
    "hrrr": "tabpfn_HRRRBC_2023_20000samples_v3.0_fine.pkl",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--legacy-dir", type=Path, default=REPO_ROOT / "legacy")
    parser.add_argument("--cases", nargs="+", default=list(LEGACY_FILES), choices=list(LEGACY_FILES))
    parser.add_argument("--paths", help="paths yaml (default: configs/paths.yaml)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    paths = load_paths(args.paths)

    for case in args.cases:
        src = args.legacy_dir / LEGACY_FILES[case]
        logging.info("loading %s", src)
        with open(src, "rb") as f:
            d = pickle.load(f)
        logging.info("keys: %s", list(d))

        full = d["tabpfn_full_prediction"]
        steps = list(d["horizon_steps"])
        y = np.asarray(d["y_val_sub"], dtype="float32")
        pred = {k: np.stack([p[k] for p in full], axis=1).astype("float32") for k in ("mean", "median", "mode")}
        pred["quantiles"] = np.stack([np.stack(p["quantiles"]) for p in full], axis=2).astype("float32")
        pers = np.asarray(d["persistence_preds_all"])[:, 0]
        hrrr_target = d.get("validation_noBC_all")

        metrics = metrics_table(y, np.asarray(d["validation_preds_all"]), pers, hrrr_target, steps)
        # recomputed metrics must match what the notebook stored
        checks = {"tabpfn": "mse_all_results", "persistence": "mse_persistence_results", "hrrr": "mse_noBC_results"}
        for model, key in checks.items():
            if key in d:
                diff = np.abs(metrics.loc[metrics.model == model, "mse"].values - d[key]).max()
                logging.info("%s %s max |diff| = %.2e", case, model, diff)
                assert diff < 1e-4, f"{case}/{model} metrics differ from the pickle by {diff}"

        out_dir = paths.results_dir / "legacy" / f"{case}__test_2023"
        out_dir.mkdir(parents=True, exist_ok=True)
        metrics.to_csv(out_dir / "metrics.csv", index=False)
        optional = {"hrrr_target": hrrr_target, "lonlat_offset": d.get("X_lonlat_dum_test")}
        extra = {k: v for k, v in optional.items() if v is not None}
        np.savez_compressed(out_dir / "predictions.npz", **pred, steps=np.array(steps), quantile_levels=QUANTILES,
                            y=y, persistence=pers, **extra)
        logging.info("wrote %s", out_dir)
        del d, full


if __name__ == "__main__":
    main()
