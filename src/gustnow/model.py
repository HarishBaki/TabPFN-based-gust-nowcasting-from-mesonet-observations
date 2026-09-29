"""Direct multi-horizon forecasting: one TabPFN regressor per 5-min lead time."""

from __future__ import annotations

import logging
import time

import numpy as np
import torch
from tabpfn import TabPFNRegressor

log = logging.getLogger(__name__)

QUANTILES = np.arange(1, 10) / 10   # TabPFN's default output quantiles


def make_regressor(model_cfg: dict, **overrides) -> TabPFNRegressor:
    """TabPFN regressor as configured; `overrides` are extra TabPFNRegressor arguments."""
    kwargs = dict(ignore_pretraining_limits=True, inference_precision=torch.float32, device=model_cfg.get("device", "cuda"))
    kwargs.update(overrides)
    version = model_cfg.get("version")
    if version:
        from tabpfn.constants import ModelVersion
        return TabPFNRegressor.create_default_for_version(ModelVersion(version), **kwargs)
    return TabPFNRegressor(**kwargs)


def fit_predict_direct(x_train, y_train, x_test, steps, model_cfg: dict, keep_distribution: bool = False,
                       on_fitted=None):
    """Fit one regressor per lead-time step and predict the test set.

    Returns a dict with 'mean', 'median', 'mode' (N_test, n_steps) and 'quantiles'
    (9, N_test, n_steps). With keep_distribution=True it also returns 'logits'
    (n_steps, N_test, n_bins) and 'borders' (n_steps, n_bins + 1): the full predictive
    distribution, several GB for large test sets.
    `on_fitted(step, model)` is called after each fit (e.g. to compute SHAP values).
    """
    n_test, n_steps = x_test.shape[0], len(steps)
    out = {k: np.zeros((n_test, n_steps), dtype="float32") for k in ("mean", "median", "mode")}
    out["quantiles"] = np.zeros((len(QUANTILES), n_test, n_steps), dtype="float32")
    logits, borders = [], []

    start = time.time()
    for j, h in enumerate(steps):
        model = make_regressor(model_cfg)
        model.fit(x_train, y_train[:, h])
        full = model.predict(x_test, output_type="full")
        for k in ("mean", "median", "mode"):
            out[k][:, j] = full[k]
        out["quantiles"][:, :, j] = np.stack(full["quantiles"])
        if keep_distribution:
            logits.append(full["logits"].float().cpu().numpy())
            borders.append(full["criterion"].borders.float().cpu().numpy())
        if on_fitted is not None:
            on_fitted(h, model)
        log.info("step %d/%d (T+%d min) done, %.0f s elapsed", j + 1, n_steps, (h + 1) * 5, time.time() - start)
        del model
        torch.cuda.empty_cache()

    if keep_distribution:
        out["logits"] = np.stack(logits)
        out["borders"] = np.stack(borders)
    return out
