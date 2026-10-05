"""Validate and summarize the frozen SHAP budget-sensitivity experiment."""

from __future__ import annotations

import itertools
import json

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from gustnow.config import load_paths
from gustnow.features import feature_category
from gustnow.shap_sensitivity import validate_sensitivity_file, write_json_atomic

REFERENCE_BUDGET = 2048
TOP_N = 10
TOP_CATEGORY = 5


def importance(record) -> np.ndarray:
    return np.abs(record["values"]).mean(axis=0)


def top_indices(values: np.ndarray, n: int = TOP_N) -> np.ndarray:
    return np.argsort(values)[-n:]


def category_importance(values: np.ndarray, categories: np.ndarray) -> dict[str, float]:
    result = {}
    for category in sorted(np.unique(categories)):
        selected = np.sort(values[categories == category])[-TOP_CATEGORY:]
        result[category] = float(selected.mean())
    return result


def main():
    paths = load_paths()
    root = paths.results_dir / "shap_sensitivity"
    manifest = json.loads((root / "manifest.json").read_text())
    sample_index = np.asarray(manifest["sample_index"], dtype="int64")
    records = {}
    names = None
    for step, budget, seed in itertools.product(manifest["steps"], manifest["budgets"], manifest["seeds"]):
        path = root / f"step_{step:02d}" / f"budget_{budget:04d}_seed_{seed}.npz"
        validate_sensitivity_file(path, n_samples=manifest["n_samples"],
                                  n_features=manifest["n_features"], step=step,
                                  budget=budget, seed=seed, sample_index=sample_index)
        with np.load(path, allow_pickle=False) as data:
            records[(step, budget, seed)] = {key: data[key] for key in data.files}
        current_names = records[(step, budget, seed)]["feature_names"]
        if names is None:
            names = current_names
        elif not np.array_equal(names, current_names):
            raise ValueError(f"feature names differ in {path}")
    categories = np.asarray([feature_category(name) for name in names])

    comparisons = []
    for step, budget, seed in itertools.product(
            manifest["steps"], [b for b in manifest["budgets"] if b != REFERENCE_BUDGET], manifest["seeds"]):
        low, ref = records[(step, budget, seed)], records[(step, REFERENCE_BUDGET, seed)]
        low_imp, ref_imp = importance(low), importance(ref)
        low_cat, ref_cat = category_importance(low_imp, categories), category_importance(ref_imp, categories)
        row = {
            "step": step, "lead_min": (step + 1) * 5, "budget": budget, "seed": seed,
            "rank_spearman": float(spearmanr(low_imp, ref_imp).statistic),
            "top10_overlap": len(set(top_indices(low_imp)) & set(top_indices(ref_imp))),
            "zero_feature_fraction": float(np.mean(low_imp == 0)),
            "reference_zero_feature_fraction": float(np.mean(ref_imp == 0)),
            "efficiency_mae": float(np.mean(np.abs(low["efficiency_residual"]))),
            "reference_efficiency_mae": float(np.mean(np.abs(ref["efficiency_residual"]))),
            "category_rank_same": list(sorted(low_cat, key=low_cat.get, reverse=True)) ==
                                  list(sorted(ref_cat, key=ref_cat.get, reverse=True)),
        }
        relative = []
        for category in sorted(low_cat):
            row[f"{category}_importance"] = low_cat[category]
            row[f"{category}_reference"] = ref_cat[category]
            difference = abs(low_cat[category] - ref_cat[category]) / max(abs(ref_cat[category]), 1e-12)
            row[f"{category}_relative_difference"] = difference
            relative.append(difference)
        row["max_category_relative_difference"] = max(relative)
        comparisons.append(row)
    comparisons = pd.DataFrame(comparisons)

    stability_rows = []
    for step, budget in itertools.product(manifest["steps"], manifest["budgets"]):
        vectors = [importance(records[(step, budget, seed)]) for seed in manifest["seeds"]]
        ranks, overlaps = [], []
        for left, right in itertools.combinations(vectors, 2):
            ranks.append(float(spearmanr(left, right).statistic))
            overlaps.append(len(set(top_indices(left)) & set(top_indices(right))))
        category_by_seed = [category_importance(vector, categories) for vector in vectors]
        category_cv = {}
        for category in sorted(np.unique(categories)):
            values = np.asarray([row[category] for row in category_by_seed])
            category_cv[category] = float(values.std(ddof=1) / max(abs(values.mean()), 1e-12))
        stability_rows.append({
            "step": step, "lead_min": (step + 1) * 5, "budget": budget,
            "min_seed_rank_spearman": min(ranks), "min_seed_top10_overlap": min(overlaps),
            "max_category_cv": max(category_cv.values()),
            **{f"{key}_cv": value for key, value in category_cv.items()},
        })
    stability = pd.DataFrame(stability_rows)
    comparisons = comparisons.merge(
        stability[["step", "budget", "min_seed_rank_spearman", "min_seed_top10_overlap", "max_category_cv"]],
        on=["step", "budget"], validate="many_to_one",
    )
    comparisons["passes"] = (
        (comparisons.rank_spearman >= 0.90)
        & (comparisons.top10_overlap >= 8)
        & (comparisons.max_category_relative_difference <= 0.10)
        & comparisons.category_rank_same
        & (comparisons.efficiency_mae <= np.maximum(1e-5, 1.10 * comparisons.reference_efficiency_mae))
        & (comparisons.min_seed_rank_spearman >= 0.90)
        & (comparisons.min_seed_top10_overlap >= 8)
        & (comparisons.max_category_cv <= 0.10)
    )
    comparisons.to_csv(root / "summary.csv", index=False)
    stability.to_csv(root / "seed_stability.csv", index=False)
    pass_by_budget = {str(budget): bool(comparisons.loc[comparisons.budget == budget, "passes"].all())
                      for budget in sorted(comparisons.budget.unique())}
    write_json_atomic(root / "decision.json", {
        "reference_budget": REFERENCE_BUDGET,
        "pass_by_budget": pass_by_budget,
        "recommended_budget": next((int(b) for b in sorted(pass_by_budget, key=int)
                                    if pass_by_budget[b]), REFERENCE_BUDGET),
        "note": "The 2048 reference is not treated as exact ground truth.",
    })
    print(comparisons[["lead_min", "budget", "seed", "rank_spearman", "top10_overlap",
                       "max_category_relative_difference", "min_seed_rank_spearman",
                       "min_seed_top10_overlap", "max_category_cv", "passes"]].to_string(index=False))
    print(json.dumps(json.loads((root / "decision.json").read_text()), indent=2))


if __name__ == "__main__":
    main()
