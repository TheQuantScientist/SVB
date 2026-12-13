#!/usr/bin/env python3
"""Independent exact moments and source-operator checks for H(H+shift I)^-1."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_oa import exact_oa_mse
from fisher_exact import rademacher_variance
from global_frame import exact_variance_ratio
from sign_anova import components
from tensor_study import N


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models", type=Path, required=True)
    p.add_argument("--operators", type=Path, required=True)
    p.add_argument("--budgets", nargs="+", type=int, default=[32, 64, 128])
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if any(m < 16 or m % 16 for m in args.budgets):
        p.error("budgets must be positive multiples of 16")
    rng = np.random.default_rng(111233)
    rows = []
    for path in sorted(args.operators.glob("*.npz")):
        with np.load(path) as data:
            operator, meta = data["hessian"], json.loads(str(data["metadata"]))
        with np.load(args.models / path.name) as data:
            hessian = data["hessian"]
        shift = meta["spectral_shift"]
        for _ in range(3):
            v = rng.normal(size=N)
            lhs = (hessian + shift * np.eye(N)) @ (operator @ v)
            np.testing.assert_allclose(lhs, hessian @ v, atol=1e-8, rtol=1e-8)
        values = components(operator)
        total = float(sum(values.values()))
        np.testing.assert_allclose(total, rademacher_variance(operator), atol=1e-7, rtol=1e-6)
        dense = 2 * (np.sum(operator ** 2) - np.sum(np.diag(operator) ** 2))
        for budget in args.budgets:
            rows.append({"task": meta["task"], "split_seed": meta["split_seed"], "budget": budget,
                         "heldout_accuracy": meta["heldout_accuracy"], "trace": meta["trace"],
                         "iid_sign_mse": total / budget, "sign_array_mse": exact_oa_mse(values, budget),
                         "global_frame_mse": total / budget * exact_variance_ratio(budget),
                         "single_class_frame_mse": (total - values[frozenset([0])]) / budget,
                         "dense_rademacher_mse": dense / budget,
                         "anova_singletons": sum(v for k, v in values.items() if len(k) == 1),
                         "anova_pairs": sum(v for k, v in values.items() if len(k) == 2),
                         "anova_triples": sum(v for k, v in values.items() if len(k) == 3),
                         "anova_quadruple": sum(v for k, v in values.items() if len(k) == 4)})
    if not rows:
        raise ValueError("No operator files found")
    table = pd.DataFrame(rows)
    table.to_csv(args.output, index=False)
    selected = table[table.budget == 64].copy()
    selected["array_vs_iid"] = selected.sign_array_mse / selected.iid_sign_mse
    selected["array_vs_global"] = selected.sign_array_mse / selected.global_frame_mse
    selected["array_vs_dense"] = selected.sign_array_mse / selected.dense_rademacher_mse
    print(selected[["task", "split_seed", "heldout_accuracy", "array_vs_iid", "array_vs_global", "array_vs_dense"]].to_string(index=False))


if __name__ == "__main__":
    main()
