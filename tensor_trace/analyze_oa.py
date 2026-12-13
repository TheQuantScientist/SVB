#!/usr/bin/env python3
"""Compare orthogonal arrays to equal-budget independent tensor probes."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from exact_anova import anova_components
from orthogonal_array import ARRAY
from tensor_study import DIM, make_matrix


def exact_oa_mse(components, budget):
    n = len(ARRAY)
    total = 0.0
    for subset, value in components.items():
        kernel = np.ones((n, n))
        for mode in subset:
            matches = ARRAY[:, mode, None] == ARRAY[None, :, mode]
            kernel *= np.where(matches, 1.0, -1 / (DIM - 1))
        total += value * float(np.sum(kernel)) / (n * budget)
    return max(0.0, total)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--baseline", type=Path, default=Path("results/replication/metrics.csv"))
    p.add_argument("--oa", type=Path, default=Path("results/oa/metrics.csv"))
    p.add_argument("--bootstrap", type=int, default=5000)
    args = p.parse_args()
    if args.bootstrap < 1:
        p.error("--bootstrap must be positive")
    base = pd.read_csv(args.baseline)
    base = base[base.method == "sphere_iid"]
    oa = pd.read_csv(args.oa)
    keys = ["scenario", "repeat", "budget"]
    if base.duplicated(keys).any() or oa.duplicated(keys).any():
        raise ValueError("Duplicate scenario/seed/budget rows")
    both = oa.merge(base[keys + ["squared_error", "trace"]], on=keys, suffixes=("_oa", "_iid"), validate="one_to_one")
    if len(both) != len(oa) or not np.allclose(both.trace_oa, both.trace_iid, rtol=1e-12, atol=1e-12):
        raise ValueError("Baseline and OA experiments are not fully matched")
    rng = np.random.default_rng(201126)
    components = {scenario: anova_components(make_matrix(scenario)) for scenario in sorted(both.scenario.unique())}
    rows = []
    for (scenario, budget), block in both.groupby(["scenario", "budget"], sort=True):
        delta = block.squared_error_iid.to_numpy() - block.squared_error_oa.to_numpy()
        boot = np.mean(rng.choice(delta, size=(args.bootstrap, len(delta)), replace=True), axis=1)
        lo, hi = np.quantile(boot, [0.025, 0.975])
        v = components[scenario]
        iid_mse = float(sum(v.values()) / budget)
        oa_mse = exact_oa_mse(v, int(budget))
        rows.append({"scenario": scenario, "budget": budget, "trials": len(block),
                     "iid_empirical_mse": block.squared_error_iid.mean(), "oa_empirical_mse": block.squared_error_oa.mean(),
                     "iid_minus_oa_mse": delta.mean(), "bootstrap_low": lo, "bootstrap_high": hi,
                     "iid_exact_mse": iid_mse, "oa_exact_mse": oa_mse, "oa_exact_over_iid": oa_mse / iid_mse if iid_mse else np.nan})
    result = pd.DataFrame(rows)
    result.to_csv(args.oa.parent / "comparisons.csv", index=False)
    print(result.to_string(index=False))


if __name__ == "__main__":
    main()
