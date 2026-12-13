#!/usr/bin/env python3
"""Generate transparent manuscript tables from saved exact and sampled results."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent


def main():
    base = ROOT / "results"
    exact = pd.concat([pd.read_csv(base / "fisher_holdout/effective_variances.csv"),
                       pd.read_csv(base / "fisher_final/exact.csv")], ignore_index=True)
    exact = exact[exact.budget == 64].copy()
    nys = pd.concat([pd.read_csv(base / "fisher_holdout/effective_nystrom/metrics.csv"),
                     pd.read_csv(base / "fisher_final/nystrom/metrics.csv")], ignore_index=True)
    stats = nys[nys.budget == 64].groupby(["task", "split_seed", "method"]).squared_error.agg(["mean", "std", "size"]).unstack("method")
    means = stats["mean"]
    comparisons = means.assign(vs_hutch=means.direct_array / means.hutchpp,
                               vs_nys_iid=means.direct_array / means.tensor_nys_iid,
                               vs_nys_array=means.direct_array / means.tensor_nys_array)
    exact = exact.merge(comparisons[["vs_hutch", "vs_nys_iid", "vs_nys_array"]].reset_index(), on=["task", "split_seed"], validate="one_to_one")
    exact["vs_iid"] = exact.sign_array_mse / exact.iid_sign_mse
    exact["vs_global"] = exact.sign_array_mse / exact.global_frame_mse
    exact["vs_dense"] = exact.sign_array_mse / exact.dense_rademacher_mse
    exact.to_csv(base / "manuscript_per_model.csv", index=False)
    cols = ["vs_iid", "vs_global", "vs_dense", "vs_hutch", "vs_nys_iid", "vs_nys_array"]
    table = exact.groupby("task")[cols].agg(["mean", "min", "max"])
    table.to_csv(base / "manuscript_summary.csv")
    print(exact[["task", "split_seed"] + cols].round(4).to_string(index=False))
    checks = []
    for group, block in nys[(nys.budget == 64) & (nys.method == "direct_array")].groupby(["task", "split_seed"]):
        target = exact[(exact.task == group[0]) & (exact.split_seed == group[1])].sign_array_mse
        if len(target) != 1:
            raise ValueError(f"Missing exact target: {group}")
        values = block.squared_error.to_numpy()
        error = abs(values.mean() - float(target.iloc[0]))
        se = values.std(ddof=1) / np.sqrt(len(values))
        checks.append({"task": group[0], "split_seed": group[1], "n": len(values),
                       "absolute_difference": error, "mc_standard_error": se, "z_score": error / se})
    check = pd.DataFrame(checks)
    check.to_csv(base / "manuscript_mc_checks.csv", index=False)
    if (check.z_score > 5).any():
        raise AssertionError("Some Monte Carlo means are over five standard errors from exact MSE")
    print("Maximum Monte Carlo deviation (standard errors):", check.z_score.max())


if __name__ == "__main__":
    main()
