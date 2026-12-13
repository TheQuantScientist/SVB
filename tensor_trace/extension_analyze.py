#!/usr/bin/env python3
"""Audit and summarize every prespecified five-mode model and repetition."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
BASE = ROOT / "results/five_mode"
MODELS = BASE / "models"
EVAL = BASE / "evaluation"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    manifest = json.loads((EVAL / "manifest.json").read_text())
    for name, expected in manifest["source_sha256"].items():
        if digest(ROOT / name) != expected:
            raise ValueError(f"Source hash mismatch: {name}")
    for name, expected in manifest["model_sha256"].items():
        if digest(MODELS / name) != expected:
            raise ValueError(f"Model hash mismatch: {name}")
    model_manifest = json.loads((MODELS / "manifest.json").read_text())
    for name, expected in model_manifest["sha256"].items():
        if digest(ROOT / name) != expected:
            raise ValueError(f"Model source or input hash mismatch: {name}")
    files = sorted((EVAL / "runs").glob("*.json"))
    if len(files) != 16 or len(manifest["model_sha256"]) != 16:
        raise ValueError("Expected all 16 model checkpoints")
    exact, samples = [], []
    for file in files:
        item = json.loads(file.read_text())
        if item["model"] != file.stem + ".npz" or item["model"] not in manifest["model_sha256"]:
            raise ValueError(f"Model mismatch: {file}")
        if item["repeats"] != manifest["repeats"] or len(item["exact"]) != 3:
            raise ValueError(f"Incomplete exact checkpoint: {file}")
        if len(item["samples"]) != manifest["repeats"] * 4:
            raise ValueError(f"Incomplete Monte Carlo checkpoint: {file}")
        trace = item["exact"][0]["trace"]
        keys = {(r["budget"], r["repeat"], r["method"]) for r in item["samples"]}
        expected = {(b, r, m) for b in (64, 128) for r in range(manifest["repeats"])
                    for m in ("array", "hutchpp")}
        if keys != expected:
            raise ValueError(f"Repeated or missing sample: {file}")
        for record in item["samples"]:
            if not np.isfinite(record["estimate"]) or not np.isclose(
                (record["estimate"] - trace) ** 2, record["squared_error"], rtol=1e-11, atol=1e-11
            ):
                raise ValueError(f"Invalid estimate: {file}")
        exact += item["exact"]
        samples += item["samples"]
    exact, samples = pd.DataFrame(exact), pd.DataFrame(samples)
    for frame, name, sort in ((exact, "exact.csv", ["task", "split_seed", "budget"]),
                              (samples, "samples.csv", ["task", "split_seed", "budget", "repeat", "method"])):
        pd.testing.assert_frame_equal(frame.sort_values(sort).reset_index(drop=True),
                                      pd.read_csv(EVAL / name).sort_values(sort).reset_index(drop=True),
                                      check_dtype=False, check_exact=False, atol=1e-11, rtol=1e-11)
    for key in ("iid", "global", "class_frame", "dense"):
        exact["vs_" + key] = exact.array_mse / exact[key + "_mse"]
    grouped = samples.groupby(["task", "split_seed", "budget", "method"]).squared_error.agg(["mean", "std", "count"]).unstack("method")
    means = grouped["mean"]
    comparisons = (means["array"] / means["hutchpp"]).rename("vs_hutch").reset_index()
    output = exact.merge(comparisons, how="left", on=["task", "split_seed", "budget"], validate="one_to_one")
    output.to_csv(BASE / "per_model.csv", index=False)
    subset = output[output.budget == 64]
    cols = ["vs_iid", "vs_global", "vs_class_frame", "vs_dense", "accuracy"]
    summary = subset.groupby("task")[cols].mean().reset_index()
    summary.to_csv(BASE / "summary_exact.csv", index=False)
    rng = np.random.default_rng(310726)
    rows = []
    for (task, budget), g in samples.groupby(["task", "budget"], sort=True):
        model_ratios, boot_ratios = [], []
        for _, group in g.groupby("split_seed", sort=True):
            av = group[group.method == "array"].squared_error.to_numpy()
            hv = group[group.method == "hutchpp"].squared_error.to_numpy()
            model_ratios.append(float(av.mean() / hv.mean()))
            boot_ratios.append(rng.choice(av, size=(5000, len(av))).mean(axis=1) /
                               rng.choice(hv, size=(5000, len(hv))).mean(axis=1))
        boot = np.mean(boot_ratios, axis=0)
        lo, hi = np.quantile(boot, [.025, .975])
        rows.append({"task": task, "budget": budget, "models": len(model_ratios),
                     "array_over_hutch": np.mean(model_ratios), "bootstrap_low": lo, "bootstrap_high": hi})
    boot = pd.DataFrame(rows)
    boot.to_csv(BASE / "summary_hutch.csv", index=False)
    lookup = exact.set_index(["task", "split_seed", "budget"]).array_mse
    z = (grouped["mean"]["array"] - lookup.reindex(grouped.index)) / (grouped["std"]["array"] / np.sqrt(grouped["count"]["array"]))
    print("Audited", len(files), "model checkpoints,", len(exact), "exact rows and", len(samples), "sample rows.")
    print("Maximum array MSE deviation from exact in estimated MC standard errors:", float(z.abs().max()))
    print(summary.to_string(index=False))
    print(boot.to_string(index=False))


if __name__ == "__main__":
    main()
