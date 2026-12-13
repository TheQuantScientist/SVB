#!/usr/bin/env python3
"""Audit fitted-operator experiment manifests, checkpoints and metric tables."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from tensor_study import ROOT


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(value, reason):
    if not value:
        raise ValueError(reason)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", type=Path, required=True)
    p.add_argument("--models", type=Path, required=True)
    args = p.parse_args()
    manifest = json.loads((args.results / "manifest.json").read_text())
    config = manifest.get("configuration", manifest.get("config", manifest))
    model_hashes = manifest.get("model_sha256", manifest.get("models_sha256"))
    require(model_hashes is not None, "Missing model hashes")
    for source, sha in manifest["source_sha256"].items():
        require(digest(ROOT / source) == sha, f"Source hash mismatch: {source}")
    for model, sha in model_hashes.items():
        require(digest(args.models / model) == sha, f"Model hash mismatch: {model}")
    start, count, budgets = config["repeat_start"], config["repeats"], config["budgets"]
    tasks = {(name, i) for name in model_hashes for i in range(start, start + count)}
    files = list((args.results / "runs").glob("*.json"))
    require(len(files) == len(tasks), f"Expected {len(tasks)} checkpoints; found {len(files)}")
    rows, found = [], set()
    for file in files:
        item = json.loads(file.read_text())
        key = item["model"], item["repeat"]
        require(key in tasks and key not in found, f"Unexpected checkpoint {file}")
        require(file.name == f"{Path(key[0]).stem}__{key[1]}.json", f"Checkpoint name mismatch {file}")
        found.add(key)
        record = item["rows"]
        require({r["budget"] for r in record} == set(budgets), f"Missing budget in {file}")
        methods = {r.get("method", "global") for r in record}
        require(len(record) == len(methods) * len(budgets), f"Missing or duplicate method/budget in {file}")
        for r in record:
            require(r["repeat"] == key[1], f"Seed mismatch in {file}")
            for field in ("trace", "estimate", "squared_error"):
                require(np.isfinite(r[field]), f"Nonfinite {field} in {file}")
            require(np.isclose((r["estimate"] - r["trace"]) ** 2, r["squared_error"], atol=1e-11, rtol=1e-11), f"Error mismatch in {file}")
        rows.extend(record)
    require(found == tasks, "Missing tasks")
    cols = ["task", "split_seed", "repeat", "budget"]
    if "method" in rows[0]:
        cols.append("method")
    actual = pd.DataFrame(rows).sort_values(cols).reset_index(drop=True)
    saved = pd.read_csv(args.results / "metrics.csv").sort_values(cols).reset_index(drop=True)
    pd.testing.assert_frame_equal(actual, saved, check_exact=False, check_dtype=False, atol=1e-11, rtol=1e-11)
    print(f"Verified {args.results}: {len(files)} checkpoints; {len(rows)} metric records; all source and model hashes match.")


if __name__ == "__main__":
    main()
