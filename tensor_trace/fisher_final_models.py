#!/usr/bin/env python3
"""Independent steel and fixed-split Landsat softmax Hessians."""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse
import hashlib
import io
import json
import zipfile
from pathlib import Path
import numpy as np
import pandas as pd

from fisher_models import fit_model
from tensor_study import ROOT


def load_final(task):
    if task == "steel4":
        with zipfile.ZipFile(ROOT / "data/final/steel.zip") as z:
            table = pd.read_csv(io.BytesIO(z.read("Faults.NNA")), sep=r"\s+", header=None)
        if table.shape[1] != 34:
            raise ValueError("Unexpected steel data format")
        x, flags = table.iloc[:, :27].to_numpy(dtype=float), table.iloc[:, 27:].to_numpy(dtype=int)
        if np.any(flags.sum(axis=1) != 1):
            raise ValueError("Steel targets must be one-hot")
        y = flags.argmax(axis=1)
        mask = y < 4
        return (x[mask], y[mask]), None
    if task == "landsat4":
        with zipfile.ZipFile(ROOT / "data/final/landsat.zip") as z:
            train = pd.read_csv(io.BytesIO(z.read("sat.trn")), sep=r"\s+", header=None)
            test = pd.read_csv(io.BytesIO(z.read("sat.tst")), sep=r"\s+", header=None)
        train = train[train.iloc[:, -1].isin([1, 2, 3, 4])]
        test = test[test.iloc[:, -1].isin([1, 2, 3, 4])]
        table = pd.concat([train, test], ignore_index=True)
        x, y = table.iloc[:, :-1].to_numpy(dtype=float), table.iloc[:, -1].to_numpy(dtype=int) - 1
        split = np.arange(len(train)), np.arange(len(train), len(table))
        return (x, y), split
    raise ValueError(task)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    paths = [ROOT / "data/final/steel.zip", ROOT / "data/final/landsat.zip"]
    sources = [Path(__file__), ROOT / "fisher_models.py", ROOT / "tensor_study.py"]
    manifest = {"data_sha256": {x.name: hashlib.sha256(x.read_bytes()).hexdigest() for x in paths},
                "source_sha256": {x.name: hashlib.sha256(x.read_bytes()).hexdigest() for x in sources},
                "tasks": {"steel4": [123, 124, 125], "landsat4": [123]}, "partition": "Landsat official, steel random stratified"}
    mf = args.output / "manifest.json"
    if mf.exists() and json.loads(mf.read_text()) != manifest:
        raise SystemExit("Manifest mismatch; choose a new output directory")
    mf.write_text(json.dumps(manifest, indent=2) + "\n")
    for task, seeds in manifest["tasks"].items():
        data, split = load_final(task)
        for seed in seeds:
            target = args.output / f"{task}__{seed}.npz"
            if target.exists():
                print("cached", target.name, flush=True)
                continue
            matrix, x, probability, metadata = fit_model(task, seed, data_override=data, split_override=split)
            metadata["partition"] = "official" if split is not None else "random stratified"
            tmp = target.with_suffix(".tmp.npz")
            np.savez_compressed(tmp, hessian=matrix, x=x, probabilities=probability, metadata=json.dumps(metadata))
            tmp.replace(target)
            print(json.dumps(metadata), flush=True)


if __name__ == "__main__":
    main()
