#!/usr/bin/env python3
"""Exact variance sensitivity to prespecified, invertible index permutations."""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse
import hashlib
import json
import sys
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from analyze_oa import exact_oa_mse
from global_frame import exact_variance_ratio
from sign_anova import components


def job(path, kind, seed):
    with np.load(path) as d:
        original, metadata = d["hessian"], json.loads(str(d["metadata"]))
    rng = np.random.default_rng(np.random.SeedSequence([seed, 18413]))
    if kind == "original":
        permutation = np.arange(256)
    elif kind == "within_class":
        p = rng.permutation(64)
        permutation = (np.arange(4)[:, None] * 64 + p[None, :]).reshape(-1)
    elif kind == "global":
        permutation = rng.permutation(256)
    else:
        raise ValueError(kind)
    matrix = original[np.ix_(permutation, permutation)]
    value = components(matrix)
    iid = sum(value.values())
    oa = exact_oa_mse(value, 64)
    dense = 2 * (np.sum(matrix * matrix) - np.sum(np.diag(matrix) ** 2)) / 64
    return {"task": metadata["task"], "split_seed": metadata["split_seed"], "permutation_kind": kind,
            "permutation_seed": seed, "iid_mse": iid / 64, "array_mse": oa,
            "global_frame_mse": iid / 64 * exact_variance_ratio(64), "dense_rademacher_mse": dense,
            "array_over_iid": oa / (iid / 64), "array_over_global": oa / (iid / 64 * exact_variance_ratio(64)),
            "array_over_dense": oa / dense}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models", type=Path, nargs="+", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--jobs", type=int, default=20)
    args = p.parse_args()
    if args.output.exists():
        raise SystemExit("Output exists; choose a new path")
    paths = sorted(p for directory in args.models for p in directory.glob("*.npz"))
    if not paths:
        p.error("no NPZ files")
    tasks = [(path, "original", 0) for path in paths]
    tasks += [(path, kind, seed) for path in paths for kind in ("within_class", "global") for seed in range(501, 506)]
    data = Parallel(n_jobs=args.jobs)(delayed(job)(path, kind, seed) for path, kind, seed in tasks)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(data).to_csv(args.output, index=False)
    sources = [Path(__file__), Path(__file__).with_name("sign_anova.py"), Path(__file__).with_name("analyze_oa.py")]
    manifest = {"source_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
                "models_sha256": {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
                "python": sys.version, "numpy": np.__version__, "joblib": joblib.__version__, "permutation_seeds": list(range(501, 506))}
    args.output.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Completed {len(data)} exact matrix-layout comparisons")


if __name__ == "__main__":
    main()
