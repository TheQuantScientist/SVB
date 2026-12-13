#!/usr/bin/env python3
"""Sensitivity of tensor Nyström estimators to equal-budget sketch splits."""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse
import hashlib
import json
import platform
import sys
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import scipy
import sklearn
from joblib import Parallel, delayed

from fisher_sign_core import load_model
from sign_probes import array_factors
from tensor_study import ROOT, independent_factors, tensor_vectors


def estimate(matrix, budget, sketch_count, rng, correction):
    if sketch_count <= 0 or sketch_count >= budget or (budget - sketch_count) % 16:
        raise ValueError("invalid split")
    sketch = tensor_vectors(independent_factors(rng, sketch_count, "rademacher")).T
    y = matrix @ sketch
    w = (sketch.T @ y + y.T @ sketch) / 2
    eigenvalues, eigenvectors = np.linalg.eigh(w)
    tolerance = np.finfo(float).eps * len(w) * max(float(np.max(np.abs(eigenvalues))), 1.0)
    if np.min(eigenvalues) < -100 * tolerance:
        raise ValueError("operator must be PSD")
    keep = eigenvalues > tolerance
    b = (y @ eigenvectors[:, keep]) / np.sqrt(eigenvalues[keep])[None, :]
    factors = array_factors(rng, budget - sketch_count) if correction == "array" else independent_factors(rng, budget - sketch_count, "rademacher")
    z = tensor_vectors(factors)
    residual = np.einsum("ij,ji->i", z, matrix @ z.T, optimize=True) - np.sum((z @ b) ** 2, axis=1)
    return float(np.sum(b * b) + np.mean(residual))


def job(model, repeat, output):
    path = output / "runs" / f"{model.stem}__{repeat}.json"
    if path.exists():
        saved = json.loads(path.read_text())
        if (saved.get("model"), saved.get("repeat")) != (model.name, repeat):
            raise ValueError(f"Invalid checkpoint {path}")
        return
    a, meta = load_model(str(model))
    trace = float(np.trace(a))
    model_key = int.from_bytes(hashlib.sha256(model.name.encode()).digest()[:4], "big")
    rows = []
    for k in (32, 48):
        for method in ("iid", "array"):
            seed = np.random.SeedSequence([repeat, model_key, k, 1 if method == "iid" else 2, 3843])
            result = estimate(a, 64, k, np.random.default_rng(seed), method)
            rows.append({"task": meta["task"], "split_seed": meta["split_seed"], "repeat": repeat, "budget": 64,
                         "sketch_queries": k, "method": method, "trace": trace, "estimate": result,
                         "squared_error": (result - trace) ** 2})
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps({"model": model.name, "repeat": repeat, "rows": rows}, allow_nan=False) + "\n")
    tmp.replace(path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--repeat-start", type=int, default=40000)
    p.add_argument("--repeats", type=int, default=500)
    p.add_argument("--jobs", type=int, default=20)
    a = p.parse_args()
    if a.repeat_start < 0 or a.repeats < 1 or a.jobs < 1:
        p.error("invalid repeat or job count")
    models = sorted(a.models.resolve().glob("*.npz"))
    if not models:
        p.error("no model files")
    out = a.output.resolve()
    (out / "runs").mkdir(parents=True, exist_ok=True)
    sources = ("nystrom_allocations.py", "fisher_sign_core.py", "sign_probes.py", "tensor_study.py", "orthogonal_array.py")
    manifest = {"repeats": a.repeats, "repeat_start": a.repeat_start,
                "source_sha256": {x: hashlib.sha256((ROOT / x).read_bytes()).hexdigest() for x in sources},
                "models_sha256": {x.name: hashlib.sha256(x.read_bytes()).hexdigest() for x in models},
                "versions": {"python": sys.version, "numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__,
                             "sklearn": sklearn.__version__, "joblib": joblib.__version__, "platform": platform.platform()}}
    mf = out / "manifest.json"
    if mf.exists() and json.loads(mf.read_text()) != manifest:
        raise SystemExit("Manifest mismatch; choose a new output directory")
    tmp = mf.with_suffix(".tmp")
    tmp.write_text(json.dumps(manifest, indent=2) + "\n")
    tmp.replace(mf)
    tasks = [(m, seed) for m in models for seed in range(a.repeat_start, a.repeat_start + a.repeats)]
    Parallel(n_jobs=a.jobs)(delayed(job)(m, seed, out) for m, seed in tasks)
    rows = [row for m, seed in tasks for row in json.loads((out / "runs" / f"{m.stem}__{seed}.json").read_text())["rows"]]
    pd.DataFrame(rows).to_csv(out / "metrics.csv", index=False)
    print(f"Completed {len(tasks)} tasks and {len(rows)} estimates")


if __name__ == "__main__":
    main()
