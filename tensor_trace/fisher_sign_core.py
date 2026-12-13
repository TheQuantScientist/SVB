#!/usr/bin/env python3
"""Equal-query signed-frame benchmark on independently trained Hessians."""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse
import hashlib
import json
import platform
import sys
import time
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import scipy
import sklearn
from joblib import Parallel, delayed

from orthogonal_array import oa_factors
from sign_probes import estimate
from tensor_study import ROOT, independent_factors, quadratic

METHODS = ("sign_iid", "sign_frame_class", "sign_array", "sphere_iid", "sphere_array", "dense_rademacher", "hutchpp")


@lru_cache(maxsize=32)
def load_model(path):
    with np.load(path) as data:
        matrix = data["hessian"]
        metadata = json.loads(str(data["metadata"]))
    return matrix, metadata


def trial(model, repeat, budgets):
    matrix, metadata = load_model(str(model))
    truth = float(np.trace(matrix))
    model_key = int.from_bytes(hashlib.sha256(model.name.encode()).digest()[:4], "big")
    rows = []
    for budget in budgets:
        for index, method in enumerate(METHODS):
            rng = np.random.default_rng(np.random.SeedSequence([repeat, budget, index, model_key, 8849]))
            before = time.perf_counter()
            if method == "sphere_iid":
                value = float(np.mean(quadratic(matrix, independent_factors(rng, budget))))
            elif method == "sphere_array":
                value = float(np.mean(quadratic(matrix, oa_factors(rng, budget))))
            else:
                value = estimate(matrix, budget, method, rng)
            seconds = time.perf_counter() - before
            error = value - truth
            rows.append({"task": metadata["task"], "split_seed": metadata["split_seed"], "repeat": repeat,
                         "budget": budget, "method": method, "actual_queries": 3 * (budget // 3) if method == "hutchpp" else budget,
                         "trace": truth, "estimate": value, "error": error, "squared_error": error ** 2,
                         "seconds": seconds})
    return {"model": model.name, "repeat": repeat, "rows": rows}


def job(model, repeat, budgets, out):
    file = out / "runs" / f"{model.stem}__{repeat}.json"
    if file.exists():
        data = json.loads(file.read_text())
        if (data.get("model"), data.get("repeat")) != (model.name, repeat):
            raise ValueError(f"Invalid checkpoint: {file}")
        return
    record = trial(model, repeat, budgets)
    temp = file.with_suffix(".tmp")
    temp.write_text(json.dumps(record, allow_nan=False) + "\n")
    temp.replace(file)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models", type=Path, required=True)
    p.add_argument("--repeat-start", type=int, default=20000)
    p.add_argument("--repeats", type=int, default=1000)
    p.add_argument("--budgets", nargs="+", type=int, default=[16, 32, 64])
    p.add_argument("--jobs", type=int, default=20)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    if min(a.jobs, a.repeats) < 1 or a.repeat_start < 0 or any(b < 16 or b % 16 for b in a.budgets) or len(set(a.budgets)) != len(a.budgets):
        p.error("positive jobs/repeats, nonnegative seed, distinct budgets divisible by 16 required")
    models = sorted(a.models.resolve().glob("*.npz"))
    if not models:
        p.error("No model NPZ files found")
    out = a.output.resolve()
    (out / "runs").mkdir(parents=True, exist_ok=True)
    source_names = ("fisher_sign_core.py", "sign_probes.py", "orthogonal_array.py", "tensor_study.py")
    manifest = {"configuration": {"repeat_start": a.repeat_start, "repeats": a.repeats, "budgets": a.budgets},
                "source_sha256": {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in source_names},
                "model_sha256": {x.name: hashlib.sha256(x.read_bytes()).hexdigest() for x in models},
                "versions": {"python": sys.version, "numpy": np.__version__, "scipy": scipy.__version__, "pandas": pd.__version__,
                             "sklearn": sklearn.__version__, "joblib": joblib.__version__, "platform": platform.platform()}}
    mf = out / "manifest.json"
    if mf.exists() and json.loads(mf.read_text()) != manifest:
        raise SystemExit("Manifest mismatch; choose a new output directory")
    tmp = mf.with_suffix(".tmp")
    tmp.write_text(json.dumps(manifest, indent=2) + "\n")
    tmp.replace(mf)
    tasks = [(m, seed) for m in models for seed in range(a.repeat_start, a.repeat_start + a.repeats)]
    print(f"Running {len(tasks)} model/repeat trials on {a.jobs} workers", flush=True)
    Parallel(n_jobs=a.jobs)(delayed(job)(m, r, a.budgets, out) for m, r in tasks)
    records = [json.loads((out / "runs" / f"{model.stem}__{r}.json").read_text()) for model, r in tasks]
    pd.DataFrame([row for record in records for row in record["rows"]]).to_csv(out / "metrics.csv", index=False)
    print(f"Completed {len(tasks)} model/repeat trials", flush=True)


if __name__ == "__main__":
    main()
