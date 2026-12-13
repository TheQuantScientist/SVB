#!/usr/bin/env python3
"""Equal-budget low-rank baselines using tensor-input matvecs."""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import scipy
import sklearn
from joblib import Parallel, delayed

from fisher_sign_core import load_model
from sign_probes import estimate as plain_estimate
from tensor_nystrom import estimate as nys_estimate
from tensor_study import ROOT

METHODS = ("tensor_nys_iid", "tensor_nys_array", "direct_array", "dense_rademacher", "hutchpp")


def job(model, seed, budgets, output):
    path = output / "runs" / f"{model.stem}__{seed}.json"
    if path.exists():
        record = json.loads(path.read_text())
        if (record.get("model"), record.get("repeat")) != (model.name, seed):
            raise ValueError(f"Corrupt checkpoint {path}")
        return
    matrix, meta = load_model(str(model))
    trace = float(np.trace(matrix))
    model_key = int.from_bytes(hashlib.sha256(model.name.encode()).digest()[:4], "big")
    rows = []
    for budget in budgets:
        for index, method in enumerate(METHODS):
            rng = np.random.default_rng(np.random.SeedSequence([seed, budget, index, model_key, 9987]))
            before = time.perf_counter()
            if method.startswith("tensor_nys_"):
                value = nys_estimate(matrix, budget, rng, method.removeprefix("tensor_nys_"))
            else:
                mapping = {"direct_array": "sign_array", "dense_rademacher": "dense_rademacher", "hutchpp": "hutchpp"}
                value = plain_estimate(matrix, budget, mapping[method], rng)
            elapsed = time.perf_counter() - before
            rows.append({"task": meta["task"], "split_seed": meta["split_seed"], "repeat": seed, "method": method,
                         "budget": budget, "actual_queries": 3 * (budget // 3) if method == "hutchpp" else budget,
                         "trace": trace, "estimate": value, "error": value - trace, "squared_error": (value - trace) ** 2,
                         "seconds": elapsed})
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps({"model": model.name, "repeat": seed, "rows": rows}, allow_nan=False) + "\n")
    temp.replace(path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models", type=Path, required=True)
    p.add_argument("--repeat-start", type=int, default=30000)
    p.add_argument("--repeats", type=int, default=500)
    p.add_argument("--budgets", nargs="+", type=int, default=[32, 64, 128])
    p.add_argument("--jobs", type=int, default=20)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if min(args.jobs, args.repeats) < 1 or args.repeat_start < 0 or any(b < 16 or b % 16 for b in args.budgets):
        p.error("jobs/repeats positive, seed nonnegative, budgets multiples of 16 required")
    models = sorted(args.models.resolve().glob("*.npz"))
    if not models:
        p.error("no NPZ models")
    output = args.output.resolve()
    (output / "runs").mkdir(parents=True, exist_ok=True)
    sources = ("nystrom_study.py", "tensor_nystrom.py", "fisher_sign_core.py", "sign_probes.py", "tensor_study.py", "orthogonal_array.py")
    manifest = {"config": {"repeats": args.repeats, "repeat_start": args.repeat_start, "budgets": args.budgets},
                "source_sha256": {x: hashlib.sha256((ROOT / x).read_bytes()).hexdigest() for x in sources},
                "model_sha256": {x.name: hashlib.sha256(x.read_bytes()).hexdigest() for x in models},
                "versions": {"python": sys.version, "numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__,
                             "sklearn": sklearn.__version__, "joblib": joblib.__version__, "platform": platform.platform()}}
    mf = output / "manifest.json"
    if mf.exists() and json.loads(mf.read_text()) != manifest:
        raise SystemExit("Manifest differs; choose a new output directory")
    tmp = mf.with_suffix(".tmp")
    tmp.write_text(json.dumps(manifest, indent=2) + "\n")
    tmp.replace(mf)
    tasks = [(m, i) for m in models for i in range(args.repeat_start, args.repeat_start + args.repeats)]
    print(f"Running {len(tasks)} model/repetition trials", flush=True)
    Parallel(n_jobs=args.jobs)(delayed(job)(m, i, args.budgets, output) for m, i in tasks)
    rows = [row for m, i in tasks for row in json.loads((output / "runs" / f"{m.stem}__{i}.json").read_text())["rows"]]
    pd.DataFrame(rows).to_csv(output / "metrics.csv", index=False)
    print(f"Completed {len(tasks)} model/repetition trials", flush=True)


if __name__ == "__main__":
    main()
