#!/usr/bin/env python3
"""Checkpointed global Hadamard baseline at equal tensor-query budgets."""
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
from global_frame import global_factors
from tensor_study import ROOT, quadratic


def job(model, repeat, budgets, out):
    path = out / "runs" / f"{model.stem}__{repeat}.json"
    if path.exists():
        old = json.loads(path.read_text())
        if (old.get("model"), old.get("repeat")) != (model.name, repeat):
            raise ValueError(f"Invalid checkpoint: {path}")
        return
    matrix, meta = load_model(str(model))
    truth = float(np.trace(matrix))
    key = int.from_bytes(hashlib.sha256(model.name.encode()).digest()[:4], "big")
    rows = []
    for m in budgets:
        rng = np.random.default_rng(np.random.SeedSequence([repeat, m, key, 31190]))
        result = float(np.mean(quadratic(matrix, global_factors(rng, m))))
        rows.append({"task": meta["task"], "split_seed": meta["split_seed"], "repeat": repeat, "budget": m,
                     "trace": truth, "estimate": result, "squared_error": (result - truth) ** 2})
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps({"model": model.name, "repeat": repeat, "rows": rows}, allow_nan=False) + "\n")
    tmp.replace(path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--repeat-start", type=int, default=50000)
    p.add_argument("--repeats", type=int, default=1000)
    p.add_argument("--budgets", nargs="+", type=int, default=[16, 32, 64])
    p.add_argument("--jobs", type=int, default=20)
    args = p.parse_args()
    if args.repeat_start < 0 or min(args.repeats, args.jobs) < 1 or any(m < 1 for m in args.budgets):
        p.error("invalid arguments")
    models = sorted(args.models.resolve().glob("*.npz"))
    if not models:
        p.error("no models")
    out = args.output.resolve()
    (out / "runs").mkdir(parents=True, exist_ok=True)
    sources = ("global_frame.py", "global_frame_study.py", "sign_probes.py", "tensor_study.py", "orthogonal_array.py", "fisher_sign_core.py")
    manifest = {"repeats": args.repeats, "repeat_start": args.repeat_start, "budgets": args.budgets,
                "source_sha256": {x: hashlib.sha256((ROOT / x).read_bytes()).hexdigest() for x in sources},
                "models_sha256": {x.name: hashlib.sha256(x.read_bytes()).hexdigest() for x in models},
                "versions": {"python": sys.version, "numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__,
                             "sklearn": sklearn.__version__, "joblib": joblib.__version__, "platform": platform.platform()}}
    mf = out / "manifest.json"
    if mf.exists() and json.loads(mf.read_text()) != manifest:
        raise SystemExit("Output manifest differs; use a new output directory")
    tmp = mf.with_suffix(".tmp")
    tmp.write_text(json.dumps(manifest, indent=2) + "\n")
    tmp.replace(mf)
    tasks = [(m, r) for m in models for r in range(args.repeat_start, args.repeat_start + args.repeats)]
    Parallel(n_jobs=args.jobs)(delayed(job)(m, r, args.budgets, out) for m, r in tasks)
    rows = [row for m, r in tasks for row in json.loads((out / "runs" / f"{m.stem}__{r}.json").read_text())["rows"]]
    pd.DataFrame(rows).to_csv(out / "metrics.csv", index=False)
    print(f"Completed {len(tasks)} trials and {len(rows)} estimates.")


if __name__ == "__main__":
    main()
