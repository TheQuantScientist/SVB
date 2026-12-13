#!/usr/bin/env python3
"""Strength-2 orthogonal-array tensor frame baseline at rank-one query cost."""
import argparse
import hashlib
import json
import os
import platform
import sys
from pathlib import Path

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

import joblib
import numpy as np
import pandas as pd
import scipy
import sklearn
from joblib import Parallel, delayed

from tensor_study import DIM, METHODS, ORDER, PARENT, ROOT, SCENARIOS, make_matrix, quadratic


def field4_mul(a, b):
    # GF(4) = GF(2)[x]/(x²+x+1), encoded as a0+2*a1.
    a0, a1, b0, b1 = a & 1, (a >> 1) & 1, b & 1, (b >> 1) & 1
    return (a0 * b0 ^ a1 * b1) | ((a0 * b1 ^ a1 * b0 ^ a1 * b1) << 1)


ARRAY = np.array([[a, b, a ^ b, a ^ field4_mul(2, b)] for a in range(4) for b in range(4)], dtype=int)


def oa_factors(rng, budget):
    if budget % 16:
        raise ValueError("Strength-2 array requires a budget divisible by 16")
    output = np.empty((budget, ORDER, DIM))
    for block in range(budget // 16):
        for mode in range(ORDER):
            q, r = np.linalg.qr(rng.normal(size=(DIM, DIM)))
            q *= np.where(np.diag(r) >= 0, 1.0, -1.0)
            output[16 * block:16 * (block + 1), mode, :] = np.sqrt(DIM) * q[:, ARRAY[:, mode]].T
    return output


def task(scenario, repeat, budgets, out):
    path = out / "runs" / f"{scenario}__{repeat}.json"
    if path.exists():
        item = json.loads(path.read_text())
        if (item.get("scenario"), item.get("repeat")) != (scenario, repeat):
            raise ValueError(f"Invalid checkpoint: {path}")
        return
    matrix = make_matrix(scenario)
    truth = float(np.trace(matrix))
    rows = []
    for budget in budgets:
        rng = np.random.default_rng(np.random.SeedSequence([repeat, budget, 400, 2191]))
        value = float(np.mean(quadratic(matrix, oa_factors(rng, budget))))
        rows.append({"scenario": scenario, "repeat": repeat, "budget": budget, "estimate": value,
                     "trace": truth, "error": value - truth, "squared_error": (value - truth) ** 2})
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps({"scenario": scenario, "repeat": repeat, "rows": rows}, allow_nan=False) + "\n")
    tmp.replace(path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--scenarios", nargs="+", choices=SCENARIOS, default=list(SCENARIOS))
    p.add_argument("--repeat-start", type=int, default=1000)
    p.add_argument("--repeats", type=int, default=1000)
    p.add_argument("--budgets", type=int, nargs="+", default=[16, 32, 64])
    p.add_argument("--jobs", type=int, default=20)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    if min(a.jobs, a.repeats) < 1 or a.repeat_start < 0 or any(x < 16 or x % 16 for x in a.budgets) or len(set(a.budgets)) != len(a.budgets) or len(set(a.scenarios)) != len(a.scenarios):
        p.error("jobs/repeats must be positive; budgets distinct multiples of 16; scenarios distinct")
    out = a.output.resolve()
    (out / "runs").mkdir(parents=True, exist_ok=True)
    cfg = {"scenarios": a.scenarios, "repeat_start": a.repeat_start, "repeats": a.repeats, "budgets": a.budgets}
    manifest = {"configuration": cfg, "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "tensor_study_sha256": hashlib.sha256((ROOT / "tensor_study.py").read_bytes()).hexdigest(),
                "parent_loader_sha256": hashlib.sha256((PARENT / "study.py").read_bytes()).hexdigest(),
                "data_sha256": {x.name: hashlib.sha256(x.read_bytes()).hexdigest() for x in sorted((PARENT / "data").glob("*.zip"))},
                "versions": {"python": sys.version, "numpy": np.__version__, "scipy": scipy.__version__, "pandas": pd.__version__, "sklearn": sklearn.__version__, "joblib": joblib.__version__, "platform": platform.platform()}}
    mf = out / "manifest.json"
    if mf.exists() and json.loads(mf.read_text()) != manifest:
        raise SystemExit("Output manifest differs; choose a new --output directory.")
    mf.write_text(json.dumps(manifest, indent=2) + "\n")
    tasks = [(s, r) for s in a.scenarios for r in range(a.repeat_start, a.repeat_start + a.repeats)]
    Parallel(n_jobs=a.jobs)(delayed(task)(s, r, a.budgets, out) for s, r in tasks)
    data = [json.loads((out / "runs" / f"{s}__{r}.json").read_text()) for s, r in tasks]
    pd.DataFrame([row for item in data for row in item["rows"]]).to_csv(out / "metrics.csv", index=False)
    print(f"Completed {len(tasks)} scenario/repeat tasks at {len(a.budgets)} budgets.")


if __name__ == "__main__":
    main()
