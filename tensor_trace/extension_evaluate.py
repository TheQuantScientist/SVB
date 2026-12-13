#!/usr/bin/env python3
"""Five-mode exact sign variances and equal-budget unrestricted Hutch++."""
import os
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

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

from general_oa import factors, interaction_weight
from walsh_anova import coefficients, components

ROOT = Path(__file__).resolve().parent
DIMS = (4, 4, 4, 4, 4)
N = 1024
BUDGETS = (32, 64, 128)
MC_BUDGETS = (64, 128)


def tensor_rows(factors_):
    rows = factors_[:, 0, :]
    for mode in range(1, factors_.shape[1]):
        rows = (rows[:, :, None] * factors_[:, mode, None, :]).reshape(len(rows), -1)
    return rows


def array_probe(rng, count):
    if count % 16:
        raise ValueError("budget must be divisible by 16")
    return tensor_rows(np.concatenate([factors(rng, 4, 5) for _ in range(count // 16)]))


def direct_array(a, budget, rng):
    z = array_probe(rng, budget)
    return float(np.einsum("ij,ij->", z @ a, z) / budget)


def hutchpp(a, budget, rng):
    k = budget // 3
    s = rng.normal(size=(N, k))
    q, _ = np.linalg.qr(a @ s, mode="reduced")
    aq = a @ q
    g = rng.normal(size=(N, k))
    residual = g - q @ (q.T @ g)
    return float(np.sum(q * aq) + np.sum(residual * (a @ residual)) / k)


def evaluate(model_path, output, repeats):
    path = output / "runs" / f"{model_path.stem}.json"
    if path.exists():
        saved = json.loads(path.read_text())
        if saved["model"] != model_path.name or saved["repeats"] != repeats:
            raise ValueError(f"Mismatched cached run {path}")
        print("cached", path.name, flush=True)
        return
    with np.load(model_path) as data:
        a, meta = data["operator"], json.loads(str(data["metadata"]))
    if a.shape != (N, N) or not np.allclose(a, a.T, atol=1e-12):
        raise ValueError(f"Unexpected operator in {model_path}")
    weights, _ = coefficients(a, DIMS)
    trace = float(np.trace(a))
    if not np.isclose(weights[0], trace, rtol=1e-11, atol=1e-11):
        raise AssertionError("Walsh constant term disagrees with trace")
    component = components(a, DIMS)
    total = sum(component.values())
    vorder = {size: sum(value for subset, value in component.items() if len(subset) == size)
              for size in range(1, 6)}
    array_single = sum(interaction_weight(4, len(subset)) * value for subset, value in component.items())
    dense_single = 2 * (np.sum(a * a) - np.sum(np.diag(a) ** 2))
    exact = []
    for budget in BUDGETS:
        row = {"task": meta["task"], "split_seed": meta["split_seed"], "budget": budget,
               "trace": trace, "accuracy": meta["heldout_accuracy"], "iid_mse": total / budget,
               "array_mse": array_single / budget, "global_mse": total / budget * (N - budget) / (N - 1),
               "class_frame_mse": (total - component[frozenset([0])]) / budget,
               "dense_mse": dense_single / budget}
        row.update({f"v{order}": value for order, value in vorder.items()})
        exact.append(row)
    model_key = int.from_bytes(hashlib.sha256(model_path.name.encode()).digest()[:4], "big")
    samples = []
    for budget in MC_BUDGETS:
        for repeat in range(repeats):
            for method in ("array", "hutchpp"):
                code = 1 if method == "array" else 2
                rng = np.random.default_rng(np.random.SeedSequence([225607, model_key, budget, repeat, code]))
                value = direct_array(a, budget, rng) if method == "array" else hutchpp(a, budget, rng)
                samples.append({"task": meta["task"], "split_seed": meta["split_seed"], "budget": budget,
                                "repeat": repeat, "method": method, "estimate": value,
                                "squared_error": (value - trace) ** 2})
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps({"model": model_path.name, "repeats": repeats, "exact": exact,
                                "samples": samples}, allow_nan=False) + "\n")
    temp.replace(path)
    print("completed", model_path.name, flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--repeats", type=int, default=128)
    p.add_argument("--jobs", type=int, default=20)
    a = p.parse_args()
    if a.repeats < 1 or a.jobs < 1:
        p.error("jobs and repeats must be positive")
    models = sorted(a.models.resolve().glob("*.npz"))
    if len(models) != 16:
        raise ValueError(f"Expected all 16 prespecified models, found {len(models)}")
    out = a.output.resolve()
    (out / "runs").mkdir(parents=True, exist_ok=True)
    sources = ("extension_evaluate.py", "general_oa.py", "walsh_anova.py", "EXTENSION_PROTOCOL.md")
    manifest = {"source_sha256": {x: hashlib.sha256((ROOT / x).read_bytes()).hexdigest() for x in sources},
                "model_sha256": {x.name: hashlib.sha256(x.read_bytes()).hexdigest() for x in models},
                "budgets": BUDGETS, "mc_budgets": MC_BUDGETS, "repeats": a.repeats,
                "versions": {"python": sys.version, "numpy": np.__version__, "pandas": pd.__version__,
                             "scipy": scipy.__version__, "sklearn": sklearn.__version__,
                             "joblib": joblib.__version__, "platform": platform.platform()}}
    mf = out / "manifest.json"
    manifest = json.loads(json.dumps(manifest))
    if mf.exists() and json.loads(mf.read_text()) != manifest:
        raise SystemExit("Manifest differs; choose a new output directory")
    mf.write_text(json.dumps(manifest, indent=2) + "\n")
    Parallel(n_jobs=a.jobs)(delayed(evaluate)(m, out, a.repeats) for m in models)
    data = [json.loads((out / "runs" / f"{m.stem}.json").read_text()) for m in models]
    exact = pd.DataFrame(row for result in data for row in result["exact"])
    samples = pd.DataFrame(row for result in data for row in result["samples"])
    exact.to_csv(out / "exact.csv", index=False)
    samples.to_csv(out / "samples.csv", index=False)
    print("Completed", len(data), "models,", len(exact), "exact rows and", len(samples), "sample records.")


if __name__ == "__main__":
    main()
