#!/usr/bin/env python3
"""Tensor-structured trace estimation at equal quadratic-query budgets."""
import os
for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_key] = "1"

import argparse
import hashlib
import importlib.util
import json
import math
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
from sklearn.kernel_approximation import RBFSampler
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent
PARENT = ROOT.parent
spec = importlib.util.spec_from_file_location("conformal_study_loader", PARENT / "study.py")
parent_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(parent_module)
load_data = parent_module.load_data

DIM = 4
ORDER = 4
N = DIM ** ORDER
SYNTHETIC = ("one_mode", "multimode", "interaction", "interaction2", "diagonal", "random_psd", "random_indefinite")
REAL = ("wine_red", "wine_white", "concrete", "power", "energy")
SCENARIOS = SYNTHETIC + REAL
METHODS = ("sphere_iid", "sphere_frame_mode0", "sphere_frame_oracle", "sphere_frame_pilot", "sphere_frame_all", "rademacher_tensor", "gaussian_tensor", "rademacher_dense")


def kron_all(factors):
    result = np.array([[1.0]])
    for factor in factors:
        result = np.kron(result, factor)
    return result


@lru_cache(maxsize=len(SCENARIOS))
def make_matrix(scenario):
    """One fixed instance per scenario, shared across repetitions and methods."""
    rng = np.random.default_rng(456812)
    identity = np.eye(DIM)
    base = np.diag([0.3, 0.7, 1.4, 2.1])
    rotation, _ = np.linalg.qr(rng.normal(size=(DIM, DIM)))
    directional = rotation @ base @ rotation.T
    if scenario == "one_mode":
        matrix = kron_all([identity, identity, directional, identity])
    elif scenario == "multimode":
        matrix = sum(kron_all([directional if j == k else identity for j in range(ORDER)]) * w
                     for k, w in enumerate([0.1, 0.3, 1.0, 0.6]))
    elif scenario == "interaction":
        contrast = rotation @ np.diag([-1, -1, 1, 1]) @ rotation.T
        matrix = np.eye(N) + 0.9 * kron_all([contrast] * ORDER)
    elif scenario == "interaction2":
        contrast = rotation @ np.diag([-1, -1, 1, 1]) @ rotation.T
        matrix = np.eye(N) + 0.9 * kron_all([contrast, contrast, identity, identity])
    elif scenario == "diagonal":
        matrix = np.diag(rng.lognormal(mean=0, sigma=0.8, size=N))
    elif scenario == "random_psd":
        b = rng.normal(size=(N, 64)) / math.sqrt(64)
        matrix = b @ b.T + 0.1 * np.eye(N)
    elif scenario == "random_indefinite":
        b = rng.normal(size=(N, N)) / math.sqrt(N)
        matrix = (b + b.T) / 2 + np.eye(N)
    elif scenario in REAL:
        x, _, _ = load_data(scenario, seed=0, n_synthetic=5000)
        if len(x) > 1500:
            x = x[rng.choice(len(x), size=1500, replace=False)]
        x = StandardScaler().fit_transform(x)
        phi = RBFSampler(gamma=1 / x.shape[1], n_components=N, random_state=1729).fit_transform(x)
        matrix = phi.T @ phi / len(phi) + 0.001 * np.eye(N)
    else:
        raise ValueError(scenario)
    return np.asarray(matrix, dtype=np.float64)


def partial_trace(matrix, mode, dim=DIM, order=ORDER):
    tensor = matrix.reshape((dim,) * (2 * order))
    count = order
    for j in reversed(range(order)):
        if j != mode:
            tensor = np.trace(tensor, axis1=j, axis2=j + count)
            count -= 1
    return tensor


def mode_variance(matrix, mode):
    b = partial_trace(matrix, mode)
    b = (b + b.T) / 2
    centered = b - np.trace(b) * np.eye(DIM) / DIM
    return float(2 * DIM / (DIM + 2) * np.sum(centered * centered))


def independent_factors(rng, count, distribution="sphere"):
    if distribution == "rademacher":
        return rng.choice(np.array([-1.0, 1.0]), size=(count, ORDER, DIM))
    z = rng.normal(size=(count, ORDER, DIM))
    if distribution == "sphere":
        z *= math.sqrt(DIM) / np.linalg.norm(z, axis=2, keepdims=True)
    elif distribution != "gaussian":
        raise ValueError(distribution)
    return z


def frame_factors(rng, count, mode):
    z = independent_factors(rng, count)
    for start in range(0, count, DIM):
        width = min(DIM, count - start)
        q, r = np.linalg.qr(rng.normal(size=(DIM, DIM)))
        # Sign correction makes Q Haar on the orthogonal group.
        q *= np.where(np.diag(r) >= 0, 1.0, -1.0)
        z[start:start + width, mode, :] = math.sqrt(DIM) * q[:, :width].T
    return z


def all_frame_factors(rng, count):
    z = independent_factors(rng, count)
    for mode in range(ORDER):
        for start in range(0, count, DIM):
            width = min(DIM, count - start)
            q, r = np.linalg.qr(rng.normal(size=(DIM, DIM)))
            q *= np.where(np.diag(r) >= 0, 1.0, -1.0)
            z[start:start + width, mode, :] = math.sqrt(DIM) * q[:, :width].T
    return z


def tensor_vectors(factors):
    z = factors[:, 0, :]
    for j in range(1, ORDER):
        z = (z[:, :, None] * factors[:, j, None, :]).reshape(len(z), -1)
    return z


def quadratic(matrix, factors):
    v = tensor_vectors(factors)
    return np.einsum("ij,ji->i", v, matrix @ v.T, optimize=True)


def select_mode(pilot_factors, pilot_scores):
    # E[q (u u^T-I)] is proportional to the traceless mode partial trace.
    centered = pilot_scores - np.mean(pilot_scores)
    b = np.einsum("n,nki,nkj->kij", centered, pilot_factors, pilot_factors, optimize=True) / len(pilot_scores)
    b -= np.trace(b, axis1=1, axis2=2)[:, None, None] * np.eye(DIM)[None, :, :] / DIM
    return int(np.argmax(np.sum(b * b, axis=(1, 2))))


def estimate(matrix, budget, method, rng, oracle_mode):
    start = time.perf_counter()
    selected = None
    if method == "rademacher_dense":
        v = rng.choice(np.array([-1.0, 1.0]), size=(budget, N))
        values = np.einsum("ij,ji->i", v, matrix @ v.T, optimize=True)
    elif method in ("sphere_iid", "rademacher_tensor", "gaussian_tensor"):
        dist = {"sphere_iid": "sphere", "rademacher_tensor": "rademacher", "gaussian_tensor": "gaussian"}[method]
        values = quadratic(matrix, independent_factors(rng, budget, dist))
    elif method == "sphere_frame_all":
        values = quadratic(matrix, all_frame_factors(rng, budget))
    elif method == "sphere_frame_pilot":
        pilot_n = budget // 4
        pilot = independent_factors(rng, pilot_n)
        pilot_scores = quadratic(matrix, pilot)
        selected = select_mode(pilot, pilot_scores)
        final_scores = quadratic(matrix, frame_factors(rng, budget - pilot_n, selected))
        # Pilot reuse is unbiased: conditioned on all pilot observations,
        # each newly drawn frame probe has expected quadratic form tr(A).
        values = np.r_[pilot_scores, final_scores]
    else:
        selected = 0 if method == "sphere_frame_mode0" else oracle_mode
        values = quadratic(matrix, frame_factors(rng, budget, selected))
    return float(np.mean(values)), selected, time.perf_counter() - start


def run_trial(scenario, repeat, budgets):
    matrix = make_matrix(scenario)
    trace = float(np.trace(matrix))
    mode_vars = [mode_variance(matrix, k) for k in range(ORDER)]
    oracle_mode = int(np.argmax(mode_vars))
    # Seed independent streams by method and budget, with stable explicit numbering.
    rows = []
    for budget in budgets:
        for j, method in enumerate(METHODS):
            rng = np.random.default_rng(np.random.SeedSequence([repeat, budget, j, 2191]))
            result, mode, elapsed = estimate(matrix, budget, method, rng, oracle_mode)
            rows.append({"scenario": scenario, "repeat": repeat, "budget": budget, "method": method,
                         "trace": trace, "estimate": result, "error": result - trace,
                         "squared_error": (result - trace) ** 2, "absolute_error": abs(result - trace),
                         "seconds": elapsed, "selected_mode": mode, "oracle_mode": oracle_mode,
                         "mode_variance": mode_vars[0], "oracle_mode_variance": mode_vars[oracle_mode]})
    return {"scenario": scenario, "repeat": repeat, "mode_variances": mode_vars, "rows": rows}


def atomic_write(path, obj):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def job(scenario, repeat, budgets, output):
    file = output / "runs" / f"{scenario}__{repeat}.json"
    if file.exists():
        record = json.loads(file.read_text())
        if (record.get("scenario"), record.get("repeat")) != (scenario, repeat):
            raise ValueError(f"Invalid checkpoint: {file}")
        return f"cached {scenario} {repeat}"
    record = run_trial(scenario, repeat, budgets)
    atomic_write(file, record)
    return f"done {scenario} {repeat}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--scenarios", nargs="+", choices=SCENARIOS, default=list(SCENARIOS))
    p.add_argument("--repeats", type=int, default=500)
    p.add_argument("--repeat-start", type=int, default=0)
    p.add_argument("--budgets", type=int, nargs="+", default=[16, 32, 64])
    p.add_argument("--jobs", type=int, default=len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1))
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    if a.jobs < 1 or a.repeats < 1 or a.repeat_start < 0 or any(b < 4 for b in a.budgets) or len(set(a.budgets)) != len(a.budgets) or len(set(a.scenarios)) != len(a.scenarios):
        p.error("positive jobs/repeats, nonnegative repeat-start, distinct scenarios and budgets >= 4 required")
    output = a.output.resolve()
    (output / "runs").mkdir(parents=True, exist_ok=True)
    cfg = {"scenarios": a.scenarios, "repeats": a.repeats, "repeat_start": a.repeat_start, "budgets": a.budgets}
    manifest = {"configuration": cfg, "study_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "parent_loader_sha256": hashlib.sha256((PARENT / "study.py").read_bytes()).hexdigest(),
                "data_sha256": {x.name: hashlib.sha256(x.read_bytes()).hexdigest() for x in sorted((PARENT / "data").glob("*.zip"))},
                "versions": {"python": sys.version, "numpy": np.__version__, "scipy": scipy.__version__, "pandas": pd.__version__, "sklearn": sklearn.__version__, "joblib": joblib.__version__, "platform": platform.platform()}}
    path = output / "manifest.json"
    if path.exists() and json.loads(path.read_text()) != manifest:
        raise SystemExit("Output manifest differs; choose a new --output directory.")
    atomic_write(path, manifest)
    tasks = [(s, r) for s in a.scenarios for r in range(a.repeat_start, a.repeat_start + a.repeats)]
    print(f"Running {len(tasks)} scenario/repeat tasks on {a.jobs} workers", flush=True)
    for msg in Parallel(n_jobs=a.jobs, return_as="generator_unordered")(delayed(job)(s, r, a.budgets, output) for s, r in tasks):
        print(msg, flush=True)
    records = [json.loads((output / "runs" / f"{s}__{r}.json").read_text()) for s, r in tasks]
    pd.DataFrame([row for record in records for row in record["rows"]]).to_csv(output / "metrics.csv", index=False)
    print(f"Completed {len(tasks)} tasks; results in {output}", flush=True)


if __name__ == "__main__":
    main()
