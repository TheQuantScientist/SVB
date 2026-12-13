#!/usr/bin/env python3
"""Verify effective-dimension queries through data-level Hessian-vector CG."""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse.linalg import LinearOperator, cg

from sign_probes import array_factors
from tensor_study import independent_factors, tensor_vectors


def hessian_matvec(x, probabilities, vector, ridge=0.001):
    w = vector.reshape(4, 64)
    scores = x @ w.T
    mean = np.sum(probabilities * scores, axis=1)
    weighted = probabilities * (scores - mean[:, None])
    return (weighted.T @ x / len(x)).reshape(-1) + ridge * vector


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models", type=Path, required=True)
    p.add_argument("--operators", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--split", type=int, default=100)
    p.add_argument("--budget", type=int, default=16)
    p.add_argument("--repeats", type=int, default=2)
    p.add_argument("--shift", type=float, default=0.1)
    p.add_argument("--rtol", type=float, default=1e-9)
    args = p.parse_args()
    if args.output.exists():
        raise SystemExit("Output exists; use a new output file")
    if args.budget < 16 or args.budget % 16 or args.repeats < 1:
        p.error("budget must be a positive multiple of 16; repeats must be positive")
    rows = []
    for model in sorted(args.models.glob("*.npz")):
        with np.load(model) as data:
            x, probability = data["x"], data["probabilities"]
            metadata = json.loads(str(data["metadata"]))
        if metadata["split_seed"] != args.split:
            continue
        with np.load(args.operators / model.name) as data:
            reference, reference_meta = data["hessian"], json.loads(str(data["metadata"]))
        if reference_meta.get("target_operator") != "effective" or reference_meta.get("spectral_shift") != args.shift:
            raise ValueError(f"Reference operator does not match requested shift: {model.name}")
        operator = LinearOperator((256, 256), matvec=lambda v: hessian_matvec(x, probability, v) + args.shift * v, dtype=float)
        for repeat in range(args.repeats):
            for method in ("sign_iid", "sign_array"):
                rng = np.random.default_rng(np.random.SeedSequence([args.split, repeat, args.budget, 1 if method == "sign_iid" else 2, 87712]))
                before = time.perf_counter()
                factors = independent_factors(rng, args.budget, "rademacher") if method == "sign_iid" else array_factors(rng, args.budget)
                probes = tensor_vectors(factors)
                estimates, iterations, max_error = [], 0, 0.0
                for z in probes:
                    niter = [0]
                    def callback(_):
                        niter[0] += 1
                    solution, info = cg(operator, z, rtol=args.rtol, atol=0.0, maxiter=500, callback=callback)
                    if info != 0:
                        raise RuntimeError(f"CG did not converge for {model.name}: info={info}")
                    az = z - args.shift * solution
                    reference_az = reference @ z  # Validation only; not used by CG or the estimate.
                    relerr = float(np.linalg.norm(az - reference_az) / max(np.linalg.norm(reference_az), 1e-15))
                    if relerr > 1e-6:
                        raise AssertionError(f"Effective operator error {relerr} for {model.name}")
                    max_error = max(max_error, relerr)
                    iterations += niter[0]
                    estimates.append(float(z @ az))
                elapsed = time.perf_counter() - before
                rows.append({"task": metadata["task"], "split_seed": args.split, "repeat": repeat, "method": method,
                             "budget": args.budget, "seconds_including_validation": elapsed, "hessian_matvecs": iterations,
                             "max_relative_operator_error": max_error, "estimate": float(np.mean(estimates)),
                             "exact_trace": reference_meta["trace"]})
        print(f"checked {model.name}", flush=True)
    if not rows:
        raise ValueError("No matching models")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.output, index=False)
    print(f"Saved {len(rows)} data-level CG checks to {args.output}")


if __name__ == "__main__":
    main()
