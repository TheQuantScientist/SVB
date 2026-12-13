#!/usr/bin/env python3
"""Factorized PSD three-mode counterexample at q=4,8,16; no dense matrices."""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.linalg import hadamard

from general_oa import array, interaction_weight


def block(q, batch, size):
    rng = np.random.default_rng(np.random.SeedSequence([q, batch, 71612]))
    m = q * q
    # C swaps adjacent coordinates. For sign vector u, u^T C u=2 sum u_2i u_(2i+1).
    iid = rng.choice(np.array([-1.0, 1.0]), size=(size, m, 3, q))
    terms = 2 * np.sum(iid[..., ::2] * iid[..., 1::2], axis=-1)
    err_iid = 0.9 * q * np.mean(np.prod(terms, axis=-1), axis=1)
    signs = rng.choice(np.array([-1.0, 1.0]), size=(size, 3, q))
    permutations = np.argsort(rng.random(size=(size, 3, q)), axis=-1)
    frame = signs[..., :, None] * hadamard(q)[None, None, :, :]
    frame = np.take_along_axis(frame, permutations[:, :, None, :], axis=-1)
    index = array(q, 4)
    response = np.ones((size, m))
    for j in range(3):
        probes = np.take(frame[:, j, :, :], index[:, j], axis=-1).transpose(0, 2, 1)
        response *= 2 * np.sum(probes[..., ::2] * probes[..., 1::2], axis=-1)
    err_oa = 0.9 * q * np.mean(response, axis=1)
    return np.column_stack([err_iid ** 2, err_oa ** 2])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--batches", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=100)
    p.add_argument("--jobs", type=int, default=20)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if min(args.batches, args.batch_size, args.jobs) <= 0 or args.output.exists():
        p.error("positive counts and a new output path are required")
    rows = []
    for q in (4, 8, 16):
        data = np.vstack(Parallel(n_jobs=args.jobs)(delayed(block)(q, i, args.batch_size) for i in range(args.batches)))
        iid, oa = float(data[:, 0].mean()), float(data[:, 1].mean())
        ratio = oa / iid
        se = float(np.std(data[:, 1] - ratio * data[:, 0], ddof=1) / np.sqrt(len(data)) / iid)
        rows.append({"mode_size": q, "tensor_dimension": q ** 4, "query_budget": q ** 2, "repetitions": len(data),
                     "iid_mse": iid, "oa_mse": oa, "empirical_ratio": ratio,
                     "ratio_low": ratio - 1.96 * se, "ratio_high": ratio + 1.96 * se,
                     "exact_iid_mse": 6.48 * q ** 3, "exact_ratio": interaction_weight(q, 3)})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.output, index=False)
    args.output.with_suffix(".manifest.json").write_text(json.dumps({"source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "batches": args.batches, "batch_size": args.batch_size, "rng": "SeedSequence([q,batch,71612])"}, indent=2) + "\n")
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
