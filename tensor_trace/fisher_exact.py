#!/usr/bin/env python3
"""Exact fourth moments and matrix-free consistency for fitted Hessians."""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

from exact_anova import anova_components
from analyze_oa import exact_oa_mse
from tensor_study import DIM, ORDER, mode_variance


def rademacher_variance(matrix):
    """Contract independent mode Rademacher fourth moments exactly."""
    a = matrix.reshape((DIM,) * (2 * ORDER))
    total = 0.0
    # E[u_a u_b u_c u_d] = delta_ab delta_cd + delta_ac delta_bd
    #                          + delta_ad delta_bc - 2 delta_abcd.
    for pairings in itertools.product(range(4), repeat=ORDER):
        ra, ca, rb, cb, coefficient = [], [], [], [], 1
        for j, case in enumerate(pairings):
            x, y = 2 * j, 2 * j + 1
            if case == 0:
                ra.append(x); ca.append(x); rb.append(y); cb.append(y)
            elif case == 1:
                ra.append(x); ca.append(y); rb.append(x); cb.append(y)
            elif case == 2:
                ra.append(x); ca.append(y); rb.append(y); cb.append(x)
            else:
                ra.append(x); ca.append(x); rb.append(x); cb.append(x)
                coefficient *= -2
        total += coefficient * np.einsum(a, ra + ca, a, rb + cb, [], optimize=True)
    return max(0.0, float(total - np.trace(matrix) ** 2))


def implicit_quadratic(x, probabilities, vector, ridge=1e-3):
    a = vector.reshape(4, 64)
    scores = x @ a.T
    mean = np.sum(probabilities * scores, axis=1)
    variance = np.sum(probabilities * scores * scores, axis=1) - mean ** 2
    return float(np.mean(variance) + ridge * np.sum(vector ** 2))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("models", type=Path)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    rng = np.random.default_rng(4441)
    rows = []
    for path in sorted(args.models.glob("*.npz")):
        d = np.load(path)
        a, x, probs = d["hessian"], d["x"], d["probabilities"]
        metadata = json.loads(str(d["metadata"]))
        for _ in range(3):
            v = rng.normal(size=a.shape[0])
            np.testing.assert_allclose(v @ a @ v, implicit_quadratic(x, probs, v), atol=1e-8, rtol=1e-9)
        component = anova_components(a)
        total = sum(component.values())
        mode0 = component[frozenset([0])]
        np.testing.assert_allclose(mode0, mode_variance(a, 0), rtol=1e-6, atol=1e-7)
        rademacher = rademacher_variance(a)
        dense = 2 * (np.sum(a * a) - np.sum(np.diag(a) ** 2))
        oa = exact_oa_mse(component, 1)
        rows.append({**metadata, "sphere_single_variance": total, "class_frame_variance_ratio": (total - mode0) / total,
                     "tensor_rademacher_variance_ratio": rademacher / total,
                     "dense_rademacher_variance_ratio": dense / total, "oa_variance_ratio": oa / total,
                     "optimal_mode": int(np.argmax([component[frozenset([j])] for j in range(4)])),
                     "mode0_fraction": mode0 / total})
    if not rows:
        raise ValueError("No model files found")
    pd.DataFrame(rows).to_csv(args.output, index=False)
    print(pd.DataFrame(rows)[["task", "split_seed", "heldout_accuracy", "class_frame_variance_ratio", "tensor_rademacher_variance_ratio", "dense_rademacher_variance_ratio", "oa_variance_ratio"]].to_string(index=False))


if __name__ == "__main__":
    main()
