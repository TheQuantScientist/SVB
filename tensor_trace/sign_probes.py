#!/usr/bin/env python3
"""Rademacher-marginal Hadamard frames under rank-one tensor queries."""
import math
import numpy as np
from scipy.linalg import hadamard

from orthogonal_array import ARRAY
from tensor_study import DIM, ORDER, independent_factors, quadratic

HADAMARD = hadamard(DIM).astype(float)


def sign_frame(rng):
    """Uniformly permuted orthogonal sign columns with iid sign marginals."""
    signs = rng.choice(np.array([-1.0, 1.0]), size=DIM)
    perm = rng.permutation(DIM)
    return signs[:, None] * HADAMARD[:, perm]


def single_mode_factors(rng, budget, mode):
    factors = independent_factors(rng, budget, "rademacher")
    for start in range(0, budget, DIM):
        frame = sign_frame(rng)
        width = min(DIM, budget - start)
        factors[start:start + width, mode, :] = frame[:, :width].T
    return factors


def array_factors(rng, budget):
    if budget % 16:
        raise ValueError("Array requires a budget divisible by 16")
    factors = np.empty((budget, ORDER, DIM))
    for block in range(budget // 16):
        for mode in range(ORDER):
            frame = sign_frame(rng)
            factors[16 * block:16 * (block + 1), mode, :] = frame[:, ARRAY[:, mode]].T
    return factors


def hutchpp(matrix, budget, rng):
    """Unrestricted-vector Hutch++ baseline, at most 3 floor(budget/3) matvecs."""
    size = budget // 3
    s = rng.normal(size=(len(matrix), size))
    q, _ = np.linalg.qr(matrix @ s, mode="reduced")
    a_q = matrix @ q
    exact = float(np.sum(q * a_q))
    g = rng.normal(size=(len(matrix), size))
    residual = g - q @ (q.T @ g)
    return exact + float(np.sum(residual * (matrix @ residual)) / size)


def estimate(matrix, budget, method, rng):
    if method == "sign_iid":
        values = quadratic(matrix, independent_factors(rng, budget, "rademacher"))
    elif method == "sign_frame_class":
        values = quadratic(matrix, single_mode_factors(rng, budget, 0))
    elif method == "sign_array":
        values = quadratic(matrix, array_factors(rng, budget))
    elif method == "dense_rademacher":
        v = rng.choice(np.array([-1.0, 1.0]), size=(budget, len(matrix)))
        values = np.einsum("ij,ji->i", v, matrix @ v.T, optimize=True)
    elif method == "hutchpp":
        return hutchpp(matrix, budget, rng)
    else:
        raise ValueError(method)
    return float(np.mean(values))
