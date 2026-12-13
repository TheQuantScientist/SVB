#!/usr/bin/env python3
"""Tensor-product randomized Hadamard probing, sampled without replacement."""
import numpy as np

from sign_probes import HADAMARD
from tensor_study import DIM, N, ORDER


def global_factors(rng, budget):
    """Each probe is rank-one and has the independent tensor-sign marginal."""
    factors = np.empty((budget, ORDER, DIM))
    for start in range(0, budget, N):
        count = min(N, budget - start)
        signs = rng.choice(np.array([-1.0, 1.0]), size=(ORDER, DIM))
        selected = rng.permutation(N)[:count]
        indices = np.array(np.unravel_index(selected, (DIM,) * ORDER)).T
        for mode in range(ORDER):
            factors[start:start + count, mode, :] = signs[mode][None, :] * HADAMARD[:, indices[:, mode]].T
    return factors


def exact_variance_ratio(budget):
    """Variance divided by IID tensor-sign variance for independent blocks."""
    full, rem = divmod(budget, N)
    ordered_pairs = full * N * (N - 1) + rem * (rem - 1)
    return 1 - ordered_pairs / ((N - 1) * budget)
