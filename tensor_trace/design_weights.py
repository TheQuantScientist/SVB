#!/usr/bin/env python3
"""Variance weights of arbitrary finite symbol designs with signed frames."""
import itertools
import numpy as np


def weights(design, q):
    design = np.asarray(design)
    if design.ndim != 2 or not len(design) or q < 2:
        raise ValueError("Expected nonempty two-dimensional design and q >= 2")
    if not np.issubdtype(design.dtype, np.integer) or np.any((design < 0) | (design >= q)):
        raise ValueError("Design symbols must be integers in 0,...,q-1")
    count, modes = design.shape
    same = design[:, None, :] == design[None, :, :]
    kernel = np.where(same, 1.0, -1.0 / (q - 1))
    out = {}
    for order in range(1, modes + 1):
        for subset in itertools.combinations(range(modes), order):
            w = float(np.prod(kernel[:, :, subset], axis=2).sum() / count)
            if w < -1e-10:
                raise AssertionError(f"Unexpected negative weight: {subset}, {w}")
            out[subset] = max(w, 0.0)
    return out
