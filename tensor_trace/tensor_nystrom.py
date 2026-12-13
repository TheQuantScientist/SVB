#!/usr/bin/env python3
"""Tensor-query Nyström residual estimator; no dense input queries required."""
import numpy as np

from sign_probes import array_factors
from tensor_study import independent_factors, tensor_vectors


def estimate(matrix, budget, rng, residual_method="iid"):
    """Unbiased for fixed PSD matrix; `matrix @ v` is the tensor-input oracle.

    Uses a 16-query independent sketch whenever budget >= 32. For budget 16,
    there is no sketch. All remaining queries estimate the trace of A minus
    the Nyström surrogate. The full oracle output A@v is used; this is not
    a scalar-quadratic-query-only method.
    """
    if budget < 16 or budget % 16:
        raise ValueError("budget must be a positive multiple of 16")
    sketch_count = 16 if budget >= 32 else 0
    correction_count = budget - sketch_count
    if sketch_count:
        sketch = tensor_vectors(independent_factors(rng, sketch_count, "rademacher")).T
        y = matrix @ sketch
        w = (sketch.T @ y)
        w = (w + w.T) / 2
        eigenvalues, eigenvectors = np.linalg.eigh(w)
        tolerance = np.finfo(float).eps * max(w.shape) * max(float(np.max(np.abs(eigenvalues))), 1.0)
        if np.min(eigenvalues) < -100 * tolerance:
            raise ValueError("Nyström comparator requires a PSD operator")
        keep = eigenvalues > tolerance
        factors = (y @ eigenvectors[:, keep]) / np.sqrt(eigenvalues[keep])[None, :]
        approx_trace = float(np.sum(factors ** 2))
    else:
        factors = np.empty((len(matrix), 0))
        approx_trace = 0.0
    residual_factors = (array_factors(rng, correction_count) if residual_method == "array"
                        else independent_factors(rng, correction_count, "rademacher"))
    probes = tensor_vectors(residual_factors)
    quadratic = np.einsum("ij,ji->i", probes, matrix @ probes.T, optimize=True)
    quadratic -= np.sum((probes @ factors) ** 2, axis=1)
    return approx_trace + float(np.mean(quadratic))
