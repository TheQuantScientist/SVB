#!/usr/bin/env python3
"""Exact tensor-sign ANOVA via coefficients in a Walsh basis.

This is an independent route from sign_anova.py's fourth-moment contractions.
It materializes the operator and O(N^2) index arrays; it is a validation tool.
"""
import itertools
import numpy as np


def coefficients(matrix, dims):
    dims = tuple(dims)
    n = int(np.prod(dims))
    if matrix.shape != (n, n):
        raise ValueError("matrix shape does not match tensor dimensions")
    coordinate = np.array(np.unravel_index(np.arange(n), dims)).T
    bases = [1 + d * (d - 1) // 2 for d in dims]
    key = np.zeros((n, n), dtype=np.int32)
    stride = 1
    for j, (d, base) in enumerate(zip(dims, bases)):
        code = np.zeros((d, d), dtype=np.int32)
        for idx, (a, b) in enumerate(itertools.combinations(range(d), 2), start=1):
            code[a, b] = code[b, a] = idx
        digit = coordinate[:, j]
        key += stride * code[digit[:, None], digit[None, :]]
        stride *= base
    if stride > np.iinfo(np.int32).max:
        raise ValueError("coefficient index exceeds implementation limit")
    weights = np.bincount(key.ravel(), weights=matrix.ravel(), minlength=stride)
    return weights, bases


def components(matrix, dims):
    weights, bases = coefficients(matrix, dims)
    index = np.arange(len(weights))
    mask = np.zeros(len(index), dtype=np.int32)
    for j, base in enumerate(bases):
        digit, index = index % base, index // base
        mask |= (digit != 0).astype(np.int32) << j
    sums = np.bincount(mask, weights=weights * weights, minlength=1 << len(dims))
    return {frozenset(j for j in range(len(dims)) if bits & (1 << j)): float(sums[bits])
            for bits in range(1, 1 << len(dims))}
