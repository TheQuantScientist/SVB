#!/usr/bin/env python3
"""Exact ANOVA components for quadratic forms in independent sign probes."""
import itertools
import numpy as np

from exact_anova import partial_trace_keep
from tensor_study import DIM, ORDER


def second_moment(matrix, modes):
    count = len(modes)
    a = partial_trace_keep(matrix, modes).reshape((DIM,) * (2 * count))
    total = 0.0
    for pairings in itertools.product(range(4), repeat=count):
        ra, ca, rb, cb, coeff = [], [], [], [], 1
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
                coeff *= -2
        total += coeff * np.einsum(a, ra + ca, a, rb + cb, [], optimize=True)
    return float(total)


def components(matrix):
    trace = float(np.trace(matrix))
    result = {}
    for count in range(1, ORDER + 1):
        for modes in itertools.combinations(range(ORDER), count):
            subset = frozenset(modes)
            variance = second_moment(matrix, modes) - trace ** 2
            value = variance - sum(v for previous, v in result.items() if previous < subset)
            tolerance = 1e-10 * max(trace ** 2, 1)
            if value < -tolerance:
                raise ValueError(f"Negative sign ANOVA contribution {modes}: {value}")
            result[subset] = max(float(value), 0.0)
    return result
