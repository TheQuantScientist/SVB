#!/usr/bin/env python3
"""Exact finite-dimensional sphere moments for the Hoeffding components."""
import itertools
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from tensor_study import DIM, ORDER, SCENARIOS, make_matrix, mode_variance


def partial_trace_keep(matrix, keep):
    tensor = matrix.reshape((DIM,) * (2 * ORDER))
    count = ORDER
    for j in reversed(range(ORDER)):
        if j not in keep:
            tensor = np.trace(tensor, axis1=j, axis2=j + count)
            count -= 1
    size = DIM ** len(keep)
    return tensor.reshape(size, size)


def second_moment_sphere(matrix, modes):
    """E[(tensor-sphere quadratic form)^2] by fourth-moment pairings."""
    t = len(modes)
    a = partial_trace_keep(matrix, modes).reshape((DIM,) * (2 * t))
    total = 0.0
    for pairings in itertools.product(range(3), repeat=t):
        rows_a, cols_a, rows_b, cols_b = [], [], [], []
        for j, case in enumerate(pairings):
            x, y = 2 * j, 2 * j + 1
            if case == 0:
                rows_a.append(x); cols_a.append(x); rows_b.append(y); cols_b.append(y)
            elif case == 1:
                rows_a.append(x); cols_a.append(y); rows_b.append(x); cols_b.append(y)
            else:
                rows_a.append(x); cols_a.append(y); rows_b.append(y); cols_b.append(x)
        total += np.einsum(a, rows_a + cols_a, a, rows_b + cols_b, [], optimize=True)
    return float(total * (DIM / (DIM + 2)) ** t)


def anova_components(matrix):
    trace = float(np.trace(matrix))
    components = {}
    for count in range(1, ORDER + 1):
        for mode_tuple in itertools.combinations(range(ORDER), count):
            subset = frozenset(mode_tuple)
            conditional_variance = second_moment_sphere(matrix, mode_tuple) - trace ** 2
            component = conditional_variance - sum(value for prev, value in components.items() if prev < subset)
            tol = 1e-10 * max(trace ** 2, 1)
            if component < -tol:
                raise ValueError(f"Negative ANOVA component {mode_tuple}: {component}")
            components[subset] = max(component, 0.0)
    return components


def main():
    rows = []
    for scenario in SCENARIOS:
        matrix = make_matrix(scenario)
        components = anova_components(matrix)
        for mode in range(ORDER):
            np.testing.assert_allclose(components[frozenset([mode])], mode_variance(matrix, mode), atol=1e-8, rtol=1e-6)
        iid = sum(components.values())
        covariance = sum(value * (-1 / (DIM - 1)) ** len(subset) for subset, value in components.items())
        for budget in (16, 32, 64):
            rows.append({"scenario": scenario, "budget": budget, "single_query_variance": iid,
                         "theory_iid_mse": iid / budget,
                         "theory_all_modes_mse": (iid + (DIM - 1) * covariance) / budget,
                         "theory_fixed_mode0_mse": (iid - components[frozenset([0])]) / budget,
                         "theory_oracle_mode_mse": (iid - max(components[frozenset([j])] for j in range(ORDER))) / budget,
                         "all_modes_covariance": covariance})
    out = Path("results/replication/exact_variances.csv")
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"Wrote {out}; exact moment and partial-trace identities passed.")


if __name__ == "__main__":
    main()
