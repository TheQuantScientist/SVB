#!/usr/bin/env python3
"""Exact finite-enumeration audit of Hadamard-frame moments and array weights."""
import itertools
from collections import defaultdict
from fractions import Fraction

import numpy as np
from scipy.linalg import hadamard

from orthogonal_array import ARRAY


def main():
    h = hadamard(4)
    conditioned = defaultdict(list)
    for signs in itertools.product([-1, 1], repeat=4):
        for permutation in itertools.permutations(range(4)):
            frame = np.asarray(signs)[:, None] * h[:, permutation]
            u, v = frame[:, 0], frame[:, 1]
            conditioned[tuple(u)].append(np.outer(v, v))
    assert len(conditioned) == 16
    for u, values in conditioned.items():
        assert len(values) == 24
        expectation = np.mean(values, axis=0)
        truth = (4 * np.eye(4) - np.outer(u, u)) / 3
        np.testing.assert_allclose(expectation, truth, atol=1e-15, rtol=0)
    for size, expected in ((1, Fraction(0)), (2, Fraction(0)), (3, Fraction(16, 9)), (4, Fraction(16, 27))):
        for subset in itertools.combinations(range(4), size):
            total = Fraction(0)
            for i in range(16):
                for j in range(16):
                    product = Fraction(1)
                    for k in subset:
                        product *= Fraction(1) if ARRAY[i, k] == ARRAY[j, k] else Fraction(-1, 3)
                    total += product
            assert total / 16 == expected, (subset, total / 16, expected)
    print("Verified all 384 Hadamard frames and all exact array interaction weights.")


if __name__ == "__main__":
    main()
