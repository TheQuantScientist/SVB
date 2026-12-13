#!/usr/bin/env python3
import itertools
import unittest
import numpy as np
from design_weights import weights
from general_oa import array, interaction_weight


class DesignWeightTests(unittest.TestCase):
    def test_linear_array_formula(self):
        for q, k in ((4, 4), (4, 5), (8, 4)):
            actual = weights(array(q, k), q)
            for subset, value in actual.items():
                self.assertAlmostEqual(value, interaction_weight(q, len(subset)), places=11)

    def test_strength_three_binary_array(self):
        design = np.array([[a, b, c, a ^ b ^ c] for a, b, c in itertools.product(range(2), repeat=3)])
        result = weights(design, 2)
        for subset, value in result.items():
            self.assertAlmostEqual(value, 0.0 if len(subset) <= 3 else 8.0)

    def test_nonnegative_for_arbitrary_design(self):
        rng = np.random.default_rng(20016)
        for _ in range(30):
            design = rng.integers(0, 4, size=(11, 5))
            self.assertTrue(all(0 <= x <= 11 + 1e-12 for x in weights(design, 4).values()))

    def test_exact_psd_strength_three_counterexample(self):
        # Exhaust all 8^4 independent signed/permuted binary Hadamard frames.
        design = np.array([[a, b, c, a ^ b ^ c] for a, b, c in itertools.product(range(2), repeat=3)])
        hadamard = np.array([[1., 1.], [1., -1.]])
        swap = np.array([[0., 1.], [1., 0.]])
        frames = [np.diag(signs) @ hadamard[:, permutation]
                  for signs in itertools.product((-1., 1.), repeat=2)
                  for permutation in ((0, 1), (1, 0))]
        responses = np.array([[frame[:, j] @ swap @ frame[:, j] for j in range(2)] for frame in frames])
        values = []
        for indices in itertools.product(range(8), repeat=4):
            factors = np.column_stack([responses[indices[j], design[:, j]] for j in range(4)])
            values.append(float(np.mean(16 + .5 * np.prod(factors, axis=1))))
        # IID single-query variance is 64; eight independent queries have variance 8.
        self.assertAlmostEqual(np.mean(values), 16.)
        self.assertAlmostEqual(np.var(values) / 8., 8.)


if __name__ == "__main__":
    unittest.main()
