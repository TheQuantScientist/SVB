#!/usr/bin/env python3
import itertools
import unittest
import numpy as np

from general_oa import array, factors, gf_multiply, interaction_weight


class GeneralOATests(unittest.TestCase):
    def test_field_inverses(self):
        for q in (2, 4, 8, 16):
            for a in range(1, q):
                self.assertTrue(any(gf_multiply(a, b, q) == 1 for b in range(1, q)))

    def test_strength_and_weights(self):
        for q in (4, 8, 16):
            oa = array(q, 4)
            for a, b in itertools.combinations(range(4), 2):
                self.assertEqual(len(set(map(tuple, oa[:, [a, b]]))), q * q)
            for size in (1, 2, 3, 4):
                for subset in itertools.combinations(range(4), size):
                    kernel = np.ones((q * q, q * q))
                    for j in subset:
                        kernel *= np.where(oa[:, j, None] == oa[None, :, j], 1, -1 / (q - 1))
                    self.assertAlmostEqual(float(kernel.sum()) / (q * q), interaction_weight(q, size), places=10)

    def test_fixed_q4_implementation_matches_old_array(self):
        from orthogonal_array import ARRAY
        np.testing.assert_array_equal(array(4, 4), ARRAY)

    def test_valid_tensor_sign_factors(self):
        for q in (4, 8, 16):
            a = factors(np.random.default_rng(q), q, 4)
            self.assertEqual(a.shape, (q * q, 4, q))
            self.assertTrue(np.all(np.abs(a) == 1))


if __name__ == "__main__":
    unittest.main()
