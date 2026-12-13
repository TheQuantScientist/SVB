#!/usr/bin/env python3
import unittest
import numpy as np

from global_frame import exact_variance_ratio, global_factors
from tensor_study import N, quadratic, tensor_vectors


class GlobalFrameTests(unittest.TestCase):
    def test_complete_frame_is_orthogonal_and_exact(self):
        rng = np.random.default_rng(774)
        f = global_factors(rng, N)
        vectors = tensor_vectors(f)
        np.testing.assert_allclose(vectors @ vectors.T, N * np.eye(N), atol=1e-10)
        z = rng.normal(size=(N, N))
        a = (z + z.T) / 2
        self.assertAlmostEqual(float(np.mean(quadratic(a, f))), float(np.trace(a)), places=9)

    def test_variance_ratio(self):
        self.assertAlmostEqual(exact_variance_ratio(64), 192 / 255)
        self.assertEqual(exact_variance_ratio(256), 0)
        self.assertEqual(exact_variance_ratio(512), 0)


if __name__ == "__main__":
    unittest.main()
