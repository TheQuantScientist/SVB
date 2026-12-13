#!/usr/bin/env python3
import unittest
import numpy as np

from tensor_nystrom import estimate


class NystromTests(unittest.TestCase):
    def test_identity_without_sketch_is_exact_for_both_corrections(self):
        a = np.eye(256)
        for method in ("iid", "array"):
            result = estimate(a, 16, np.random.default_rng(9102), method)
            self.assertAlmostEqual(result, np.trace(a), places=9)

    def test_rejects_indefinite_sketch(self):
        a = -np.eye(256)
        with self.assertRaisesRegex(ValueError, "PSD"):
            estimate(a, 64, np.random.default_rng(7), "iid")

    def test_empirical_unbiasedness(self):
        rng = np.random.default_rng(102)
        b = rng.normal(size=(256, 20)) / np.sqrt(20)
        a = b @ b.T + 0.1 * np.eye(256)
        for method in ("iid", "array"):
            values = np.array([estimate(a, 32, np.random.default_rng(i + 500), method) for i in range(300)])
            se = values.std(ddof=1) / np.sqrt(len(values))
            self.assertLess(abs(values.mean() - np.trace(a)), 5 * se)


if __name__ == "__main__":
    unittest.main()
