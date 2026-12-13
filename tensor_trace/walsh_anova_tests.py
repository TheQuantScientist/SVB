#!/usr/bin/env python3
"""Independent exhaustive and cross-implementation checks of sign moments."""
import itertools
import unittest
import numpy as np
from walsh_anova import coefficients, components


class WalshANOVATests(unittest.TestCase):
    def test_exhaustive_two_modes(self):
        rng = np.random.default_rng(8154)
        a = rng.normal(size=(16, 16))
        a = (a + a.T) / 2
        values = []
        for raw in itertools.product((-1., 1.), repeat=8):
            z = np.kron(raw[:4], raw[4:])
            values.append(z @ a @ z)
        result = components(a, (4, 4))
        self.assertAlmostEqual(sum(result.values()), np.var(values), places=9)
        coef, _ = coefficients(a, (4, 4))
        self.assertAlmostEqual(coef[0], np.trace(a), places=10)

    def test_four_mode_against_existing_contractions(self):
        from sign_anova import components as contractions
        rng = np.random.default_rng(9213)
        a = rng.normal(size=(256, 256))
        a = (a + a.T) / 2
        old, new = contractions(a), components(a, (4, 4, 4, 4))
        self.assertEqual(set(old), set(new))
        for key in old:
            self.assertAlmostEqual(old[key], new[key], delta=1e-8 * max(1, old[key]))


if __name__ == "__main__":
    unittest.main()
