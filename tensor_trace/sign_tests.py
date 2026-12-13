#!/usr/bin/env python3
import unittest
import numpy as np

from fisher_exact import implicit_quadratic
from sign_probes import array_factors, single_mode_factors, sign_frame
from tensor_study import DIM, N, kron_all, quadratic


class SignedFrameTests(unittest.TestCase):
    def test_marginals_and_orthogonality(self):
        rng = np.random.default_rng(325)
        columns = np.stack([sign_frame(rng)[:, 0] for _ in range(12000)])
        self.assertLess(np.max(np.abs(columns.mean(axis=0))), 0.04)
        np.testing.assert_allclose(columns.T @ columns / len(columns), np.eye(DIM), atol=0.04)
        frame = sign_frame(rng)
        np.testing.assert_allclose(frame.T @ frame, DIM * np.eye(DIM))

    def test_diagonal_is_exact(self):
        a = np.diag(np.exp(np.linspace(-1, 1, N)))
        rng = np.random.default_rng(4)
        np.testing.assert_allclose(np.mean(quadratic(a, array_factors(rng, 16))), np.trace(a), atol=1e-10)

    def test_single_and_pairwise_terms_cancel(self):
        eye = np.eye(DIM)
        contrast = np.array([[0., 1., 0., 0.], [1., 0., 0., 0.], [0., 0., 0., 1.], [0., 0., 1., 0.]])
        one = kron_all([contrast, eye, eye, eye])
        pair = np.eye(N) + 0.8 * kron_all([contrast, contrast, eye, eye])
        for seed in range(20):
            rng = np.random.default_rng(seed)
            self.assertAlmostEqual(float(np.mean(quadratic(one, single_mode_factors(rng, 4, 0)))), float(np.trace(one)), places=10)
            self.assertAlmostEqual(float(np.mean(quadratic(pair, array_factors(rng, 16)))), float(np.trace(pair)), places=10)

    def test_hessian_quadratic_against_explicit(self):
        rng = np.random.default_rng(411)
        x = rng.normal(size=(31, 64))
        prob = rng.dirichlet([2, 2, 2, 2], size=len(x))
        v = rng.normal(size=N)
        cov = np.eye(4)[None] * prob[:, :, None] - prob[:, :, None] * prob[:, None, :]
        matrix = np.empty((4, 64, 4, 64))
        for i in range(4):
            for j in range(4):
                matrix[i, :, j, :] = x.T @ (x * cov[:, i, j, None]) / len(x)
        matrix = matrix.reshape(N, N) + 0.001 * np.eye(N)
        np.testing.assert_allclose(v @ matrix @ v, implicit_quadratic(x, prob, v), rtol=1e-12, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
