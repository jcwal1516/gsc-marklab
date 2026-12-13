import importlib.util
import unittest
from pathlib import Path

import jax
import numpy as np

jax.config.update("jax_enable_x64", True)
PATH = Path(__file__).resolve().parents[2] / "examples/joint_embedding_pilot.py"
SPEC = importlib.util.spec_from_file_location("joint_embedding_pilot", PATH)
pilot = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(pilot)


class JointEmbeddingPilotTests(unittest.TestCase):
    def test_loss_matches_independent_value_and_directional_derivative(self):
        # The first view has orthogonal columns with sample variance 4/3 each.
        first = np.array([[-1., -1.], [-1., 1.], [1., -1.], [1., 1.]])
        second = first * np.array([0.5, 0.25])
        weights = np.r_[np.eye(2).ravel(), np.eye(2).ravel()]
        agreement = (0.5**2 + 0.75**2) / 2
        variance = (
            (1 - np.sqrt(1 / 3 + 1e-4)) + (1 - np.sqrt(1 / 12 + 1e-4))
        ) / 4
        expected = 25 * (agreement + variance)
        self.assertAlmostEqual(float(pilot.vicreg_loss(weights, first, second, 2)), expected)

        # Nonorthogonal, unequal projections exercise the covariance derivative too.
        weights = weights + np.arange(8) * 0.03
        direction = np.arange(1, 9, dtype=float) / 10
        derivative = np.dot(jax.grad(pilot.vicreg_loss)(weights, first, second, 2), direction)
        step = 1e-5
        finite_difference = (
            pilot.vicreg_loss(weights + step * direction, first, second, 2)
            - pilot.vicreg_loss(weights - step * direction, first, second, 2)
        ) / (2 * step)
        np.testing.assert_allclose(derivative, finite_difference, rtol=1e-6, atol=1e-7)

    def test_shared_signal_is_learned_without_heldout_scaling_or_fitting(self):
        rng = np.random.default_rng(7)
        shared = rng.normal(size=(32, 3, 2))
        first = shared @ rng.normal(size=(2, 6)) + 0.01 * rng.normal(size=(32, 3, 6))
        second = shared @ rng.normal(size=(2, 5)) + 0.01 * rng.normal(size=(32, 3, 5))
        training, testing = np.arange(24), np.arange(24, 32)
        train, _, diagnostics = pilot.projection_features(
            first, second, training, testing, 7, dimensions=2
        )
        self.assertLess(diagnostics["heldout_pair_mse"], 0.02)
        self.assertGreater(diagnostics["training_minimum_coordinate_sd"], 0.8)
        first[testing] += 1000
        second[testing] -= 1000
        changed_train, _, changed_diagnostics = pilot.projection_features(
            first, second, training, testing, 7, dimensions=2
        )
        np.testing.assert_allclose(train, changed_train, rtol=0, atol=1e-12)
        self.assertEqual(diagnostics["final_loss"], changed_diagnostics["final_loss"])

    def test_linear_kernel_baseline_matches_analytic_ridge_shrinkage(self):
        train = np.arange(-4., 5.)[:, None]
        test = np.array([[-2.5], [6.]])
        target = 7 + 3 * train[:, 0]
        features = {"first": (train, test), "second": (10 + 2 * train, 10 + 2 * test)}
        # Identical normalized kernels give shrinkage n/(n+alpha), independent of weight.
        for weight in (0., 0.25, 1.):
            actual = pilot.kernel_predict(features, target, 0.5, weight)
            expected = 7 + 3 * test[:, 0] * len(train) / (len(train) + 0.5)
            np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
