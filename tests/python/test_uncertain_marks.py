"""Probability-field propagation, independent of classifier training."""

import copy
import sys
import unittest
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.special import ndtri

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "workers/python"))
from marklab_worker_support import uncertain_marks as marks
from marklab_worker_support.protocol import ContractError


def fixture(probabilities, radius=1.1):
    return {
        "pattern_id": "observed-field",
        "type_ids": ["A", "B"],
        "radius_um": radius,
        "points": [
            {"point_id": f"p{i}", "x_um": float(i), "y_um": 0.0}
            for i in range(len(probabilities[0]))
        ],
        "classifier": {
            "method": "ensemble" if len(probabilities) > 1 else "single",
            "calibration_status": "unverified",
            "provenance": {"source": "test"},
        },
        "probability_draws": [
            {
                "draw_id": f"d{j}",
                "weight": 1 / len(probabilities),
                "rows": [
                    {"point_id": f"p{i}", "probabilities": row}
                    for i, row in enumerate(values)
                ],
            }
            for j, values in enumerate(probabilities)
        ],
        "settings": {
            "label_samples_per_draw": 8,
            "seed": 17,
            "intercept_prior_sd": 1.0,
            "interaction_prior_sd": 0.5,
            "maximum_iterations": 100,
        },
    }


class UncertainMarksTests(unittest.TestCase):
    def test_spatial_derivatives_and_laplace_against_independent_quadrature(self):
        labels = np.array([0, 0, 0, 1, 1, 1])
        adjacency = sparse.diags(
            [np.ones(5), np.ones(5)], [-1, 1], shape=(6, 6), format="csr"
        )
        settings = {
            "intercept_prior_sd": 0.8,
            "interaction_prior_sd": 0.4,
            "maximum_iterations": 100,
        }
        design = marks.spatial_design(labels, adjacency, 2)
        precision = 1 / np.array([0.8, 0.4, 0.4]) ** 2
        theta = np.array([0.2, -0.1, 0.3])
        # Binary logits from the original conditional model, independently expanded.
        a, b = np.array([1, 2, 1, 1, 0, 0]), np.array([0, 0, 1, 1, 2, 1])

        def independent_value(value):
            logits = value[0] + (a - b) * value[1] + b * value[2]
            return np.sum(np.logaddexp(0, logits) - labels * logits) + 0.5 * np.dot(
                precision, value**2
            )

        value, gradient = marks.objective(theta, design, labels, precision)
        self.assertAlmostEqual(value, independent_value(theta))
        step = 1e-5
        numeric_gradient = np.array(
            [
                (
                    independent_value(theta + step * direction)
                    - independent_value(theta - step * direction)
                )
                / (2 * step)
                for direction in np.eye(3)
            ]
        )
        np.testing.assert_allclose(gradient, numeric_gradient, rtol=1e-6, atol=1e-8)
        numeric_hessian = np.column_stack(
            [
                (
                    marks.objective(theta + step * d, design, labels, precision)[1]
                    - marks.objective(theta - step * d, design, labels, precision)[1]
                )
                / (2 * step)
                for d in np.eye(3)
            ]
        )
        np.testing.assert_allclose(
            marks.hessian(theta, design, precision),
            numeric_hessian,
            rtol=1e-6,
            atol=1e-8,
        )
        # Integrate the three-dimensional posterior under its independent normal priors.
        nodes, weights = np.polynomial.hermite.hermgauss(41)
        grid = np.stack(
            np.meshgrid(nodes, nodes, nodes, indexing="ij"), axis=-1
        ).reshape(-1, 3)
        parameters = grid * np.sqrt(2) * np.array([0.8, 0.4, 0.4])
        log_weights = np.log(
            np.prod(
                np.stack(
                    np.meshgrid(weights, weights, weights, indexing="ij"), axis=-1
                ),
                axis=-1,
            ).ravel()
        )
        logits = (
            parameters[:, 0, None]
            + (a - b) * parameters[:, 1, None]
            + b * parameters[:, 2, None]
        )
        log_weights -= np.sum(np.logaddexp(0, logits) - labels * logits, axis=1)
        normalized = np.exp(log_weights - log_weights.max())
        normalized /= normalized.sum()
        contrast = parameters[:, 1] - 0.5 * parameters[:, 2]
        expected_mean = normalized @ contrast
        expected_variance = normalized @ (contrast - expected_mean) ** 2
        fitted = marks.fit_labels(labels, adjacency, 2, settings)
        direction = np.array([0.0, 1.0, -0.5])
        self.assertLess(abs(direction @ fitted["mean"] - expected_mean), 0.03)
        self.assertLess(
            abs((direction @ fitted["covariance"] @ direction) / expected_variance - 1),
            0.1,
        )

    def test_mixture_intervals_include_between_label_uncertainty(self):
        result = marks.mixture_summary([-2.0, 2.0], [0.01, 0.01], [0.25, 0.75])
        self.assertAlmostEqual(result["mean"], 1.0)
        self.assertAlmostEqual(result["within_spatial_variance"], 0.01)
        self.assertAlmostEqual(result["between_label_variance"], 3.0)
        self.assertAlmostEqual(result["total_variance"], 3.01)
        self.assertAlmostEqual(
            result["interval_lower"], -2 + 0.1 * ndtri(0.1), places=9
        )
        self.assertAlmostEqual(
            result["interval_upper"], 2 + 0.1 * ndtri(1 - 0.025 / 0.75), places=9
        )

    def test_coherent_classifier_fields_preserve_shared_uncertainty(self):
        coherent = fixture([[[1, 0]] * 4, [[0, 1]] * 4])
        result = marks.run(coherent)
        count = result["composition"][0]
        self.assertEqual(count["expected_count"], 2)
        self.assertEqual(count["conditional_label_variance"], 0)
        self.assertEqual(count["classifier_draw_variance"], 4)
        self.assertEqual(result["distinct_label_fields"], 2)
        self.assertEqual(
            result["pair_affinities"][0]["type_coexistence_probability"], 0
        )
        self.assertEqual(result["pair_affinities"][0]["label_monte_carlo_se_mean"], 0)
        self.assertEqual(result["soft_pairs"]["expected_directed_pair_mass"][0][1], 0)
        independent = marks.run(fixture([[[0.5, 0.5]] * 4]))
        self.assertEqual(independent["composition"][0]["total_count_variance"], 1)
        self.assertEqual(
            independent["pair_affinities"][0]["type_coexistence_probability"], 0.875
        )
        self.assertGreater(
            independent["soft_pairs"]["expected_directed_pair_mass"][0][1], 0
        )
        permuted = copy.deepcopy(coherent)
        permuted["points"].reverse()
        permuted["probability_draws"].reverse()
        for draw in permuted["probability_draws"]:
            draw["rows"].reverse()
        self.assertEqual(result, marks.run(permuted))

    def test_default_fit_converges_on_a_uniform_64_point_field(self):
        spec = fixture([[[0.5, 0.5]] * 64], radius=10)
        del spec["settings"]
        result = marks.run(spec)
        self.assertEqual(result["label_realizations"], 32)
        self.assertLess(result["diagnostics"]["maximum_gradient_norm"], 1e-6)

        spec["settings"] = {"maximum_iterations": 5}
        with self.assertRaisesRegex(ContractError, "did not converge"):
            marks.run(spec)

    def test_rare_types_can_coexist_on_distinct_points(self):
        p = 1e-9
        spec = fixture([[[p, p, 1 - 2 * p]] * 2])
        spec["type_ids"] = ["A", "B", "C"]
        result = marks.run(spec)
        np.testing.assert_allclose(
            result["pair_affinities"][0]["type_coexistence_probability"],
            2 * p**2,
            rtol=1e-12,
            atol=0,
        )

    def test_certain_labels_reduce_to_one_fit_and_no_label_variance(self):
        spec = fixture([[[1, 0], [1, 0], [0, 1], [0, 1]]], radius=0.1)
        spec["probability_draws"][0]["weight"] = 1
        result = marks.run(spec)
        self.assertEqual(result["distinct_label_fields"], 1)
        effect = result["pair_affinities"][0]
        # With no edges, the affinity U_AB - U_BB/2 retains its exact Gaussian prior.
        self.assertAlmostEqual(effect["mean"], 0)
        self.assertAlmostEqual(effect["within_spatial_variance"], 1.25 * 0.5**2)
        self.assertEqual(effect["between_label_variance"], 0)
        self.assertEqual(result["interaction_support"], "prior_only_no_edges")

    def test_invalid_probability_identity_and_resource_contracts(self):
        base = fixture([[[0.8, 0.2], [0.6, 0.4], [0.3, 0.7], [0.1, 0.9]]])
        mutations = [
            lambda s: s.__setitem__("radius_um", 1e-200),
            lambda s: s["probability_draws"][0]["rows"][0].__setitem__(
                "probabilities", [0.8, 0.8]
            ),
            lambda s: s["probability_draws"][0]["rows"][0].__setitem__(
                "probabilities", [float("nan"), 0]
            ),
            lambda s: s["probability_draws"][0]["rows"].pop(),
            lambda s: s["probability_draws"][0]["rows"][0].__setitem__(
                "point_id", "unknown"
            ),
            lambda s: s["probability_draws"][0].__setitem__("weight", 0),
            lambda s: s["settings"].__setitem__("seed", True),
            lambda s: s.__setitem__("limits", {"maximum_edges": 1}),
            lambda s: s.__setitem__("limits", {"maximum_work_units": 1}),
        ]
        for mutate in mutations:
            spec = copy.deepcopy(base)
            mutate(spec)
            with self.subTest(mutation=mutate), self.assertRaises(ContractError):
                marks.run(spec)


if __name__ == "__main__":
    unittest.main()
