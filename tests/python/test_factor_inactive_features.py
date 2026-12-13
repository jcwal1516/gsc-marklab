"""Factor-model workers leave out a feature that is constant on their fitting entries.

Each case runs a worker through its stdin/stdout protocol twice: with an extra feature that is
constant on the fitting entries (training rows or observed entries) but differs on held-out
entries, and with that feature removed. The extra feature must be reported as inactive, carry
zero loadings, and leave every other number exactly as in the run without it.
"""

import copy
import json
import subprocess
import sys
import unittest
from pathlib import Path

WORKERS = Path(__file__).resolve().parents[2] / "workers/python"


def run_worker(name, request):
    return subprocess.run(
        [sys.executable, "-P", "-s", "-B", str(WORKERS / name)],
        input=json.dumps(request).encode(),
        capture_output=True,
        timeout=600,
        check=False,
    )


def drop(values, index):
    """``values`` without entry ``index``, applied to the innermost per-feature list."""
    return [entry for position, entry in enumerate(values) if position != index]


def paired_rows(count, train):
    rows = []
    for index in range(count):
        z = (index - (count - 1) / 2) / 2.0
        noise = (-0.06, 0.04, 0.06, -0.04)[index % 4]
        rows.append(
            {
                "entity_id": f"p{index:02}",
                "split": "train" if index < train else "test",
                "x": [z + noise, 0.6 * z - noise],
                "y": [1.7 * z - noise, -0.8 * z + noise],
            }
        )
    return rows


def paired_design(extra):
    return {
        "entity_level": "patient",
        "modality_x": {
            "id": "morphology",
            "measurement_status": "measured",
            "likelihood": "gaussian",
            "feature_names": ["x1", "x2", "x3"] if extra else ["x1", "x2"],
        },
        "modality_y": {
            "id": "ihc",
            "measurement_status": "measured",
            "likelihood": "gaussian",
            "feature_names": ["y1", "y2"],
        },
        "missingness_assumption": "complete_paired_rows",
        "coordinate_frame": None,
    }


def with_paired_extra(request):
    """Add x3: 0.5 on training rows, varying on held-out rows."""
    extended = copy.deepcopy(request)
    extended["design"] = paired_design(True)
    for index, row in enumerate(extended["rows"]):
        row["x"].append(0.5 if row["split"] == "train" else 3.0 * index)
    return extended


def matrix_rows(count, masked, extra):
    """Rank-one rows; ``extra`` appends a feature equal to 2.0 on observed entries."""
    rows = []
    for index in range(count):
        u = (index - (count - 1) / 2) / 4.0
        values = [u, 1.5 * u, -u, 0.5 * u]
        observed = [(index, feature) not in masked for feature in range(4)]
        if extra:
            hidden = index in (2, 9)
            values.append(5.0 * index if hidden else 2.0)
            observed.append(not hidden)
        rows.append({"entity_id": f"r{index:02}", "values": values, "observed": observed})
    return rows


class FactorInactiveFeatureTests(unittest.TestCase):
    def result(self, name, request):
        completed = run_worker(name, request)
        self.assertEqual(completed.returncode, 0, completed.stderr.decode())
        return json.loads(completed.stdout)

    def rejected(self, name, request, message):
        completed = run_worker(name, request)
        self.assertEqual(completed.returncode, 2, completed.stdout.decode())
        self.assertIn(message, completed.stderr.decode())

    def test_pcca_em(self):
        base = {
            "format": "marklab.scipy_pcca_em_request",
            "version": 1,
            "backend": {"name": "test"},
            "design": paired_design(False),
            "rows": paired_rows(12, 8),
            "latent_dimensions": 1,
            "regularization": 1e-6,
            "noise_floor": 1e-6,
            "maximum_iterations": 200,
            "convergence_tolerance": 1e-9,
        }
        worker = "marklab_scipy_pcca_em_worker.py"
        extended = self.result(worker, with_paired_extra(base))
        reference = self.result(worker, base)
        self.assertEqual(
            extended["standardization"].pop("inactive_features"), {"morphology": ["x3"]}
        )
        self.assertNotIn("inactive_features", reference["standardization"])
        parameters = extended["parameters"]
        self.assertEqual(parameters["loadings_x"][2], [0.0])
        self.assertEqual(parameters["noise_diagonal_x"][2], 0.0)
        parameters["loadings_x"] = drop(parameters["loadings_x"], 2)
        parameters["noise_diagonal_x"] = drop(parameters["noise_diagonal_x"], 2)
        for key in ("parameters", "posterior_scores", "canonical_correlations", "diagnostics"):
            self.assertEqual(extended[key], reference[key], key)
        self.assertEqual(
            extended["heldout_cross_view_rmse_y_from_x"],
            reference["heldout_cross_view_rmse_y_from_x"],
        )
        constant = copy.deepcopy(base)
        for row in constant["rows"]:
            if row["split"] == "train":
                row["x"] = [1.0, 2.0]
        self.rejected(worker, constant, "training features must vary")

    def test_bayesian_pcca(self):
        base = {
            "format": "marklab.ccazoo_bayesian_pcca_request",
            "version": 1,
            "backend": {"name": "test"},
            "design": paired_design(False),
            "rows": paired_rows(16, 12),
            "latent_dimensions": 1,
            "priors": "cca_zoo_standard_normal_loadings_log_noise",
            "warmup": 40,
            "samples": 30,
            "target_accept": 0.9,
            "seed": 71,
        }
        worker = "marklab_ccazoo_bayesian_pcca_worker.py"
        extended = self.result(worker, with_paired_extra(base))
        reference = self.result(worker, base)
        self.assertEqual(
            extended["standardization"].pop("inactive_features"), {"morphology": ["x3"]}
        )
        posterior = extended["posterior"]
        for key in ("loadings_x_mean", "loadings_x_sd"):
            self.assertEqual(posterior[key][2], [0.0])
            posterior[key] = drop(posterior[key], 2)
        self.assertEqual(posterior["noise_variance_x_mean"][2], 0.0)
        posterior["noise_variance_x_mean"] = drop(posterior["noise_variance_x_mean"], 2)
        for key in ("posterior", "diagnostics"):
            self.assertEqual(extended[key], reference[key], key)
        # Scores are products of the same values, but BLAS may round them differently.
        for key in ("posterior_mean_canonical_correlation", "heldout_cross_view_rmse_y_from_x"):
            self.assertLessEqual(
                abs(extended[key] - reference[key]), 1e-9 * abs(reference[key]), key
            )

    def masked_case(self, worker, base, loading_paths, prediction_key="masked_predictions"):
        """Run a single-matrix worker with feature f5 appended; check and strip f5."""
        extended_request = copy.deepcopy(base)
        extended_request["feature_names"] = [*base["feature_names"], "f5"]
        extended_request["rows"] = matrix_rows(16, self.masked, True)
        extended = self.result(worker, extended_request)
        reference = self.result(worker, base)
        self.assertEqual(extended["standardization"].pop("inactive_features"), ["f5"])
        self.assertNotIn("inactive_features", reference["standardization"])
        for get, put in loading_paths:
            loadings = get(extended)
            self.assertTrue(all(value == 0.0 for value in loadings[4]))
            put(extended, loadings[:4])
        hidden = [row for row in extended[prediction_key] if row["feature_name"] == "f5"]
        self.assertEqual(len(hidden), 2)
        for row in hidden:
            self.assertEqual(row["posterior_mean"], 2.0)
            self.assertEqual(row["posterior_standard_deviation"], 0.0)
        others = [row for row in extended[prediction_key] if row["feature_name"] != "f5"]
        self.assertEqual(others, reference[prediction_key])
        return extended, reference

    masked = {(4, 0), (7, 1), (10, 2), (13, 3)}

    def test_spatial_matrix_factor(self):
        edges = [
            {"left": f"r{index:02}", "right": f"r{index + 1:02}", "weight": 1.0}
            for index in range(15)
        ]
        base = {
            "format": "marklab.scipy_spatial_matrix_factor_request",
            "version": 1,
            "backend": {"name": "test"},
            "matrix_id": "region_features",
            "entity_level": "region",
            "likelihood": "gaussian",
            "feature_names": ["f1", "f2", "f3", "f4"],
            "rows": matrix_rows(16, self.masked, False),
            "graph": {
                "graph_id": "region_path",
                "edges": edges,
                "normalization": "unnormalized_laplacian",
            },
            "factors": 2,
            "spatial_precision": 0.2,
            "diagonal_epsilon": 0.01,
            "loading_precision": 0.1,
            "noise_standard_deviation": 0.1,
            "maximum_iterations": 500,
            "seed": 29,
        }

        def put(result, loadings):
            result["feature_loading_map"] = loadings

        extended, reference = self.masked_case(
            "marklab_scipy_spatial_matrix_factor_worker.py",
            base,
            [(lambda result: result["feature_loading_map"], put)],
        )
        for key in ("entity_factor_map", "feature_loading_map", "factor_variance_scores"):
            self.assertEqual(extended[key], reference[key], key)
        constant = copy.deepcopy(base)
        for row in constant["rows"]:
            row["values"] = [1.0, 2.0, 3.0, 4.0]
        self.rejected(
            "marklab_scipy_spatial_matrix_factor_worker.py",
            constant,
            "every spatial matrix feature must vary",
        )

    def test_mofa_matrix_factor(self):
        self.masked = {(12, 0), (13, 1), (14, 2), (15, 3)}
        base = {
            "format": "marklab.mofapy2_matrix_factor_request",
            "version": 1,
            "backend": {"name": "test"},
            "matrix_id": "patient_features",
            "entity_level": "patient",
            "likelihood": "gaussian",
            "feature_names": ["f1", "f2", "f3", "f4"],
            "rows": matrix_rows(16, self.masked, False),
            "factors": 2,
            "iterations": 300,
            "convergence_mode": "medium",
            "seed": 23,
        }
        paths = []
        for key in ("feature_loading_means", "feature_loading_second_moments"):

            def put(result, loadings, key=key):
                result[key] = loadings

            paths.append((lambda result, key=key: result[key], put))
        worker = "marklab_mofapy2_matrix_factor_worker.py"
        extended, reference = self.masked_case(worker, base, paths)
        for key in (
            "entity_factor_means",
            "feature_loading_means",
            "feature_loading_second_moments",
            "variance_explained_by_factor",
        ):
            self.assertEqual(extended[key], reference[key], key)
        constant = copy.deepcopy(base)
        for row in constant["rows"]:
            row["values"] = [1.0, 2.0, 3.0, 4.0]
        self.rejected(worker, constant, "every matrix feature must vary")

    def test_multiresolution_factor(self):
        coarse = [(index - 7.5) / 4.0 for index in range(16)]
        fine = [-1.0 if index % 2 == 0 else 1.0 for index in range(16)]
        rows = []
        for index in range(16):
            hidden = index in (2, 9)
            rows.append(
                {
                    "entity_id": f"r{index:02}",
                    "values": [
                        coarse[index] + 0.35 * fine[index],
                        1.5 * coarse[index] - 0.25 * fine[index],
                        5.0 * index if hidden else 2.0,
                    ],
                    "observed": [
                        (index, 0) not in {(3, 0), (11, 0)},
                        (index, 1) not in {(6, 1), (14, 1)},
                        not hidden,
                    ],
                }
            )
        extended_request = {
            "format": "marklab.jax_multiresolution_factor_request",
            "version": 1,
            "backend": {"name": "test"},
            "matrix_id": "multiscale_region_features",
            "entity_level": "region",
            "likelihood": "gaussian",
            "feature_names": ["morphology", "ihc", "f5"],
            "rows": rows,
            "scales": [
                {
                    "scale_id": "coarse",
                    "physical_scale_um": 200.0,
                    "basis_columns": [coarse],
                    "factors": 1,
                    "coefficient_precision": 0.1,
                },
                {
                    "scale_id": "fine",
                    "physical_scale_um": 25.0,
                    "basis_columns": [fine],
                    "factors": 1,
                    "coefficient_precision": 0.1,
                },
            ],
            "loading_precision": 0.1,
            "noise_standard_deviation": 0.08,
            "maximum_iterations": 500,
            "seed": 41,
        }
        base = copy.deepcopy(extended_request)
        base["feature_names"] = ["morphology", "ihc"]
        for row in base["rows"]:
            row["values"], row["observed"] = row["values"][:2], row["observed"][:2]
        worker = "marklab_jax_multiresolution_factor_worker.py"
        extended = self.result(worker, extended_request)
        reference = self.result(worker, base)
        self.assertEqual(extended["standardization"].pop("inactive_features"), ["f5"])
        for scale in extended["scale_contributions"]:
            self.assertEqual(scale["feature_loadings_map"][2], [0.0])
            scale["feature_loadings_map"] = scale["feature_loadings_map"][:2]
        self.assertEqual(extended["scale_contributions"], reference["scale_contributions"])
        hidden = [row for row in extended["masked_predictions"] if row["feature_name"] == "f5"]
        self.assertEqual([row["posterior_mean"] for row in hidden], [2.0, 2.0])
        self.assertEqual([row["posterior_standard_deviation"] for row in hidden], [0.0, 0.0])
        others = [row for row in extended["masked_predictions"] if row["feature_name"] != "f5"]
        self.assertEqual(others, reference["masked_predictions"])

    def test_spatial_latent_factor(self):
        rows = []
        for index in range(12):
            x = index / 11.0
            latent = 1.0 - 4.0 * (x - 0.5) ** 2 - 0.4 * x
            hidden = index in (2, 9)
            rows.append(
                {
                    "entity_id": f"r{index:02}",
                    "coordinates_um": [100.0 * x, 0.0],
                    "values": [latent, 1.7 * latent, 5.0 * index if hidden else 2.0],
                    "observed": [
                        (index, 0) not in {(3, 0), (10, 0)},
                        (index, 1) != (7, 1),
                        not hidden,
                    ],
                }
            )
        extended_request = {
            "format": "marklab.pymc_spatial_latent_factor_request",
            "version": 1,
            "backend": {"name": "test"},
            "matrix_id": "region_spatial_features",
            "entity_level": "region",
            "coordinate_frame": "slide_um",
            "likelihood": "gaussian",
            "feature_names": ["morphology", "ihc", "f5"],
            "rows": rows,
            "factors": 1,
            "matern_nu": 1.5,
            "length_scale_prior_um": 60.0,
            "noise_standard_deviation": 0.12,
            "warmup": 60,
            "samples": 40,
            "target_accept": 0.95,
            "seed": 37,
        }
        base = copy.deepcopy(extended_request)
        base["feature_names"] = ["morphology", "ihc"]
        for row in base["rows"]:
            row["values"], row["observed"] = row["values"][:2], row["observed"][:2]
        worker = "marklab_pymc_spatial_latent_factor_worker.py"
        extended = self.result(worker, extended_request)
        reference = self.result(worker, base)
        self.assertEqual(extended["standardization"].pop("inactive_features"), ["f5"])
        loadings = extended["posterior_loadings"]
        for key in ("mean", "standard_deviation"):
            self.assertEqual(loadings[key][2], 0.0)
            loadings[key] = loadings[key][:2]
        for key in ("posterior_loadings", "posterior_spatial_factor", "alignment"):
            self.assertEqual(extended[key], reference[key], key)
        others = [row for row in extended["masked_predictions"] if row["feature_name"] != "f5"]
        self.assertEqual(others, reference["masked_predictions"])

    def test_mofa_multiview(self):
        def request(extra):
            rows = []
            for index in range(20):
                z = (index - 9.5) / 3.0
                noise = 0.04 if index % 2 == 0 else -0.04
                morphology = [z + noise, 0.5 * z - noise]
                if extra:
                    morphology.append(0.75 if index < 16 else 2.0 * index)
                rows.append(
                    {
                        "entity_id": f"p{index:02}",
                        "split": "train" if index < 16 else "test",
                        "views": [
                            {"values": morphology, "observed": [True] * len(morphology)},
                            {
                                "values": [1.5 * z - noise, -z + noise],
                                "observed": [index < 16, index < 16],
                            },
                            {"values": [0.8 * z + noise, -0.3 * z - noise], "observed": [True] * 2},
                        ],
                    }
                )
            view = lambda name, features: {  # noqa: E731
                "id": name,
                "measurement_status": "measured",
                "likelihood": "gaussian",
                "feature_names": features,
            }
            return {
                "format": "marklab.mofapy2_multiview_request",
                "version": 1,
                "backend": {"name": "test"},
                "design": {
                    "entity_level": "patient",
                    "modalities": [
                        view("morphology", ["x1", "x2", "x3"] if extra else ["x1", "x2"]),
                        view("ihc", ["y1", "y2"]),
                        view("omics", ["g1", "g2"]),
                    ],
                    "missingness_assumption": "structurally_absent_or_mar",
                    "coordinate_frame": None,
                },
                "rows": rows,
                "maximum_factors": 2,
                "iterations": 300,
                "convergence_mode": "medium",
                "seed": 17,
            }

        worker = "marklab_mofapy2_multiview_worker.py"
        extended = self.result(worker, request(True))
        reference = self.result(worker, request(False))
        self.assertEqual(
            extended["standardization"].pop("inactive_features"), {"morphology": ["x3"]}
        )
        self.assertEqual(extended["loadings_by_view"][0][2], [0.0, 0.0])
        extended["loadings_by_view"][0] = extended["loadings_by_view"][0][:2]
        for key in (
            "factor_scores_train",
            "factor_scores_heldout",
            "loadings_by_view",
            "variance_explained_by_view_factor",
            "missing_predictions",
            "heldout_missing_rmse",
        ):
            self.assertEqual(extended[key], reference[key], key)

    def test_modality_dropout(self):
        def request(extra):
            rows = []
            for index in range(24):
                z = (index - 11.5) / 5.0
                morphology = [z, 0.5 * z]
                if extra:
                    morphology.append(-1.5 if index < 18 else 1.0 * index)
                rows.append(
                    {
                        "entity_id": f"p{index:02}",
                        "split": "train" if index < 18 else "test",
                        "views": [{"values": morphology}, {"values": [1.5 * z, -z]}],
                    }
                )
            view = lambda name, features: {  # noqa: E731
                "id": name,
                "measurement_status": "measured",
                "likelihood": "gaussian",
                "feature_names": features,
            }
            return {
                "format": "marklab.jax_modality_dropout_request",
                "version": 1,
                "backend": {"name": "test"},
                "design": {
                    "entity_level": "patient",
                    "modalities": [
                        view("morphology", ["m1", "m2", "m3"] if extra else ["m1", "m2"]),
                        view("ihc", ["i1", "i2"]),
                    ],
                    "missingness_assumption": "structurally_absent_or_mar",
                    "coordinate_frame": None,
                },
                "rows": rows,
                "latent_dimensions": 1,
                "dropout_patterns": [
                    {
                        "pattern_id": "morphology_only",
                        "retained_modalities": ["morphology"],
                        "probability": 0.5,
                    },
                    {"pattern_id": "ihc_only", "retained_modalities": ["ihc"], "probability": 0.5},
                ],
                "required_anchor_modalities": ["morphology", "ihc"],
                "consistency_weight": 0.5,
                "parameter_precision": 0.1,
                "maximum_iterations": 500,
                "seed": 43,
            }

        worker = "marklab_jax_modality_dropout_worker.py"
        extended = self.result(worker, request(True))
        reference = self.result(worker, request(False))
        self.assertEqual(extended["standardization"][0].pop("inactive_features"), ["m3"])
        self.assertEqual(extended["encoder_maps"][0][2], [0.0])
        extended["encoder_maps"][0] = extended["encoder_maps"][0][:2]
        self.assertEqual([row[2] for row in extended["decoder_maps"][0]], [0.0])
        extended["decoder_maps"][0] = [row[:2] for row in extended["decoder_maps"][0]]
        self.assertEqual(extended["encoder_maps"], reference["encoder_maps"])
        self.assertEqual(extended["decoder_maps"], reference["decoder_maps"])
        for pattern, expected in zip(
            extended["pattern_validation"], reference["pattern_validation"], strict=True
        ):
            self.assertEqual(
                pattern["heldout_latent_consistency_rmse"],
                expected["heldout_latent_consistency_rmse"],
            )
            for prediction, other in zip(
                pattern["predictions"], expected["predictions"], strict=True
            ):
                if prediction["modality_id"] == "morphology":
                    # m3 is predicted at its training mean for every held-out patient.
                    self.assertEqual({row[2] for row in prediction["posterior_means"]}, {-1.5})
                    prediction["posterior_means"] = [
                        row[:2] for row in prediction["posterior_means"]
                    ]
                    prediction["evaluation_targets"] = [
                        row[:2] for row in prediction["evaluation_targets"]
                    ]
                self.assertEqual(prediction, other)


if __name__ == "__main__":
    unittest.main()
