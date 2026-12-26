import io
import json
import sys
import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest import mock

from worker_loading import load_worker

DIGEST = "0" * 64
IR = {"format": "marklab.bayesian_model_ir", "version": 1}
COUNTS = [{"observation_id": f"o{index}", "count": index, "exposure": 1.0} for index in range(3)]
SAMPLING = {
    "chains": 2,
    "tune_per_chain": 100,
    "draws_per_chain": 100,
    "target_accept": 0.9,
    "seed": 1,
}
POLICY = {
    "prior_predictive_draws": 100,
    "maximum_r_hat": 1.01,
    "minimum_bulk_ess": 400.0,
    "minimum_tail_ess": 400.0,
    "minimum_ebfmi": 0.3,
    "maximum_divergences": 0,
    "maximum_tree_depth_hits": 0,
    "maximum_tree_depth": 10,
}
FUSED_GROMOV = {
    "source": [{"id": f"s{index}", "mass": 0.5, "features": [float(index)]} for index in range(2)],
    "target": [{"id": f"t{index}", "mass": 0.5, "features": [float(index)]} for index in range(2)],
    "source_structure_row_major": [0.0, 1.0, 1.0, 0.0],
    "target_structure_row_major": [0.0, 1.0, 1.0, 0.0],
    "alpha": 0.5,
    "epsilon": 0.05,
    "feature_scale": 1.0,
    "structure_scale": 1.0,
    "tolerance": 1e-9,
    "maximum_iterations": 100,
}
FUSED_GROMOV_LIMITS = {
    "maximum_source_points": 32,
    "maximum_target_points": 32,
    "maximum_feature_dimension": 128,
}
META_ANALYSIS = {
    "model": {
        **IR,
        "family": "bayesian_random_effects_meta_regression",
        "covariate_name": "x",
        "global_prior_mean": 0.0,
        "global_prior_sd": 1.0,
        "covariate_prior_sd": 1.0,
        "heterogeneity_prior_sd": 1.0,
        "observation_unit": "site_effect_estimate",
        "biological_unit": "site_or_cohort",
        "hierarchy": ["site"],
        "generated_quantities": ["site_effect", "new_site_effect"],
        "backend_capability": "nuts",
        "maturity": "experimental",
    },
    "sites": [
        {"site_id": f"s{index}", "effect": 0.0, "standard_error": 1.0, "covariate": float(index)}
        for index in range(5)
    ],
    "new_site_covariate": 0.0,
    "sampling": SAMPLING,
    "diagnostic_policy": POLICY,
}
# Worker, backend name, request fields and resource limits other than the output limit.
CASES = [
    (
        "marklab_arviz_psis_loo_worker",
        "arviz",
        {
            "model_name": "m",
            "likelihood_target": "t",
            "data_identity_sha256": DIGEST,
            "preprocessing_identity_sha256": DIGEST,
            "heldout_unit": "patient",
            "unit_ids": ["p1", "p2"],
            "chains": 2,
            "draws_per_chain": 100,
            "relative_efficiency": 1.0,
            "log_likelihood": [-1.0] * 400,
        },
        {"maximum_log_likelihood_values": 400},
    ),
    (
        "marklab_scipy_prior_sensitivity_worker",
        "scipy",
        {
            "model": {
                **IR,
                "family": "normal_mean_known_sigma",
                "likelihood": "normal_known_sigma",
                "known_sigma": 1.0,
                "posterior_method": "exact_conjugate",
                "predictive_method": "exact_leave_one_out_normal",
                "decision_quantity": "posterior_probability_mu_above_threshold",
                "decision_threshold": 0.0,
                "decision_probability_threshold": 0.9,
                "material_mean_shift": 0.1,
                "backend_capability": "prior_sensitivity",
                "maturity": "experimental_sensitivity",
            },
            "observations": [0.0, 1.0],
            "priors": [
                {"prior_name": name, "prior_mean": 0.0, "prior_sd": sd}
                for name, sd in (("base", 1.0), ("wide", 2.0))
            ],
            "base_prior": "base",
        },
        {"maximum_observations": 2, "maximum_priors": 2, "maximum_work_units": 4},
    ),
    (
        "marklab_scipy_pytensor_laplace_worker",
        "scipy_pytensor",
        {
            "model": {
                **IR,
                "family": "poisson_log_rate",
                "parameter": "log_rate",
                "parameter_support": "real_unconstrained",
                "prior_family": "normal",
                "prior_mean": 0.0,
                "prior_sd": 1.0,
                "likelihood": "poisson_exposure",
                "link": "log",
                "transformation": "rate_equals_exp_log_rate",
                "backend_capability": "laplace_approximation",
                "maturity": "experimental_approximation",
            },
            "observations": COUNTS,
            "optimizer": {
                "initial_log_rate": 0.0,
                "max_iterations": 10,
                "gradient_tolerance": 1e-6,
                "method": "scipy_bfgs_with_exact_pytensor_gradient_newton_refinement",
            },
            "seed": 1,
        },
        {"maximum_observations": 3, "maximum_total_iterations": 10},
    ),
    (
        "marklab_scipy_pytensor_pymc_inla_worker",
        "scipy_pytensor_pymc",
        {
            "model": {
                **IR,
                "family": "poisson_lognormal_latent_gaussian",
                "latent_field": "conditionally_independent_normal_log_rates",
                "latent_mean": 0.0,
                "hyperparameter": "precision_tau",
                "tau_prior": "gamma_shape_rate",
                "tau_shape": 2.0,
                "tau_rate": 1.0,
                "likelihood": "poisson_exposure",
                "link": "log",
                "integration_coordinate": "log_tau_with_jacobian",
                "backend_capability": "inla_style_nested_laplace_with_nuts_comparison",
                "maturity": "experimental_approximation",
            },
            "observations": COUNTS,
            "grid": {
                "log_tau_min": -4.0,
                "log_tau_max": 4.0,
                "points": 21,
                "endpoint_mass_limit": 0.05,
                "mode_gradient_tolerance": 1e-6,
                "maximum_mode_iterations": 10,
                "hmc_mean_rmse_limit": 0.15,
            },
            "sampling": SAMPLING,
            "diagnostic_policy": POLICY,
        },
        {"maximum_observations": 3, "maximum_total_iterations": 400},
    ),
    (
        "marklab_pymc_variational_gp_worker",
        "pymc",
        {
            "model": {
                **IR,
                "family": "variational_inducing_point_matern32_gp",
                "approximation": "vfe_inducing_point_mean_field_advi",
                "coordinate_dimension": 1,
                "coordinate_unit": "micrometre",
                "kernel": "matern_3_2",
                "mean_prior_mean": 0.0,
                "mean_prior_sd": 1.0,
                "amplitude_prior_sd": 1.0,
                "length_scale_prior_sd_um": 1.0,
                "noise_prior_sd": 1.0,
                "jitter": 1e-6,
                "inducing_initialization": "coordinate_quantiles",
                "inducing_constraint": "strictly_ordered",
                "fit_state_ceiling": "approximate_only",
                "maturity": "experimental",
            },
            "observations": [
                {"observation_id": f"o{index}", "x_um": float(index), "value": 0.0}
                for index in range(8)
            ],
            "predictions": [{"prediction_id": "p", "x_um": 0.5}],
            "inference": {
                "inducing_points": 3,
                "starts": 2,
                "iterations": 1000,
                "learning_rate": 0.01,
                "posterior_draws": 500,
                "maximum_cross_start_prediction_rmse": 0.5,
                "maximum_tail_relative_change": 0.2,
                "seed": 1,
            },
        },
        {
            "maximum_observations": 8,
            "maximum_predictions": 1,
            "maximum_inducing_points": 3,
            "maximum_variational_work": 5_000_000,
        },
    ),
    (
        "marklab_scipy_predictive_stacking_worker",
        "scipy",
        {
            "format": "marklab.scipy_predictive_stacking_request",
            "patients": [
                {
                    "patient_id": f"p{index}",
                    "held_out_unit": "patient",
                    "log_predictive_densities": [-1.0, -2.0],
                }
                for index in range(8)
            ],
            "model_names": ["a", "b"],
        },
        {
            "maximum_patients": 8,
            "maximum_models": 2,
            "maximum_jackknife_density_visits": 128,
        },
    ),
    (
        "marklab_pot_fused_gromov_worker",
        "pot",
        {**FUSED_GROMOV, "format": "marklab.pot_fused_gromov_wasserstein_request"},
        FUSED_GROMOV_LIMITS,
    ),
    (
        "marklab_pot_partial_fgw_worker",
        "pot",
        {
            **FUSED_GROMOV,
            "format": "marklab.pot_partial_fused_gromov_wasserstein_request",
            "transported_mass": 0.5,
        },
        {**FUSED_GROMOV_LIMITS, "maximum_solver_fits": 9, "feasibility_tolerance": 1e-7},
    ),
    (
        "marklab_pot_unbalanced_fgw_worker",
        "pot",
        {
            **{key: value for key, value in FUSED_GROMOV.items() if key != "alpha"},
            "format": "marklab.pot_unbalanced_fused_gromov_wasserstein_request",
            "linear_weight": 1.0,
            "marginal_relaxation": 1.0,
            "inner_tolerance": 1e-9,
            "maximum_inner_iterations": 100,
        },
        FUSED_GROMOV_LIMITS,
    ),
    (
        "marklab_pymc_meta_analysis_worker",
        "pymc",
        META_ANALYSIS,
        {"maximum_observations": 5, "maximum_total_iterations": 400},
    ),
]


class WorkerOutputLimitTest(unittest.TestCase):
    def answer(self, worker, request):
        output = io.BytesIO()
        # The POT mains read fields of the fit, and a two-point fit is quick, so those run for real.
        stub = nullcontext()
        if not hasattr(worker, "ot"):
            stub = mock.patch.object(
                worker,
                "run" if hasattr(worker, "run") else "fit",
                return_value={"plan": "x" * 2_000},
            )
        with (
            stub,
            mock.patch.object(worker, "worker_digests", return_value=(DIGEST,) * 2, create=True),
            mock.patch("marklab_worker_support.protocol.worker_digests", return_value=(DIGEST,) * 2),
            mock.patch(
                "marklab_worker_support.ordered_results.worker_digests", return_value=(DIGEST,) * 2
            ),
            mock.patch("sys.stdin", SimpleNamespace(buffer=io.BytesIO(json.dumps(request).encode()))),
            mock.patch("sys.stdout", SimpleNamespace(buffer=output, flush=lambda: None)),
        ):
            worker.main()
        return output.getvalue()

    def request(self, worker, backend, fields, resources, *, limit=1_048_576, timeout=60):
        versions = sys.modules["marklab_worker_support.versions"]
        return {
            "format": "marklab.pymc_worker_request",
            "version": 1,
            "backend": {
                "name": backend,
                "version": getattr(worker, "BACKEND_VERSION", None)
                or getattr(versions, backend.upper()),
                "python_version": versions.PYTHON,
                "environment_lock_sha256": DIGEST,
                "worker_sha256": DIGEST,
            },
            **fields,
            "resources": {
                **resources,
                "maximum_output_bytes": limit,
                "timeout_seconds": timeout,
            },
        }

    def test_the_timeout_is_checked(self):
        # The stacking worker stands for every worker behind ordered_results.serve.
        for name, *contract in CASES:
            if "predictive_stacking" not in name and "_pot_" not in name:
                continue
            worker = load_worker(name)
            for timeout in (1, 3_600):
                with self.subTest(worker=name, timeout=timeout):
                    request = self.request(worker, *contract, timeout=timeout)
                    self.assertIn(b"plan", self.answer(worker, request))
            for timeout in (0, 3_601, 60.0, True, None):
                request = self.request(worker, *contract, timeout=timeout)
                with (
                    self.subTest(worker=name, timeout=timeout),
                    self.assertRaisesRegex(worker.ContractError, "resources.timeout"),
                ):
                    self.answer(worker, request)

    def test_workers_apply_the_limit_their_contract_returns(self):
        for model in (
            "beta_binomial_group_regression",
            "beta_binomial_group_gender_regression",
            "beta_binomial_hierarchy",
            "dirichlet_multinomial_group",
            "student_t_hierarchy",
        ):
            worker = load_worker(f"marklab_pymc_{model}_worker")
            for limit, accepted in ((3_000, True), (2_000, False)):
                config = {"output_limit": limit}
                with (
                    self.subTest(model=model, limit=limit),
                    mock.patch.object(worker, "validate", return_value=config),
                ):
                    if accepted:
                        self.assertIn(b"plan", self.answer(worker, {}))
                    else:
                        with self.assertRaisesRegex(
                            ValueError, "result exceeds the 2000-byte output limit"
                        ):
                            self.answer(worker, {})

    def test_meta_analysis_accepts_a_declared_limit_up_to_16_mib(self):
        worker = load_worker("marklab_pymc_meta_analysis_worker")
        resources = {"maximum_observations": 5, "maximum_total_iterations": 400}
        for limit in (1, 1_048_576, 16_777_216):
            with self.subTest(limit=limit):
                request = self.request(worker, "pymc", META_ANALYSIS, resources, limit=limit)
                worker.validate(request, DIGEST, DIGEST)
        for limit in (0, 16_777_217):
            request = self.request(worker, "pymc", META_ANALYSIS, resources, limit=limit)
            with (
                self.subTest(limit=limit),
                self.assertRaisesRegex(worker.ContractError, "resources.maximum_output_bytes"),
            ):
                worker.validate(request, DIGEST, DIGEST)

    def test_the_declared_limit_bounds_the_result(self):
        for name, *contract in CASES:
            worker = load_worker(name)
            for limit, accepted in ((1_048_576, True), (2_000, False)):
                request = self.request(worker, *contract, limit=limit)
                with self.subTest(worker=name, limit=limit):
                    if accepted:
                        self.assertIn(b"plan", self.answer(worker, request))
                    else:
                        with self.assertRaisesRegex(
                            worker.ContractError, "result exceeds the 2000-byte output limit"
                        ):
                            self.answer(worker, request)


if __name__ == "__main__":
    unittest.main()
