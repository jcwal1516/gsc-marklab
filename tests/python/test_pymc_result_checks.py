import sys
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np
import xarray as xr

from worker_loading import WORKERS, load_worker

sys.path.insert(0, str(WORKERS))

from marklab_worker_support.pymc_request import validate_policy  # noqa: E402

CHAINS, DRAWS = 2, 100
SAMPLING = {
    "chains": CHAINS,
    "tune": 100,
    "draws": DRAWS,
    "target_accept": 0.9,
    "seed": 17,
    "maximum_tree_depth": 10,
}
POLICY = {
    "prior_predictive_draws": 50,
    "maximum_r_hat": 10.0,
    "minimum_bulk_ess": 1.0,
    "minimum_tail_ess": 1.0,
    "minimum_ebfmi": 0.01,
    "maximum_divergences": 0,
    "maximum_tree_depth_hits": 0,
    "maximum_tree_depth": 10,
}


def fake_posterior(variables):
    """A sampler result holding ``variables``, each of shape ``(chain, draw, ...)``."""
    rng = np.random.default_rng(3)
    stats = {
        "energy": rng.normal(size=(CHAINS, DRAWS)),
        "diverging": np.zeros((CHAINS, DRAWS), dtype=bool),
        "reached_max_treedepth": np.zeros((CHAINS, DRAWS), dtype=bool),
    }

    def dataset(values):
        return xr.Dataset(
            {
                name: (("chain", "draw", *(f"{name}_{axis}" for axis in range(value.ndim - 2))), value)
                for name, value in values.items()
            }
        )

    return xr.DataTree.from_dict(
        {"posterior": dataset(variables), "sample_stats": dataset(stats)}
    )


class ReplicatedLgcpDrawChecksTest(unittest.TestCase):
    def fit(self, suffix, **replaced):
        worker = load_worker(f"marklab_pymc_replicated_arbitrary_window_lgcp{suffix}_worker")
        rng = np.random.default_rng(5)
        draws = {
            name: rng.normal(size=(CHAINS, DRAWS, *shape))
            for name, shape in {
                "intercept": (),
                "group_effect": (),
                "covariate_effect": (),
                "patient_raw": (2,),
                "pattern_raw": (2,),
                "field_raw": (4,),
                "patient_effect": (2,),
                "pattern_effect": (2,),
                "latent_effect": (4,),
            }.items()
        }
        for name in ("patient_sd", "pattern_sd", "field_amplitude", "field_length_scale_um"):
            draws[name] = np.abs(rng.normal(size=(CHAINS, DRAWS)))
        draws["expected_count"] = np.exp(rng.normal(size=(CHAINS, DRAWS, 4)))
        for name, value in replaced.items():
            draws[name][0, 0] = value
        indices = np.asarray([0, 0, 1, 1])
        config = {
            **SAMPLING,
            "policy": validate_policy(POLICY),
            "priors": {
                "intercept_mean": 0.0,
                "intercept_sd": 1.0,
                "group_effect_sd": 1.0,
                "covariate_effect_sd": 1.0,
                "patient_sd_scale": 1.0,
                "pattern_sd_scale": 1.0,
            },
            "field_amplitude_scale": 1.0,
            "field_length_scale_scale_um": 1.0,
            "kernel_jitter": 1.0e-6,
            "kernel_cube_work": 1,
            "patient_ids": ["p0", "p1"],
            "pattern_ids": ["s0", "s1"],
            "pattern_patient_index": np.asarray([0, 1]),
            "patient_index": indices,
            "pattern_index": indices,
            "group": np.asarray([0.0, 1.0]),
            "covariate": np.zeros(4),
            "weight": np.ones(4),
            "counts": np.asarray([1, 0, 2, 1]),
            "cholesky": np.eye(4),
            "request": {
                "backend": {},
                "input_sha256": "input",
                "nodes": [
                    {"pattern_id": f"s{index // 2}", "node_id": f"n{index}", "x_um": index, "y_um": 0.0}
                    for index in range(4)
                ],
            },
            "outer_request": {"source_request_sha256": "source"},
        }
        with mock.patch.object(worker.pm, "sample", return_value=fake_posterior(draws)):
            return worker.fit(config, "request", "lock", "worker")

    def test_diagnostics_are_computed_from_the_draws(self):
        for suffix in ("", "_inferred_kernel"):
            for replaced, valid in (
                ({}, True),
                ({"expected_count": 0.0}, False),
                ({"latent_effect": np.inf}, False),
                ({"patient_effect": np.nan}, False),
            ):
                with self.subTest(worker=suffix, replaced=replaced), np.errstate(invalid="ignore"):
                    result = self.fit(suffix, **replaced)
                    self.assertIs(result["diagnostics"]["prior_predictive_finite"], True)
                    self.assertIs(result["diagnostics"]["posterior_finite"], valid)
                    self.assertIs(result["diagnostics"]["constraints_valid"], valid)
                    self.assertEqual(result["fit_state"], "complete" if valid else "nonconverged")


ORDINAL_SITE_WORKERS = (
    "marklab_pymc_nonproportional_ordinal_group_site_worker",
    "marklab_pymc_ordinal_group_site_hierarchy_worker",
)


def ordinal_request(worker, *, first_site="s0", scale=1.0):
    digest = "0" * 64
    sites = [first_site, *(f"s{index}" for index in range(1, 8))]
    scales = {key: scale for key in worker.MODEL_KEYS if key.endswith("_prior_sd")}
    return {
        "format": "marklab.pymc_worker_request",
        "version": 1,
        "backend": {
            "name": "pymc",
            "version": worker.pymc_request.versions.PYMC,
            "python_version": worker.pymc_request.versions.PYTHON,
            "environment_lock_sha256": digest,
            "worker_sha256": digest,
        },
        "model": {
            **worker.MODEL_CONSTANTS,
            **scales,
            "format": "marklab.bayesian_model_ir",
            "version": 1,
            "reference_group": "a",
            "comparison_group": "b",
            "ordered_levels": ["low", "middle", "high"],
        },
        "site_ids": sites,
        "patients": [
            {
                "patient_id": f"p{index:02}",
                "site_id": sites[index // 4],
                "group": "ab"[index % 2],
                "outcome_code": index % 3,
            }
            for index in range(32)
        ],
        "sampling": {
            "chains": CHAINS,
            "tune_per_chain": 100,
            "draws_per_chain": DRAWS,
            "target_accept": 0.9,
            "seed": 17,
        },
        "resources": {
            "maximum_patients": 1024,
            "maximum_sites": 64,
            "maximum_levels": 8,
            "maximum_total_iterations": 400_000,
            "maximum_output_bytes": 2_097_152,
            "timeout_seconds": 180,
        },
        "diagnostic_policy": POLICY,
    }


class OrdinalSiteWorkersTest(unittest.TestCase):
    def test_site_ids_follow_the_identifier_rule(self):
        digest = "0" * 64
        for name in ORDINAL_SITE_WORKERS:
            worker = load_worker(name)
            worker.validate(ordinal_request(worker), digest, digest)
            for site in ("", " a", "a\n"):
                with (
                    self.subTest(worker=name, site=site),
                    self.assertRaisesRegex(
                        worker.ContractError, "model groups, levels, or sites are invalid"
                    ),
                ):
                    worker.validate(ordinal_request(worker, first_site=site), digest, digest)

    def test_prior_check_simulates_the_requested_prior(self):
        digest = "0" * 64
        rng = np.random.default_rng(7)
        draws = {}
        for name in ("cutpoints", "reference_cutpoints", "comparison_cutpoints"):
            draws[name] = np.sort(rng.normal(size=(CHAINS, DRAWS, 2)), axis=-1)
        for name in ("site_intercept_sd", "site_group_slope_sd"):
            draws[name] = np.abs(rng.normal(size=(CHAINS, DRAWS)))
        draws["global_group_log_odds_effect"] = rng.normal(size=(CHAINS, DRAWS))
        for name in ("site_intercept", "site_group_slope_deviation"):
            raw = rng.normal(size=(CHAINS, DRAWS, 8))
            draws[name] = raw - raw.mean(axis=-1, keepdims=True)
        for name in ("site_intercept_raw", "site_group_slope_raw"):
            draws[name] = rng.normal(size=(CHAINS, DRAWS, 8))
        outcome = SimpleNamespace(values=rng.integers(0, 3, size=(CHAINS, DRAWS, 32)))
        for name in ORDINAL_SITE_WORKERS:
            worker = load_worker(name)
            # Scales near the float64 maximum overflow, so no prior level probability exists.
            for scale, finite in ((1.0, True), (1e308, False)):
                config = worker.validate(ordinal_request(worker, scale=scale), digest, digest)
                with (
                    self.subTest(worker=name, scale=scale),
                    np.errstate(over="ignore", invalid="ignore"),
                    mock.patch.multiple(
                        worker.pymc_nuts,
                        nuts=mock.Mock(return_value=fake_posterior(draws)),
                        posterior_predictive=mock.Mock(
                            return_value={"posterior_predictive": {"outcome": outcome}}
                        ),
                    ),
                ):
                    result = worker.fit(config, "request", "lock", "worker")
                    self.assertIs(result["diagnostics"]["posterior_finite"], True)
                    self.assertIs(result["diagnostics"]["constraints_valid"], True)
                    self.assertIs(result["diagnostics"]["prior_predictive_finite"], finite)


if __name__ == "__main__":
    unittest.main()
