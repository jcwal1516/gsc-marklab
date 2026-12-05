#!/usr/bin/env python3
"""Bounded simulation-based calibration for Marklab's NumPyro Gaussian patient hierarchy."""

from __future__ import annotations

import sys
from functools import partial
from pathlib import Path
from typing import Any

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np
from numpyro.infer import NUTS

sys.path.append(str(Path(__file__).resolve().parent))

import marklab_numpyro_hierarchical_worker as hierarchy
from marklab_worker_support import numpyro_sbc, versions
from marklab_worker_support.nuts_contract import nuts_sampling
from marklab_worker_support.protocol import (
    MIB,
    ContractError,
    envelope,
    exact,
    integer,
    number,
    obj,
    run_worker,
    seeder,
)

REQUEST_FORMAT = "marklab.numpyro_hierarchical_sbc_worker_request"
RESULT_FORMAT = "marklab.numpyro_hierarchical_sbc_worker_result"
PARAMETERS = ["global_mean", "between_patient_sd"]


def validate(request: Any, lock_digest: str, worker_digest: str) -> dict[str, Any]:
    request = envelope(
        request,
        {
            "format",
            "version",
            "backend",
            "jax_version",
            "model",
            "sampling",
            "calibration",
            "diagnostic_policy",
            "resources",
        },
        REQUEST_FORMAT,
        ("numpyro", versions.NUMPYRO, lock_digest, worker_digest),
        backend_path="request.backend",
    )
    exact(request["jax_version"], versions.JAX, "request.jax_version")

    model = obj(
        request["model"],
        {
            "format",
            "version",
            "family",
            "global_mean_prior",
            "between_patient_sd_prior",
            "patient_effect_parameterization",
            "likelihood",
            "observation_unit",
            "biological_unit",
            "hierarchy",
            "spatial_component",
            "generated_quantities",
            "posterior_predictive_statistics",
            "backend_capability",
            "maturity",
        },
        "request.model",
    )
    exact(model["format"], "marklab.bayesian_model_ir", "model.format")
    exact(model["version"], 1, "model.version")
    exact(model["family"], "gaussian_patient_varying_intercept", "model.family")
    global_prior = obj(
        model["global_mean_prior"], {"family", "mean", "sd", "rationale"}, "global prior"
    )
    exact(global_prior["family"], "normal", "global prior family")
    global_mean = number(global_prior["mean"], "global prior mean")
    global_sd = number(global_prior["sd"], "global prior sd")
    between_prior = obj(
        model["between_patient_sd_prior"],
        {"family", "sd", "support", "rationale"},
        "between prior",
    )
    exact(between_prior["family"], "half_normal", "between prior family")
    between_sd = number(between_prior["sd"], "between prior sd")
    likelihood = obj(model["likelihood"], {"family", "known_sigma", "link"}, "likelihood")
    exact(likelihood["family"], "normal_known_sigma", "likelihood.family")
    known_sigma = number(likelihood["known_sigma"], "known sigma")
    if min(global_sd, between_sd, known_sigma) <= 0.0:
        raise ContractError("hierarchy scales must be positive")

    sampling = nuts_sampling(request["sampling"], "sampling")

    calibration = obj(
        request["calibration"],
        {
            "replicates",
            "patient_count",
            "observations_per_patient",
            "rank_bins",
            "interval_probability",
            "minimum_rank_uniformity_p_value",
            "minimum_coverage",
            "maximum_coverage",
        },
        "calibration",
    )
    replicates = integer(calibration["replicates"], "calibration.replicates", 20, 100)
    patients = integer(calibration["patient_count"], "calibration.patient_count", 3, 32)
    observations_per_patient = integer(
        calibration["observations_per_patient"], "calibration.observations_per_patient", 2, 32
    )
    rank_bins = integer(calibration["rank_bins"], "calibration.rank_bins", 2, 100)
    interval = number(calibration["interval_probability"], "calibration.interval_probability")
    exact(interval, 0.9, "calibration.interval_probability")
    minimum_rank_p = number(
        calibration["minimum_rank_uniformity_p_value"],
        "calibration.minimum_rank_uniformity_p_value",
    )
    minimum_coverage = number(calibration["minimum_coverage"], "calibration.minimum_coverage")
    maximum_coverage = number(calibration["maximum_coverage"], "calibration.maximum_coverage")

    policy = obj(
        request["diagnostic_policy"],
        {
            "prior_predictive_draws",
            "maximum_r_hat",
            "minimum_bulk_ess",
            "minimum_tail_ess",
            "minimum_ebfmi",
            "maximum_divergences",
            "maximum_tree_depth_hits",
            "maximum_tree_depth",
        },
        "diagnostic_policy",
    )
    resources = obj(
        request["resources"],
        {
            "maximum_replicates",
            "maximum_simulated_observations",
            "maximum_total_iterations",
            "maximum_output_bytes",
            "timeout_seconds",
        },
        "resources",
    )
    if replicates > integer(resources["maximum_replicates"], "resources.replicates", 1, 100):
        raise ContractError("replicates exceed resources")
    total_iterations = replicates * sampling["chains"] * (sampling["tune"] + sampling["draws"])
    maximum_iterations = integer(
        resources["maximum_total_iterations"], "resources.iterations", 1, 1_000_000
    )
    if total_iterations > maximum_iterations:
        raise ContractError("iterations exceed resources")
    maximum_observations = integer(
        resources["maximum_simulated_observations"], "resources.observations", 1, 100_000
    )
    if replicates * patients * observations_per_patient > maximum_observations:
        raise ContractError("simulated observations exceed resources")
    return {
        "global_mean": global_mean,
        "global_sd": global_sd,
        "between_sd": between_sd,
        "known_sigma": known_sigma,
        **sampling,
        "replicates": replicates,
        "patients": patients,
        "observations_per_patient": observations_per_patient,
        "rank_bins": rank_bins,
        "minimum_rank_p": minimum_rank_p,
        "minimum_coverage": minimum_coverage,
        "maximum_coverage": maximum_coverage,
        "maximum_r_hat": number(policy["maximum_r_hat"], "policy.maximum_r_hat"),
        "minimum_bulk_ess": number(policy["minimum_bulk_ess"], "policy.minimum_bulk_ess"),
        "minimum_tail_ess": number(policy["minimum_tail_ess"], "policy.minimum_tail_ess"),
        "minimum_ebfmi": number(policy["minimum_ebfmi"], "policy.minimum_ebfmi"),
        "maximum_divergences": integer(
            policy["maximum_divergences"], "policy.maximum_divergences", 0, 2**63 - 1
        ),
        "maximum_tree_depth_hits": integer(
            policy["maximum_tree_depth_hits"], "policy.maximum_tree_depth_hits", 0, 2**63 - 1
        ),
        "maximum_tree_depth": integer(
            policy["maximum_tree_depth"], "policy.maximum_tree_depth", 1, 32
        ),
        "maximum_output_bytes": integer(
            resources["maximum_output_bytes"], "resources.output", 1, 2 * MIB
        ),
    }


seed_for = seeder("marklab-hierarchical-sbc-v1")


def simulate(config: dict[str, Any], rng: np.random.Generator) -> tuple[dict[str, Any], Any]:
    """Draw the truth and the observations from the hierarchy that ``hierarchy.model`` defines.

    A normal global mean, a half-normal between-patient SD, non-centred patient means, and
    normal observations with the known SD; return the truth and the model arguments.
    """
    patient_index = np.repeat(
        np.arange(config["patients"], dtype=np.int32), config["observations_per_patient"]
    )
    true_global = float(rng.normal(config["global_mean"], config["global_sd"]))
    true_between = float(abs(rng.normal(0.0, config["between_sd"])))
    patient_means = true_global + true_between * rng.normal(0.0, 1.0, config["patients"])
    observations = rng.normal(patient_means[patient_index], config["known_sigma"])
    truth = {"global_mean": true_global, "between_patient_sd": true_between}
    return truth, {
        "patient_index": jnp.asarray(patient_index),
        "observations": jnp.asarray(observations),
        "patient_count": config["patients"],
        "global_prior_mean": config["global_mean"],
        "global_prior_sd": config["global_sd"],
        "between_prior_sd": config["between_sd"],
        "known_sigma": config["known_sigma"],
    }


def fit(
    kernel: NUTS, config: dict[str, Any], arguments: dict[str, Any], seed: int
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Refit ``hierarchy.model`` to one simulated data set by NUTS."""
    key = jax.random.PRNGKey(seed)
    return numpyro_sbc.sample_replicate(kernel, config, key, PARAMETERS, arguments)


def ranks(
    config: dict[str, Any], samples: Any, truth: dict[str, Any], arguments: Any, index: int
) -> dict[str, Any]:
    """Rank the true global mean and between-patient SD among the posterior draws."""
    return numpyro_sbc.scalar_ranks(truth, {name: samples[name].reshape(-1) for name in truth})


def run_sbc(config: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Simulate prior-generated data sets and refit the hierarchy to each by NUTS.

    The E-BFMI gates convergence but, unlike the other diagnostics, is not reported per
    replicate.
    """
    kernel = NUTS(
        hierarchy.model,
        target_accept_prob=config["target_accept"],
        max_tree_depth=config["maximum_tree_depth"],
    )
    completed, failures = numpyro_sbc.calibrate(
        config, seed_for, simulate, partial(fit, kernel), ranks
    )
    rows = [
        {key: value for key, value in row.items() if key != "minimum_ebfmi"} for row in completed
    ]
    return rows, failures


def main() -> None:
    numpyro_sbc.answer(__file__, validate, run_sbc, PARAMETERS, RESULT_FORMAT)


if __name__ == "__main__":
    run_worker(main, "Marklab hierarchy SBC worker failed")
