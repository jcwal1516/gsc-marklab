#!/usr/bin/env python3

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
from marklab_worker_support import numpyro_sbc
from marklab_worker_support.normal_models import hierarchy_model
from marklab_worker_support.nuts_contract import UNBOUNDED_COUNT, nuts_policy, nuts_sampling
from marklab_worker_support.protocol import (
    MIB,
    ContractError,
    exact,
    integer,
    number,
    numpyro_envelope,
    obj,
    run_worker,
    seeder,
)

REQUEST_FORMAT = "marklab.numpyro_hierarchical_sbc_worker_request"
RESULT_FORMAT = "marklab.numpyro_hierarchical_sbc_worker_result"
PARAMETERS = ["global_mean", "between_patient_sd"]


def validate(request: Any, lock_digest: str, worker_digest: str) -> dict[str, Any]:
    request = numpyro_envelope(
        request,
        {"model", "sampling", "calibration", "diagnostic_policy", "resources"},
        REQUEST_FORMAT,
        lock_digest,
        worker_digest,
        backend_path="request.backend",
    )

    model = hierarchy_model(request["model"], "request.model")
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

    policy = nuts_policy(request["diagnostic_policy"], "policy", count_ceiling=UNBOUNDED_COUNT)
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
    integer(resources["timeout_seconds"], "resources.timeout", 1, 3_600)
    return {
        "global_mean": model["global_prior_mean"],
        "global_sd": model["global_prior_sd"],
        "between_sd": model["between_prior_sd"],
        "known_sigma": model["known_sigma"],
        **sampling,
        "replicates": replicates,
        "patients": patients,
        "observations_per_patient": observations_per_patient,
        "rank_bins": rank_bins,
        "minimum_rank_p": minimum_rank_p,
        "minimum_coverage": minimum_coverage,
        "maximum_coverage": maximum_coverage,
        **policy,
        "maximum_output_bytes": integer(
            resources["maximum_output_bytes"], "resources.output", 1, 2 * MIB
        ),
    }


seed_for = seeder("marklab-hierarchical-sbc-v1")


def simulate(config: dict[str, Any], rng: np.random.Generator) -> tuple[dict[str, Any], Any]:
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
    key = jax.random.PRNGKey(seed)
    return numpyro_sbc.sample_replicate(kernel, config, key, PARAMETERS, arguments)


def ranks(
    config: dict[str, Any], samples: Any, truth: dict[str, Any], arguments: Any, index: int
) -> dict[str, Any]:
    return numpyro_sbc.scalar_ranks(truth, {name: samples[name].reshape(-1) for name in truth})


def run_sbc(config: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """The E-BFMI gates convergence but, unlike the other diagnostics, is not reported per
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
