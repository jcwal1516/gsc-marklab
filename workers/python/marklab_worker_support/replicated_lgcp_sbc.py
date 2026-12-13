"""Prior-generative SBC harness for the fixed- and inferred-kernel replicated patient LGCP.

Each replicate draws the regression coefficients, hierarchy scales, and (for the inferred
kernel) the Matérn amplitude and length scale from their priors, simulates node counts on the
physical source design, refits the NumPyro model by NUTS, and records the SBC rank and 90%
coverage of the monitored parameters and of one physical latent node.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from functools import partial
from typing import Any

import jax
import numpy as np
import numpyro
from numpyro.infer import MCMC

from . import numpyro_sbc, versions
from .numpyro_nuts import nuts_diagnostics
from .protocol import (
    MIB,
    ContractError,
    envelope,
    exact,
    integer,
    number,
    obj,
    read_request,
    require_versions,
    sha256_digest,
    worker_digests,
    write_result,
)
from .replicated_lgcp import center_within_groups, expected_counts


def validate_sbc_request(
    request: Any,
    request_format: str,
    lock_digest: str,
    worker_digest: str,
    validate_source: Callable[[Any], dict[str, Any]],
) -> dict[str, Any]:
    """Validate an SBC request whose source request ``validate_source`` turns into a config."""
    request = envelope(
        request,
        {
            "format",
            "version",
            "backend",
            "jax_version",
            "source_request_sha256",
            "source_request",
            "calibration",
            "resources",
        },
        request_format,
        ("numpyro", versions.NUMPYRO, lock_digest, worker_digest),
    )
    exact(request["jax_version"], versions.JAX, "request.jax_version")
    source_digest = sha256_digest(request["source_request_sha256"], "source request digest")
    config = validate_source(request["source_request"])
    calibration = obj(
        request["calibration"],
        {
            "replicates",
            "rank_bins",
            "interval_probability",
            "latent_node_index",
            "minimum_rank_uniformity_p_value",
            "minimum_coverage",
            "maximum_coverage",
        },
        "calibration",
    )
    config["replicates"] = integer(calibration["replicates"], "calibration.replicates", 20, 100)
    config["rank_bins"] = integer(calibration["rank_bins"], "calibration.rank_bins", 2, 20)
    config["latent_node_index"] = integer(
        calibration["latent_node_index"],
        "calibration.latent_node_index",
        0,
        len(config["counts"]) - 1,
    )
    exact(number(calibration["interval_probability"], "calibration.interval"), 0.9, "interval")
    config["minimum_rank_p"] = number(
        calibration["minimum_rank_uniformity_p_value"], "calibration.minimum_rank_p"
    )
    config["minimum_coverage"] = number(
        calibration["minimum_coverage"], "calibration.minimum_coverage"
    )
    config["maximum_coverage"] = number(
        calibration["maximum_coverage"], "calibration.maximum_coverage"
    )
    if not (
        0.0 <= config["minimum_rank_p"] <= 1.0
        and 0.0 <= config["minimum_coverage"] <= config["maximum_coverage"] <= 1.0
    ):
        raise ContractError("calibration thresholds are invalid")
    resources = obj(
        request["resources"],
        {
            "maximum_replicates",
            "maximum_simulated_nodes",
            "maximum_total_iterations",
            "maximum_output_bytes",
            "timeout_seconds",
        },
        "resources",
    )
    maximum_replicates = integer(
        resources["maximum_replicates"], "resources.maximum_replicates", 20, 100
    )
    if config["replicates"] > maximum_replicates:
        raise ContractError("replicate ceiling exceeded")
    maximum_nodes = integer(
        resources["maximum_simulated_nodes"], "resources.maximum_simulated_nodes", 1, 51_200
    )
    if config["replicates"] * len(config["counts"]) > maximum_nodes:
        raise ContractError("simulated-node ceiling exceeded")
    iterations = config["replicates"] * config["chains"] * (config["tune"] + config["draws"])
    maximum_iterations = integer(
        resources["maximum_total_iterations"], "resources.maximum_total_iterations", 1, 2_000_000
    )
    if iterations > maximum_iterations:
        raise ContractError("iteration ceiling exceeded")
    config["maximum_output_bytes"] = integer(
        resources["maximum_output_bytes"], "resources.maximum_output_bytes", 1, 2 * 1_048_576
    )
    config["source_request_sha256"] = source_digest
    return config


def draw_hierarchy_truth(config: dict[str, Any], rng: np.random.Generator) -> dict[str, float]:
    """Draw the intercept, regression effects, and hierarchy scales from their priors."""
    priors = config["priors"]
    return {
        "intercept": float(rng.normal(priors["intercept_mean"], priors["intercept_sd"])),
        "group_effect": float(rng.normal(0.0, priors["group_effect_sd"])),
        "covariate_effect": float(rng.normal(0.0, priors["covariate_effect_sd"])),
        "patient_sd": float(abs(rng.normal(0.0, priors["patient_sd_scale"]))),
        "pattern_sd": float(abs(rng.normal(0.0, priors["pattern_sd_scale"]))),
    }


def draw_random_effects(
    config: dict[str, Any], rng: np.random.Generator, truth: dict[str, float]
) -> tuple[np.ndarray, np.ndarray]:
    """Draw patient effects and within-patient-centred pattern effects."""
    patient_effect = truth["patient_sd"] * rng.normal(0.0, 1.0, len(config["patient_ids"]))
    pattern_raw = rng.normal(0.0, 1.0, len(config["pattern_ids"]))
    center_within_groups(pattern_raw, config["pattern_patient_index"], len(config["patient_ids"]))
    return patient_effect, truth["pattern_sd"] * pattern_raw


def simulate_counts(
    config: dict[str, Any],
    rng: np.random.Generator,
    truth: dict[str, float],
    patient_effect: np.ndarray,
    pattern_effect: np.ndarray,
    latent: np.ndarray,
) -> np.ndarray:
    """Draw Poisson node counts and record the true latent value of the monitored node."""
    expected = expected_counts(
        config,
        truth["intercept"],
        truth["group_effect"],
        truth["covariate_effect"],
        patient_effect,
        pattern_effect,
        latent,
    )
    if not np.isfinite(expected).all() or np.any(expected <= 0.0):
        raise ContractError("nonfinite prior-generative expected count")
    counts = rng.poisson(expected).astype(np.int64)
    if int(counts.sum()) > int(config["request"]["resources"]["maximum_total_events"]):
        raise ContractError("prior-generative event ceiling exceeded")
    truth["latent_node"] = float(latent[config["latent_node_index"]])
    return counts


def run_sbc(
    config: dict[str, Any],
    seed_for: Callable[..., int],
    simulate: numpyro_sbc.Simulate,
    sample_posterior: Callable[[dict[str, Any], np.ndarray, int], tuple[MCMC, Any]],
    monitored: Sequence[str],
    calibrated: Sequence[str],
    latent_draws: Callable[[dict[str, np.ndarray]], np.ndarray],
    maximum_tree_depth: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Run every replicate; a replicate that fails or misses the diagnostic policy is a failure.

    ``simulate`` returns the truth and the node counts; ``sample_posterior(config, counts,
    seed)`` returns the finished sampler and its float64 samples by chain (``run_chains``).
    ``calibrated`` names the sampled parameters whose ranks are recorded, and ``latent_draws``
    maps the samples to ``(chain, draw, node)`` latent-field draws.
    """

    def fit(
        config: dict[str, Any], counts: np.ndarray, seed: int
    ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        sampler, samples = sample_posterior(config, counts, seed)
        extra = sampler.get_extra_fields(group_by_chain=True)
        return samples, nuts_diagnostics(samples, monitored, extra, maximum_tree_depth)

    def ranks(
        config: dict[str, Any],
        samples: dict[str, np.ndarray],
        truth: dict[str, Any],
        counts: np.ndarray,
        index: int,
    ) -> dict[str, Any]:
        draws = {name: samples[name].reshape(-1) for name in calibrated}
        latent = latent_draws(samples)
        draws["latent_node"] = latent[..., config["latent_node_index"]].reshape(-1)
        return {
            "simulated_total_events": int(counts.sum()),
            **numpyro_sbc.scalar_ranks(truth, draws),
        }

    failure = partial(numpyro_sbc.diagnostics_failure, config=config["policy"])
    return numpyro_sbc.calibrate(config, seed_for, simulate, fit, ranks, failure)


def serve(
    worker_file: str,
    validate: Callable[[Any, str, str], dict[str, Any]],
    run: Callable[[dict[str, Any]], tuple[list[dict[str, Any]], list[dict[str, Any]]]],
    parameters: Sequence[str],
    result_format: str,
) -> None:
    """Answer one SBC request: ``validate(request, lock, worker)`` returns the configuration,
    ``run(config)`` the completed replicates and failures, and the result summarizes the ranks
    of ``parameters`` and of the monitored physical latent node."""
    require_versions(numpyro=numpyro.__version__, jax=jax.__version__)
    lock_digest, worker_digest = worker_digests(worker_file)
    raw = read_request(16 * MIB)
    config = validate(json.loads(raw), lock_digest, worker_digest)
    completed, failures = run(config)
    diagnostics = numpyro_sbc.summarize((*parameters, "latent_node"), completed, config)
    node = config["request"]["nodes"][config["latent_node_index"]]
    result = numpyro_sbc.result(
        result_format,
        raw,
        lock_digest,
        worker_digest,
        config,
        completed,
        failures,
        diagnostics,
        diagnostics.values(),
        input_sha256=config["request"]["input_sha256"],
        source_request_sha256=config["source_request_sha256"],
        physical_latent_pattern_id=node["pattern_id"],
        physical_latent_node_id=node["node_id"],
    )
    write_result(result, max_bytes=config["maximum_output_bytes"])
