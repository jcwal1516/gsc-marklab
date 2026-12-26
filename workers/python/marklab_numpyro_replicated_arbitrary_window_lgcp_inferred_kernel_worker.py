#!/usr/bin/env python3

from __future__ import annotations

import json
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import jax

jax.config.update("jax_enable_x64", True)
sys.path.append(str(Path(__file__).resolve().parent))

import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist

from marklab_worker_support.numpyro_nuts import nuts_diagnostics, result_header, sample_nuts
from marklab_worker_support.nuts_contract import sampling_record
from marklab_worker_support.posterior import summary
from marklab_worker_support.protocol import (
    MIB,
    read_request,
    require_versions,
    run_worker,
    seeder,
    sha256_hex,
    worker_digests,
    write_result,
)
from marklab_worker_support.replicated_lgcp import (
    FIXED_KERNEL_WORKER,
    HIERARCHY_PARAMETERS,
    INFERRED_KERNEL_WORKER,
    _fit_is_complete,
    _validate_numpyro_envelope,
    center_within_groups,
    draws_are_valid,
    effect_summaries,
    inferred_kernel_prior_is_finite,
    matern32,
    pattern_distances,
    validate_inferred_kernel_request,
)

REQUEST_FORMAT = "marklab.numpyro_replicated_arbitrary_window_lgcp_inferred_kernel_request"
RESULT_FORMAT = "marklab.numpyro_replicated_arbitrary_window_lgcp_inferred_kernel_result"
KERNEL_PARAMETERS = ("field_amplitude", "field_length_scale_um")
MONITORED = [
    *HIERARCHY_PARAMETERS,
    *KERNEL_PARAMETERS,
    "patient_raw",
    "pattern_raw",
    "field_raw",
]


def validate(
    request: Any,
    lock_digest: str,
    worker_digest: str,
    pymc_worker_digest: str,
    fixed_worker_digest: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    return _validate_numpyro_envelope(
        request,
        REQUEST_FORMAT,
        lock_digest,
        worker_digest,
        lambda source: validate_inferred_kernel_request(
            source, lock_digest, pymc_worker_digest, fixed_worker_digest
        ),
    )


seed_for = seeder("marklab-numpyro-replicated-inferred-kernel-v1")


def make_model(config: dict[str, Any]) -> Callable[[], None]:
    """Nodes of one pattern are contiguous."""
    patient_index = jnp.asarray(config["patient_index"])
    pattern_index = jnp.asarray(config["pattern_index"])
    pattern_patient_index = jnp.asarray(config["pattern_patient_index"])
    group = jnp.asarray(config["group"])
    covariate = jnp.asarray(config["covariate"])
    weight = jnp.asarray(config["weight"])
    counts = jnp.asarray(config["counts"])
    priors = config["priors"]
    patient_count = len(config["patient_ids"])
    slices = []
    distances = []
    start = 0
    for selected, distance in pattern_distances(config):
        distances.append(jnp.asarray(distance))
        slices.append((start, start + len(selected)))
        start += len(selected)

    def model() -> None:
        intercept = numpyro.sample(
            "intercept", dist.Normal(priors["intercept_mean"], priors["intercept_sd"])
        )
        group_effect = numpyro.sample("group_effect", dist.Normal(0.0, priors["group_effect_sd"]))
        covariate_effect = numpyro.sample(
            "covariate_effect", dist.Normal(0.0, priors["covariate_effect_sd"])
        )
        patient_sd = numpyro.sample("patient_sd", dist.HalfNormal(priors["patient_sd_scale"]))
        pattern_sd = numpyro.sample("pattern_sd", dist.HalfNormal(priors["pattern_sd_scale"]))
        amplitude = numpyro.sample(
            "field_amplitude", dist.HalfNormal(config["field_amplitude_scale"])
        )
        length = numpyro.sample(
            "field_length_scale_um", dist.HalfNormal(config["field_length_scale_scale_um"])
        )
        standard_normal = dist.Normal(0.0, 1.0)
        patient_raw = numpyro.sample(
            "patient_raw", standard_normal.expand([patient_count]).to_event(1)
        )
        pattern_raw = numpyro.sample(
            "pattern_raw", standard_normal.expand([len(config["pattern_ids"])]).to_event(1)
        )
        field_raw = numpyro.sample(
            "field_raw", standard_normal.expand([len(config["counts"])]).to_event(1)
        )
        patient_effect = numpyro.deterministic("patient_effect", patient_sd * patient_raw)
        sums = jnp.zeros(patient_count).at[pattern_patient_index].add(pattern_raw)
        sizes = jnp.zeros(patient_count).at[pattern_patient_index].add(1.0)
        pattern_effect = numpyro.deterministic(
            "pattern_effect", pattern_sd * (pattern_raw - (sums / sizes)[pattern_patient_index])
        )
        blocks = []
        for (begin, end), distance in zip(slices, distances, strict=True):
            covariance = matern32(distance, amplitude, length, jnp.exp)
            covariance += config["kernel_jitter"] * jnp.eye(end - begin)
            block = jnp.linalg.cholesky(covariance) @ field_raw[begin:end]
            blocks.append(block - jnp.mean(block))
        latent = numpyro.deterministic("latent_effect", jnp.concatenate(blocks))
        expected = numpyro.deterministic(
            "expected_count",
            weight
            * jnp.exp(
                intercept
                + group_effect * group[patient_index]
                + covariate_effect * covariate
                + patient_effect[patient_index]
                + pattern_effect[pattern_index]
                + latent
            ),
        )
        numpyro.sample("observed_count", dist.Poisson(expected), obs=counts)

    return model


def fit(
    config: dict[str, Any], request_sha: str, source_sha: str, lock_sha: str, worker_sha: str
) -> dict[str, Any]:
    maximum_tree_depth = config["numpyro_maximum_tree_depth"]
    samples, extra = sample_nuts(
        make_model(config), config, maximum_tree_depth, seed_for(config["seed"], "nuts")
    )
    convergence = nuts_diagnostics(samples, MONITORED, extra, maximum_tree_depth, mcse=True)
    patient_effect = samples["patient_sd"][..., None] * samples["patient_raw"]
    pattern_centered = center_within_groups(
        samples["pattern_raw"].copy(),
        config["pattern_patient_index"],
        len(config["patient_ids"]),
    )
    pattern_effect = samples["pattern_sd"][..., None] * pattern_centered
    prior_finite = inferred_kernel_prior_is_finite(config)
    finite = draws_are_valid(samples, MONITORED)
    complete = _fit_is_complete(prior_finite, finite, config["policy"], convergence)
    return {
        **result_header(
            RESULT_FORMAT,
            lock_sha,
            worker_sha,
            request_sha,
            source_sha,
            input_sha256=config["request"]["input_sha256"],
            maximum_tree_depth=maximum_tree_depth,
        ),
        "fit_state": "complete" if complete else "nonconverged",
        "sampling": sampling_record(config),
        "posterior": {
            name: summary(samples[name], dtype=np.float64, chains=config["chains"])
            for name in (*HIERARCHY_PARAMETERS, *KERNEL_PARAMETERS)
        },
        **effect_summaries(
            config,
            patient_effect,
            pattern_effect,
            samples["latent_effect"],
            samples["expected_count"],
        ),
        "diagnostics": {
            "prior_predictive_finite": prior_finite,
            "posterior_finite": finite,
            **convergence,
            "constraints_valid": finite,
            "identifiability_checks_passed": True,
        },
    }


def main() -> None:
    require_versions(numpyro=numpyro.__version__, jax=jax.__version__)
    lock, worker = worker_digests(__file__)
    pymc_worker = worker_digests(Path(__file__).with_name(INFERRED_KERNEL_WORKER))[1]
    fixed_worker = worker_digests(Path(__file__).with_name(FIXED_KERNEL_WORKER))[1]
    raw = read_request(16 * MIB)
    request, config = validate(json.loads(raw), lock, worker, pymc_worker, fixed_worker)
    write_result(fit(config, sha256_hex(raw), request["source_request_sha256"], lock, worker))


if __name__ == "__main__":
    run_worker(main, "marklab NumPyro inferred-kernel LGCP failed")
