#!/usr/bin/env python3

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

sys.path.append(str(Path(__file__).resolve().parent))

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist

from marklab_worker_support import multitype_lgcp as lgcp
from marklab_worker_support.arbitrary_window import matern32
from marklab_worker_support.multitype_lgcp_numpyro import (
    hierarchical_model,
    prior_is_finite,
    sample_posterior,
)
from marklab_worker_support.numpyro_nuts import nuts_diagnostics, result_header
from marklab_worker_support.nuts_contract import fit_summary
from marklab_worker_support.protocol import (
    MIB,
    ContractError,
    integer,
    numpyro_envelope,
    read_request,
    require_versions,
    run_worker,
    seeder,
    sha256_digest,
    sha256_hex,
    worker_digests,
    write_result,
)

REQUEST_FORMAT = (
    "marklab.numpyro_replicated_arbitrary_window_multitype_lgcp_inferred_kernel_request"
)
RESULT_FORMAT = "marklab.numpyro_replicated_arbitrary_window_multitype_lgcp_inferred_kernel_result"
PYMC_INFERRED_WORKER = (
    "marklab_pymc_replicated_arbitrary_window_multitype_lgcp_inferred_kernel_worker.py"
)
PYMC_FIXED_WORKER = "marklab_pymc_replicated_arbitrary_window_multitype_lgcp_worker.py"
MONITORED = [
    "intercept",
    "group_effect",
    "covariate_effect",
    "patient_sd",
    "pattern_sd",
    "field_amplitude",
    "field_length_scale_um",
    "patient_raw",
    "pattern_raw",
    "field_raw",
]


def validate(
    request: Any,
    lock_sha: str,
    worker_sha: str,
    pymc_inferred_sha: str,
    pymc_fixed_sha: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    request = numpyro_envelope(
        request,
        {"source_request_sha256", "source_request", "maximum_tree_depth"},
        REQUEST_FORMAT,
        lock_sha,
        worker_sha,
    )
    source_sha = sha256_digest(request["source_request_sha256"], "source request digest")
    _, config = lgcp.validate_inferred_kernel_request(
        request["source_request"], lock_sha, pymc_inferred_sha, pymc_fixed_sha
    )
    config["numpyro_maximum_tree_depth"] = integer(
        request["maximum_tree_depth"], "maximum tree depth", 10, 14
    )
    config["source_request_sha256"] = source_sha
    return request, config


seed_for = seeder("marklab-numpyro-replicated-multitype-inferred-kernel-v1")


def make_model(config: dict[str, Any]) -> Any:
    blocks = [
        (selected, jnp.asarray(distance)) for selected, distance in lgcp.pattern_distances(config)
    ]

    def kernel_priors() -> tuple[Any, Any]:
        amplitude = numpyro.sample("field_amplitude", dist.HalfNormal(config["amplitude_scale"]))
        length = numpyro.sample("field_length_scale_um", dist.HalfNormal(config["length_scale"]))
        return amplitude, length

    def latent_field(field_raw: Any, kernel: tuple[Any, Any]) -> Any:
        amplitude, length = kernel
        latent_blocks = []
        for selected, distance in blocks:
            covariance = matern32(distance, amplitude, length, jnp.exp)
            covariance += config["kernel_jitter"] * jnp.eye(len(selected))
            block = field_raw[:, selected] @ jnp.linalg.cholesky(covariance).T
            latent_blocks.append(block - block.mean(axis=1, keepdims=True))
        return jnp.concatenate(latent_blocks, axis=1)

    return hierarchical_model(config, kernel_priors, latent_field)


def fit(config: dict[str, Any], request_sha: str, lock_sha: str, worker_sha: str) -> dict[str, Any]:
    model = make_model(config)
    prior_finite = prior_is_finite(
        model, config["policy"]["prior_draws"], seed_for(config["seed"], "prior")
    )
    if not prior_finite:
        raise ContractError("prior predictive counts are non-finite or outside the Poisson range")
    maximum_tree_depth = config["numpyro_maximum_tree_depth"]
    samples, flat, extra = sample_posterior(model, config, seed_for(config["seed"], "nuts"))
    patient_effect, pattern_effect = lgcp.hierarchy_effect_draws(
        config, flat["patient_sd"], flat["patient_raw"], flat["pattern_sd"], flat["pattern_raw"]
    )
    latent = np.asarray(samples["latent_effect"]).reshape(
        (-1, len(config["types"]), len(config["weights"]))
    )
    expected = np.asarray(samples["expected_count"]).reshape((-1, len(config["observed"])))
    diagnostics = nuts_diagnostics(samples, MONITORED, extra, maximum_tree_depth, mcse=True)
    constraints = bool(lgcp.centering_constraints_hold(config, pattern_effect, latent))
    finite = all(
        np.isfinite(value).all() for value in (patient_effect, pattern_effect, latent, expected)
    )
    return {
        **result_header(
            RESULT_FORMAT,
            lock_sha,
            worker_sha,
            request_sha,
            config["source_request_sha256"],
            input_sha256=config["input_sha"],
            maximum_tree_depth=maximum_tree_depth,
        ),
        **fit_summary(
            diagnostics,
            config,
            prior_finite,
            finite,
            constraints,
            policy=config["policy"],
            identifiable=constraints,
        ),
        "kernel_posterior": {
            "field_amplitude": lgcp.summarize(flat["field_amplitude"], config["chains"]),
            "field_length_scale_um": lgcp.summarize(
                flat["field_length_scale_um"], config["chains"]
            ),
        },
        **lgcp.posterior_sections(config, flat, patient_effect, pattern_effect, latent, expected),
    }


def main() -> None:
    require_versions(numpyro=numpyro.__version__, jax=jax.__version__)
    lock_sha, worker_sha = worker_digests(__file__)
    worker_directory = Path(__file__).parent
    pymc_inferred_sha = worker_digests(worker_directory / PYMC_INFERRED_WORKER)[1]
    pymc_fixed_sha = worker_digests(worker_directory / PYMC_FIXED_WORKER)[1]
    raw = read_request(64 * MIB)
    _, config = validate(json.loads(raw), lock_sha, worker_sha, pymc_inferred_sha, pymc_fixed_sha)
    write_result(fit(config, sha256_hex(raw), lock_sha, worker_sha))


if __name__ == "__main__":
    run_worker(main, "marklab NumPyro inferred multitype LGCP failed")
