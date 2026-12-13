#!/usr/bin/env python3
"""Prior-generative SBC for the replicated exact-window patient LGCP."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import jax

jax.config.update("jax_enable_x64", True)
sys.path.append(str(Path(__file__).resolve().parent))

import numpy as np
from numpyro.infer import MCMC, NUTS

import marklab_numpyro_replicated_arbitrary_window_lgcp_worker as fixed_kernel_fit
from marklab_worker_support import replicated_lgcp_sbc
from marklab_worker_support.numpyro_nuts import run_chains
from marklab_worker_support.protocol import run_worker, seeder, worker_digests
from marklab_worker_support.replicated_lgcp import (
    FIXED_KERNEL_WORKER,
    center_within_groups,
    fixed_kernel_latent,
    validate_request,
)

REQUEST_FORMAT = "marklab.numpyro_replicated_arbitrary_window_lgcp_sbc_request"
RESULT_FORMAT = "marklab.numpyro_replicated_arbitrary_window_lgcp_sbc_result"
CALIBRATED_PARAMETERS = ("group_effect", "patient_sd", "pattern_sd")


seed_for = seeder("marklab-replicated-lgcp-sbc-v1")


def validate(request: Any, lock_digest: str, worker_digest: str) -> dict[str, Any]:
    def validate_source(source_request: Any) -> dict[str, Any]:
        pymc_worker_digest = worker_digests(Path(__file__).with_name(FIXED_KERNEL_WORKER))[1]
        return validate_request(source_request, lock_digest, pymc_worker_digest)

    return replicated_lgcp_sbc.validate_sbc_request(
        request, REQUEST_FORMAT, lock_digest, worker_digest, validate_source
    )


def simulate(config: dict[str, Any], rng: np.random.Generator) -> tuple[dict[str, Any], Any]:
    """Draw one prior-generative data set from the fixed-kernel model."""
    truth = replicated_lgcp_sbc.draw_hierarchy_truth(config, rng)
    patient_effect, pattern_effect = replicated_lgcp_sbc.draw_random_effects(config, rng, truth)
    latent = config["cholesky"] @ rng.normal(0.0, 1.0, len(config["counts"]))
    center_within_groups(latent, config["pattern_index"], len(config["pattern_ids"]))
    counts = replicated_lgcp_sbc.simulate_counts(
        config, rng, truth, patient_effect, pattern_effect, latent
    )
    return truth, counts


def run_sbc(config: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    maximum_tree_depth = int(config["policy"]["maximum_tree_depth"])
    kernel = NUTS(
        fixed_kernel_fit.model,
        target_accept_prob=config["target_accept"],
        max_tree_depth=maximum_tree_depth,
    )

    def sample_posterior(
        config: dict[str, Any], counts: np.ndarray, seed: int
    ) -> tuple[MCMC, dict[str, np.ndarray]]:
        arguments = fixed_kernel_fit.model_data(config, counts)
        return run_chains(kernel, config, jax.random.PRNGKey(seed), arguments)

    return replicated_lgcp_sbc.run_sbc(
        config,
        seed_for,
        simulate,
        sample_posterior,
        fixed_kernel_fit.MONITORED,
        CALIBRATED_PARAMETERS,
        lambda samples: fixed_kernel_latent(config, samples["field_raw"]),
        maximum_tree_depth,
    )


def main() -> None:
    replicated_lgcp_sbc.serve(__file__, validate, run_sbc, CALIBRATED_PARAMETERS, RESULT_FORMAT)


if __name__ == "__main__":
    run_worker(main, "marklab replicated LGCP SBC failed")
