#!/usr/bin/env python3
"""Prior-generative SBC for the inferred-kernel replicated patient LGCP."""

from __future__ import annotations

import sys
from functools import partial
from pathlib import Path
from typing import Any

import jax

jax.config.update("jax_enable_x64", True)
sys.path.append(str(Path(__file__).resolve().parent))

import numpy as np
from numpyro.infer import MCMC, NUTS

import marklab_numpyro_replicated_arbitrary_window_lgcp_inferred_kernel_worker as inferred_fit
from marklab_worker_support import replicated_lgcp_sbc
from marklab_worker_support.numpyro_nuts import run_chains
from marklab_worker_support.protocol import ContractError, run_worker, seeder, worker_digests
from marklab_worker_support.replicated_lgcp import (
    FIXED_KERNEL_WORKER,
    INFERRED_KERNEL_WORKER,
    matern32_latent_draw,
    pattern_distances,
    validate_inferred_kernel_request,
)

REQUEST_FORMAT = "marklab.numpyro_replicated_arbitrary_window_lgcp_inferred_kernel_sbc_request"
RESULT_FORMAT = "marklab.numpyro_replicated_arbitrary_window_lgcp_inferred_kernel_sbc_result"
CALIBRATED_PARAMETERS = (
    "group_effect",
    "patient_sd",
    "pattern_sd",
    "field_amplitude",
    "field_length_scale_um",
)


seed_for = seeder("marklab-replicated-inferred-kernel-lgcp-sbc-v1")


def validate(request: Any, lock_digest: str, worker_digest: str) -> dict[str, Any]:
    def validate_source(source_request: Any) -> dict[str, Any]:
        directory = Path(__file__).parent
        inferred_digest = worker_digests(directory / INFERRED_KERNEL_WORKER)[1]
        fixed_digest = worker_digests(directory / FIXED_KERNEL_WORKER)[1]
        return validate_inferred_kernel_request(
            source_request, lock_digest, inferred_digest, fixed_digest
        )

    return replicated_lgcp_sbc.validate_sbc_request(
        request, REQUEST_FORMAT, lock_digest, worker_digest, validate_source
    )


def simulate(
    config: dict[str, Any], rng: np.random.Generator, blocks: list[tuple[np.ndarray, np.ndarray]]
) -> tuple[dict[str, Any], Any]:
    """Draw one prior-generative data set, including the Matérn kernel scales."""
    truth = replicated_lgcp_sbc.draw_hierarchy_truth(config, rng)
    truth["field_amplitude"] = float(abs(rng.normal(0.0, config["field_amplitude_scale"])))
    truth["field_length_scale_um"] = float(
        abs(rng.normal(0.0, config["field_length_scale_scale_um"]))
    )
    if truth["field_amplitude"] <= 0.0 or truth["field_length_scale_um"] <= 0.0:
        raise ContractError("degenerate kernel prior draw")
    patient_effect, pattern_effect = replicated_lgcp_sbc.draw_random_effects(config, rng, truth)
    latent = matern32_latent_draw(
        config, blocks, truth["field_amplitude"], truth["field_length_scale_um"], rng
    )
    counts = replicated_lgcp_sbc.simulate_counts(
        config, rng, truth, patient_effect, pattern_effect, latent
    )
    return truth, counts


def run_sbc(config: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    maximum_tree_depth = int(config["maximum_tree_depth"])

    def sample_posterior(
        config: dict[str, Any], counts: np.ndarray, seed: int
    ) -> tuple[MCMC, dict[str, np.ndarray]]:
        fit_config = dict(config)
        fit_config["counts"] = counts
        kernel = NUTS(
            inferred_fit.make_model(fit_config),
            target_accept_prob=config["target_accept"],
            max_tree_depth=maximum_tree_depth,
        )
        return run_chains(kernel, config, jax.random.PRNGKey(seed))

    return replicated_lgcp_sbc.run_sbc(
        config,
        seed_for,
        partial(simulate, blocks=pattern_distances(config)),
        sample_posterior,
        inferred_fit.MONITORED,
        CALIBRATED_PARAMETERS,
        lambda samples: samples["latent_effect"],
        maximum_tree_depth,
    )


def main() -> None:
    replicated_lgcp_sbc.serve(__file__, validate, run_sbc, CALIBRATED_PARAMETERS, RESULT_FORMAT)


if __name__ == "__main__":
    run_worker(main, "marklab inferred-kernel replicated LGCP SBC failed")
