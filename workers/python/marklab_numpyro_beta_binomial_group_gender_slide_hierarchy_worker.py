#!/usr/bin/env python3

from __future__ import annotations

import sys
from functools import partial
from pathlib import Path
from typing import Any

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpyro
import numpyro.distributions as dist

sys.path.append(str(Path(__file__).resolve().parent))

from marklab_worker_support import beta_binomial_slide_hierarchy as source_contract
from marklab_worker_support.count_summaries import slide_hierarchy_report
from marklab_worker_support.numpyro_nuts import (
    fit_with_report,
    result_header,
    serve_source_request,
)
from marklab_worker_support.protocol import run_worker, seeder

REQUEST_FORMAT = "marklab.numpyro_beta_binomial_group_gender_slide_hierarchy_worker_request"
RESULT_FORMAT = "marklab.numpyro_beta_binomial_group_gender_slide_hierarchy_worker_result"
MONITORED = [
    "intercept_log_odds",
    "group_log_odds_effect",
    "gender_log_odds_effect",
    "patient_log_odds_sd",
    "slide_concentration",
    "patient_log_odds_effect",
]


seed_for = seeder("marklab-numpyro-beta-binomial-group-gender-slide-hierarchy-v1")


def model(
    observed_successes: jnp.ndarray | None,
    trials: jnp.ndarray,
    patient_index: jnp.ndarray,
    patient_group_indicator: jnp.ndarray,
    patient_gender_indicator: jnp.ndarray,
    patient_count: int,
    intercept_mean: float,
    intercept_sd: float,
    group_sd: float,
    gender_sd: float,
    patient_sd_prior: float,
    concentration_sd: float,
) -> None:
    intercept = numpyro.sample("intercept_log_odds", dist.Normal(intercept_mean, intercept_sd))
    group_effect = numpyro.sample("group_log_odds_effect", dist.Normal(0.0, group_sd))
    gender_effect = numpyro.sample("gender_log_odds_effect", dist.Normal(0.0, gender_sd))
    patient_sd = numpyro.sample("patient_log_odds_sd", dist.HalfNormal(patient_sd_prior))
    patient_z = numpyro.sample(
        "patient_standardized_effect", dist.Normal(0.0, 1.0).expand((patient_count,))
    )
    patient_effect = numpyro.deterministic("patient_log_odds_effect", patient_sd * patient_z)
    patient_probability = numpyro.deterministic(
        "patient_probability",
        jax.nn.sigmoid(
            intercept
            + patient_group_indicator * group_effect
            + patient_gender_indicator * gender_effect
            + patient_effect
        ),
    )
    concentration = numpyro.sample("slide_concentration", dist.HalfNormal(concentration_sd))
    probability = patient_probability[patient_index]
    numpyro.sample(
        "successes",
        dist.BetaBinomial(
            probability * concentration,
            (1.0 - probability) * concentration,
            total_count=trials,
        ),
        obs=observed_successes,
    )


def model_arguments(config: dict[str, Any]) -> dict[str, Any]:
    return {
        "trials": jnp.asarray(config["trials"]),
        "patient_index": jnp.asarray(config["patient_index"]),
        "patient_group_indicator": jnp.asarray(config["patient_group_indicator"]),
        "patient_gender_indicator": jnp.asarray(config["patient_gender_indicator"]),
        "patient_count": len(config["patient_ids"]),
        "intercept_mean": config["intercept_mean"],
        "intercept_sd": config["intercept_sd"],
        "group_sd": config["group_sd"],
        "gender_sd": config["gender_sd"],
        "patient_sd_prior": config["patient_sd_prior"],
        "concentration_sd": config["concentration_sd"],
    }


def fit(
    config: dict[str, Any], request_sha: str, source_sha: str, lock_sha: str, worker_sha: str
) -> dict[str, Any]:
    return {
        **result_header(RESULT_FORMAT, lock_sha, worker_sha, request_sha, source_sha),
        **fit_with_report(
            model,
            config,
            seed_for,
            MONITORED,
            "successes",
            model_arguments(config),
            partial(slide_hierarchy_report, config),
        ),
    }


def main() -> None:
    serve_source_request(
        __file__,
        REQUEST_FORMAT,
        source_contract,
        fit,
        input_limit=source_contract.INPUT_LIMIT,
        output_limit="maximum_output_bytes",
        newline=False,
    )


if __name__ == "__main__":
    run_worker(main, "Marklab NumPyro slide hierarchy worker failed")
