#!/usr/bin/env python3

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist

sys.path.append(str(Path(__file__).resolve().parent))

from marklab_worker_support import beta_binomial_group_gender as source_contract
from marklab_worker_support.count_summaries import group_gender_report
from marklab_worker_support.numpyro_nuts import (
    fit_with_report,
    result_header,
    serve_source_request,
)
from marklab_worker_support.protocol import run_worker, seeder

REQUEST_FORMAT = "marklab.numpyro_beta_binomial_group_gender_worker_request"
RESULT_FORMAT = "marklab.numpyro_beta_binomial_group_gender_worker_result"
MONITORED = [
    "intercept_log_odds",
    "group_log_odds_effect",
    "gender_log_odds_effect",
    "concentration",
]


seed_for = seeder("marklab-numpyro-beta-binomial-group-gender-v1")


def model(
    observed_successes: jnp.ndarray | None,
    trials: jnp.ndarray,
    group_indicator: jnp.ndarray,
    gender_indicator: jnp.ndarray,
    intercept_mean: float,
    intercept_sd: float,
    group_sd: float,
    gender_sd: float,
    concentration_sd: float,
) -> None:
    intercept = numpyro.sample("intercept_log_odds", dist.Normal(intercept_mean, intercept_sd))
    group_effect = numpyro.sample("group_log_odds_effect", dist.Normal(0.0, group_sd))
    gender_effect = numpyro.sample("gender_log_odds_effect", dist.Normal(0.0, gender_sd))
    concentration = numpyro.sample("concentration", dist.HalfNormal(concentration_sd))
    probability = jax.nn.sigmoid(
        intercept + group_indicator * group_effect + gender_indicator * gender_effect
    )
    numpyro.sample(
        "successes",
        dist.BetaBinomial(
            probability * concentration,
            (1.0 - probability) * concentration,
            total_count=trials,
        ),
        obs=observed_successes,
    )


def fit(
    config: dict[str, Any], request_sha: str, source_sha: str, lock_sha: str, worker_sha: str
) -> dict[str, Any]:
    arguments = {
        "trials": jnp.asarray(config["trials"]),
        "group_indicator": jnp.asarray(config["group_indicator"]),
        "gender_indicator": jnp.asarray(config["gender_indicator"]),
        "intercept_mean": config["intercept_mean"],
        "intercept_sd": config["intercept_sd"],
        "group_sd": config["group_sd"],
        "gender_sd": config["gender_sd"],
        "concentration_sd": config["concentration_sd"],
    }

    def report(samples: dict[str, np.ndarray], replicated: np.ndarray) -> tuple[dict, bool]:
        return group_gender_report(
            config,
            samples["intercept_log_odds"],
            samples["group_log_odds_effect"],
            samples["gender_log_odds_effect"],
            samples["concentration"],
            replicated,
            np.random.default_rng(seed_for(config["seed"], "conditional")),
        )

    return {
        **result_header(RESULT_FORMAT, lock_sha, worker_sha, request_sha, source_sha),
        **fit_with_report(model, config, seed_for, MONITORED, "successes", arguments, report),
    }


def main() -> None:
    serve_source_request(__file__, REQUEST_FORMAT, source_contract, fit)


if __name__ == "__main__":
    run_worker(main, "Marklab NumPyro group/gender worker failed")
