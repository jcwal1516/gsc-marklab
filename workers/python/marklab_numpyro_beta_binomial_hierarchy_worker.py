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

from marklab_worker_support import beta_binomial_hierarchy as source_contract
from marklab_worker_support.count_summaries import hierarchy_report
from marklab_worker_support.numpyro_nuts import (
    fit_with_report,
    result_header,
    serve_source_request,
)
from marklab_worker_support.protocol import run_worker, seeder

REQUEST_FORMAT = "marklab.numpyro_beta_binomial_hierarchy_worker_request"
RESULT_FORMAT = "marklab.numpyro_beta_binomial_hierarchy_worker_result"
MONITORED = ["population_probability", "concentration", "patient_probability"]


seed_for = seeder("marklab-numpyro-beta-binomial-v1")


def model(
    observed_successes: jnp.ndarray | None,
    trials: jnp.ndarray,
    patient_count: int,
    population_alpha: float,
    population_beta: float,
    concentration_sd: float,
) -> None:
    population = numpyro.sample(
        "population_probability", dist.Beta(population_alpha, population_beta)
    )
    concentration = numpyro.sample("concentration", dist.HalfNormal(concentration_sd))
    patient_probability = numpyro.sample(
        "patient_probability",
        dist.Beta(population * concentration, (1.0 - population) * concentration).expand(
            [patient_count]
        ),
    )
    numpyro.sample(
        "successes",
        dist.Binomial(total_count=trials, probs=patient_probability),
        obs=observed_successes,
    )


def fit(
    config: dict[str, Any], request_sha: str, source_sha: str, lock_sha: str, worker_sha: str
) -> dict[str, Any]:
    arguments = {
        "trials": jnp.asarray(config["trials"]),
        "patient_count": len(config["patient_ids"]),
        "population_alpha": config["population_alpha"],
        "population_beta": config["population_beta"],
        "concentration_sd": config["concentration_sd"],
    }

    def report(samples: dict[str, np.ndarray], replicated: np.ndarray) -> tuple[dict, bool]:
        return hierarchy_report(
            config,
            samples["population_probability"],
            samples["concentration"],
            samples["patient_probability"],
            replicated,
        )

    return {
        **result_header(RESULT_FORMAT, lock_sha, worker_sha, request_sha, source_sha),
        **fit_with_report(model, config, seed_for, MONITORED, "successes", arguments, report),
    }


def main() -> None:
    serve_source_request(__file__, REQUEST_FORMAT, source_contract, fit)


if __name__ == "__main__":
    run_worker(main, "Marklab NumPyro beta-binomial hierarchy worker failed")
