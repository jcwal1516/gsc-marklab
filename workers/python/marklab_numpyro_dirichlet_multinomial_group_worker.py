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

from marklab_worker_support import dirichlet_multinomial_group as source_contract
from marklab_worker_support.count_summaries import (
    class_posterior_report,
    class_probabilities,
    predictive_class_report,
)
from marklab_worker_support.numpyro_nuts import (
    fit_with_report,
    result_header,
    serve_source_request,
)
from marklab_worker_support.protocol import run_worker, seeder

REQUEST_FORMAT = "marklab.numpyro_dirichlet_multinomial_group_worker_request"
RESULT_FORMAT = "marklab.numpyro_dirichlet_multinomial_group_worker_result"
MONITORED = ["baseline_logits", "group_log_ratio_effects", "concentration"]


seed_for = seeder("marklab-numpyro-dirichlet-multinomial-group-v1")


def model(
    observed_counts: jnp.ndarray | None,
    totals: jnp.ndarray,
    total_count_max: int,
    indicator: jnp.ndarray,
    classes: int,
    logit_sd: float,
    group_sd: float,
    concentration_sd: float,
) -> None:
    baseline = numpyro.sample("baseline_logits", dist.Normal(0.0, logit_sd).expand((classes - 1,)))
    effect = numpyro.sample(
        "group_log_ratio_effects", dist.Normal(0.0, group_sd).expand((classes - 1,))
    )
    concentration = numpyro.sample("concentration", dist.HalfNormal(concentration_sd))
    zero = jnp.zeros((1,))
    reference_probability = jax.nn.softmax(jnp.concatenate((baseline, zero)))
    comparison_probability = jax.nn.softmax(jnp.concatenate((baseline + effect, zero)))
    group_probability = jnp.stack((reference_probability, comparison_probability))
    patient_probability = group_probability[indicator]
    numpyro.sample(
        "counts",
        dist.DirichletMultinomial(
            concentration=patient_probability * concentration,
            total_count=totals,
            total_count_max=total_count_max,
        ),
        obs=observed_counts,
    )


def fit(
    config: dict[str, Any], request_sha: str, source_sha: str, lock_sha: str, worker_sha: str
) -> dict[str, Any]:
    arguments = {
        "totals": jnp.asarray(config["totals"]),
        "total_count_max": int(np.max(config["totals"])),
        "indicator": jnp.asarray(config["indicator"]),
        "classes": len(config["class_ids"]),
        "logit_sd": config["logit_sd"],
        "group_sd": config["group_sd"],
        "concentration_sd": config["concentration_sd"],
    }

    def report(samples: dict[str, np.ndarray], replicated: np.ndarray) -> tuple[dict, bool]:
        reference, comparison = class_probabilities(
            samples["baseline_logits"], samples["group_log_ratio_effects"]
        )
        posterior, constraints = class_posterior_report(
            config["class_ids"], reference, comparison, samples["concentration"], config["chains"]
        )
        predictive = {"classes": predictive_class_report(config, replicated)}
        return {"posterior": posterior, "posterior_predictive": predictive}, constraints

    return {
        **result_header(RESULT_FORMAT, lock_sha, worker_sha, request_sha, source_sha),
        **fit_with_report(model, config, seed_for, MONITORED, "counts", arguments, report),
    }


def main() -> None:
    serve_source_request(__file__, REQUEST_FORMAT, source_contract, fit)


if __name__ == "__main__":
    run_worker(main, "Marklab NumPyro Dirichlet-multinomial group worker failed")
