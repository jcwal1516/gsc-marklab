#!/usr/bin/env python3
"""Simulation-based calibration of the NumPyro patient beta-binomial hierarchy."""

from __future__ import annotations

import sys
from functools import partial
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
from marklab_worker_support import numpyro_sbc
from marklab_worker_support.protocol import run_worker, seeder

REQUEST_FORMAT = "marklab.numpyro_beta_binomial_hierarchy_sbc_worker_request"
RESULT_FORMAT = "marklab.numpyro_beta_binomial_hierarchy_sbc_worker_result"
MONITORED = ["population_probability", "concentration"]
CALIBRATED = ["population_probability", "concentration", "patient_probability_0"]


seed_for = seeder("marklab-beta-binomial-sbc-v1")


def collapsed_model(
    observed_successes: jnp.ndarray,
    trials: jnp.ndarray,
    population_alpha: float,
    population_beta: float,
    concentration_sd: float,
) -> None:
    """The hierarchy with patient probabilities integrated out.

    Likelihood: ``y_i ~ BetaBinomial(n_i, mu * phi, (1 - mu) * phi)``. Priors: population
    probability ``mu ~ Beta(population_alpha, population_beta)`` and concentration
    ``phi ~ HalfNormal(concentration_sd)``.
    """
    population = numpyro.sample(
        "population_probability", dist.Beta(population_alpha, population_beta)
    )
    concentration = numpyro.sample("concentration", dist.HalfNormal(concentration_sd))
    numpyro.sample(
        "successes",
        dist.BetaBinomial(
            population * concentration,
            (1.0 - population) * concentration,
            total_count=trials,
        ),
        obs=observed_successes,
    )


def simulate(config: dict[str, Any], rng: np.random.Generator) -> tuple[dict[str, Any], Any]:
    """Draw the population probability, concentration, and patient probabilities from the
    prior and simulate the successes; return the truth and the model arguments."""
    trials = np.asarray(config["trials"], dtype=np.int64)
    true_population = float(rng.beta(config["population_alpha"], config["population_beta"]))
    true_concentration = float(abs(rng.normal(0.0, config["concentration_sd"])))
    true_patients = rng.beta(
        true_population * true_concentration,
        (1.0 - true_population) * true_concentration,
        len(config["patient_ids"]),
    )
    truth = {
        "population_probability": true_population,
        "concentration": true_concentration,
        "patient_probability_0": float(true_patients[0]),
    }
    return truth, {
        "observed_successes": jnp.asarray(rng.binomial(trials, true_patients)),
        "trials": jnp.asarray(trials),
        "population_alpha": config["population_alpha"],
        "population_beta": config["population_beta"],
        "concentration_sd": config["concentration_sd"],
    }


def ranks(
    config: dict[str, Any], samples: Any, truth: dict[str, Any], arguments: Any, index: int
) -> dict[str, Any]:
    """Rank the true values among the posterior draws."""
    trials = np.asarray(config["trials"], dtype=np.int64)
    observations = np.asarray(arguments["observed_successes"])
    population_draws = samples["population_probability"].reshape(-1)
    concentration_draws = samples["concentration"].reshape(-1)
    # The first patient's probability is drawn from its conditional beta posterior.
    conditional_rng = np.random.default_rng(seed_for(config["seed"], "conditional", index))
    patient_draws = conditional_rng.beta(
        observations[0] + population_draws * concentration_draws,
        trials[0] - observations[0] + (1.0 - population_draws) * concentration_draws,
    )
    draws = {
        "population_probability": population_draws,
        "concentration": concentration_draws,
        "patient_probability_0": patient_draws,
    }
    return numpyro_sbc.scalar_ranks(truth, draws)


def main() -> None:
    numpyro_sbc.serve(
        __file__,
        REQUEST_FORMAT,
        RESULT_FORMAT,
        source_contract,
        collapsed_model,
        MONITORED,
        seed_for,
        simulate,
        ranks,
        partial(numpyro_sbc.summarize, CALIBRATED),
    )


if __name__ == "__main__":
    run_worker(main, "Marklab beta-binomial SBC worker failed")
