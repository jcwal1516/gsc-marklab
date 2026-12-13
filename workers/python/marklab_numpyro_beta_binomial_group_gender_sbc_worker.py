#!/usr/bin/env python3
"""Simulation-based calibration of the NumPyro patient group/gender beta-binomial regression."""

from __future__ import annotations

import sys
from functools import partial
from pathlib import Path
from typing import Any

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np

sys.path.append(str(Path(__file__).resolve().parent))

from marklab_numpyro_beta_binomial_group_gender_worker import model
from marklab_worker_support import beta_binomial_group_gender as source_contract
from marklab_worker_support import numpyro_sbc
from marklab_worker_support.count_summaries import group_gender_probabilities
from marklab_worker_support.posterior import sigmoid
from marklab_worker_support.protocol import run_worker, seeder

REQUEST_FORMAT = "marklab.numpyro_beta_binomial_group_gender_sbc_worker_request"
RESULT_FORMAT = "marklab.numpyro_beta_binomial_group_gender_sbc_worker_result"
MONITORED = [
    "intercept_log_odds",
    "group_log_odds_effect",
    "gender_log_odds_effect",
    "concentration",
]
CALIBRATED = [
    "intercept_log_odds",
    "group_log_odds_effect",
    "gender_log_odds_effect",
    "concentration",
    "marginal_probability_difference",
    "patient_probability_0",
]


seed_for = seeder("marklab-beta-binomial-group-gender-sbc-v1")


def simulate(config: dict[str, Any], rng: np.random.Generator) -> tuple[dict[str, Any], Any]:
    """Draw the regression, concentration, and patient probabilities from the prior and
    simulate the successes; return the truth and the model arguments."""
    trials = np.asarray(config["trials"], dtype=np.int64)
    group_indicator = np.asarray(config["group_indicator"], dtype=np.float64)
    gender_indicator = np.asarray(config["gender_indicator"], dtype=np.float64)
    gender_weight = float(gender_indicator.mean())
    true_intercept = float(rng.normal(config["intercept_mean"], config["intercept_sd"]))
    true_group_effect = float(rng.normal(0.0, config["group_sd"]))
    true_gender_effect = float(rng.normal(0.0, config["gender_sd"]))
    true_concentration = float(abs(rng.normal(0.0, config["concentration_sd"])))
    true_difference = float(
        group_gender_probabilities(
            true_intercept, true_group_effect, true_gender_effect, gender_weight
        )["marginal_difference"]
    )
    linear_probabilities = sigmoid(
        true_intercept + group_indicator * true_group_effect + gender_indicator * true_gender_effect
    )
    true_patients = rng.beta(
        linear_probabilities * true_concentration,
        (1.0 - linear_probabilities) * true_concentration,
        len(config["patient_ids"]),
    )
    truth = {
        "intercept_log_odds": true_intercept,
        "group_log_odds_effect": true_group_effect,
        "gender_log_odds_effect": true_gender_effect,
        "concentration": true_concentration,
        "marginal_probability_difference": true_difference,
        "patient_probability_0": float(true_patients[0]),
    }
    return truth, {
        "observed_successes": jnp.asarray(rng.binomial(trials, true_patients)),
        "trials": jnp.asarray(trials),
        "group_indicator": jnp.asarray(group_indicator),
        "gender_indicator": jnp.asarray(gender_indicator),
        "intercept_mean": config["intercept_mean"],
        "intercept_sd": config["intercept_sd"],
        "group_sd": config["group_sd"],
        "gender_sd": config["gender_sd"],
        "concentration_sd": config["concentration_sd"],
    }


def ranks(
    config: dict[str, Any], samples: Any, truth: dict[str, Any], arguments: Any, index: int
) -> dict[str, Any]:
    """Rank the true values among the posterior draws."""
    trials = np.asarray(config["trials"], dtype=np.int64)
    group_indicator = np.asarray(config["group_indicator"], dtype=np.float64)
    gender_indicator = np.asarray(config["gender_indicator"], dtype=np.float64)
    observations = np.asarray(arguments["observed_successes"])
    draws = {name: samples[name].reshape(-1) for name in MONITORED}
    intercept_draws = draws["intercept_log_odds"]
    group_effect_draws = draws["group_log_odds_effect"]
    gender_effect_draws = draws["gender_log_odds_effect"]
    draws["marginal_probability_difference"] = group_gender_probabilities(
        intercept_draws, group_effect_draws, gender_effect_draws, float(gender_indicator.mean())
    )["marginal_difference"]
    # The first patient's probability is drawn from its conditional beta posterior.
    patient_linear_draws = sigmoid(
        intercept_draws
        + group_indicator[0] * group_effect_draws
        + gender_indicator[0] * gender_effect_draws
    )
    conditional_rng = np.random.default_rng(seed_for(config["seed"], "conditional", index))
    draws["patient_probability_0"] = conditional_rng.beta(
        observations[0] + patient_linear_draws * draws["concentration"],
        trials[0] - observations[0] + (1.0 - patient_linear_draws) * draws["concentration"],
    )
    return numpyro_sbc.scalar_ranks(truth, draws)


def main() -> None:
    numpyro_sbc.serve(
        __file__,
        REQUEST_FORMAT,
        RESULT_FORMAT,
        source_contract,
        model,
        MONITORED,
        seed_for,
        simulate,
        ranks,
        partial(numpyro_sbc.summarize, CALIBRATED),
    )


if __name__ == "__main__":
    run_worker(main, "Marklab beta-binomial group/gender SBC worker failed")
