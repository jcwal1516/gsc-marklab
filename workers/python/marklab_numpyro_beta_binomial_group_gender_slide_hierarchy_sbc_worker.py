#!/usr/bin/env python3
"""Simulation-based calibration of the NumPyro repeated-slide group/gender count hierarchy."""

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

import marklab_numpyro_beta_binomial_group_gender_slide_hierarchy_worker as agreement
from marklab_worker_support import beta_binomial_slide_hierarchy as source_contract
from marklab_worker_support import numpyro_sbc
from marklab_worker_support.count_summaries import group_gender_probabilities
from marklab_worker_support.posterior import sigmoid
from marklab_worker_support.protocol import run_worker, seeder

REQUEST_FORMAT = "marklab.numpyro_beta_binomial_group_gender_slide_hierarchy_sbc_worker_request"
RESULT_FORMAT = "marklab.numpyro_beta_binomial_group_gender_slide_hierarchy_sbc_worker_result"
CALIBRATED = [
    "intercept_log_odds",
    "group_log_odds_effect",
    "gender_log_odds_effect",
    "patient_log_odds_sd",
    "slide_concentration",
    "marginal_probability_difference",
    "patient_probability_0",
    "patient_random_effect_0",
]


seed_for = seeder("marklab-beta-binomial-group-gender-slide-hierarchy-sbc-v1")


def simulate(config: dict[str, Any], rng: np.random.Generator) -> tuple[dict[str, Any], Any]:
    """Draw the regression, patient effects, and slide probabilities from the prior and simulate
    the successes; return the truth and the model arguments."""
    trials = np.asarray(config["trials"], dtype=np.int64)
    patient_index = np.asarray(config["patient_index"], dtype=np.int64)
    group_indicator = np.asarray(config["patient_group_indicator"], dtype=np.float64)
    gender_indicator = np.asarray(config["patient_gender_indicator"], dtype=np.float64)
    gender_weight = float(gender_indicator.mean())
    true_intercept = float(rng.normal(config["intercept_mean"], config["intercept_sd"]))
    true_group = float(rng.normal(0.0, config["group_sd"]))
    true_gender = float(rng.normal(0.0, config["gender_sd"]))
    true_patient_sd = float(abs(rng.normal(0.0, config["patient_sd_prior"])))
    true_effects = rng.normal(0.0, true_patient_sd, len(config["patient_ids"]))
    true_concentration = float(abs(rng.normal(0.0, config["concentration_sd"])))
    true_patient_probabilities = sigmoid(
        true_intercept
        + group_indicator * true_group
        + gender_indicator * true_gender
        + true_effects
    )
    slide_means = true_patient_probabilities[patient_index]
    slide_probabilities = rng.beta(
        slide_means * true_concentration,
        (1.0 - slide_means) * true_concentration,
    )
    observations = rng.binomial(trials, slide_probabilities)
    truth = {
        "intercept_log_odds": true_intercept,
        "group_log_odds_effect": true_group,
        "gender_log_odds_effect": true_gender,
        "patient_log_odds_sd": true_patient_sd,
        "slide_concentration": true_concentration,
        "marginal_probability_difference": marginal_difference(
            true_intercept, true_group, true_gender, gender_weight
        ),
        "patient_probability_0": float(true_patient_probabilities[0]),
        "patient_random_effect_0": float(true_effects[0]),
    }
    return truth, {
        "observed_successes": jnp.asarray(observations),
        **agreement.model_arguments(config),
    }


def ranks(
    config: dict[str, Any], samples: Any, truth: dict[str, Any], arguments: Any, index: int
) -> dict[str, Any]:
    """Rank the true values among the posterior draws."""
    patient_count = len(config["patient_ids"])
    gender_weight = float(np.asarray(config["patient_gender_indicator"], dtype=np.float64).mean())
    draws = {name: samples[name].reshape(-1) for name in CALIBRATED[:5]}
    draws["marginal_probability_difference"] = marginal_difference(
        draws["intercept_log_odds"],
        draws["group_log_odds_effect"],
        draws["gender_log_odds_effect"],
        gender_weight,
    )
    draws["patient_probability_0"] = samples["patient_probability"].reshape(-1, patient_count)[:, 0]
    effects = samples["patient_log_odds_effect"].reshape(-1, patient_count)
    draws["patient_random_effect_0"] = effects[:, 0]
    return numpyro_sbc.scalar_ranks(truth, draws)


def marginal_difference(intercept: Any, group: Any, gender: Any, gender_weight: float) -> Any:
    """Gender-standardized comparison-minus-reference group probability.

    Evaluated as ``w1 * p10 + w * p11 - w1 * p00 - w * p01`` with ``w1 = 1 - w``, the order
    this calibration has always used.
    """
    cells = group_gender_probabilities(intercept, group, gender, gender_weight)
    return (
        (1.0 - gender_weight) * cells["p10"]
        + gender_weight * cells["p11"]
        - (1.0 - gender_weight) * cells["p00"]
        - gender_weight * cells["p01"]
    )


def main() -> None:
    numpyro_sbc.serve(
        __file__,
        REQUEST_FORMAT,
        RESULT_FORMAT,
        source_contract,
        agreement.model,
        agreement.MONITORED,
        seed_for,
        simulate,
        ranks,
        partial(numpyro_sbc.summarize, CALIBRATED),
        input_limit=source_contract.INPUT_LIMIT,
    )


if __name__ == "__main__":
    run_worker(main, "Marklab repeated slide SBC worker failed")
