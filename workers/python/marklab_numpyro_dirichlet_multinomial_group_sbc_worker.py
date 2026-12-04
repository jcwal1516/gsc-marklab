#!/usr/bin/env python3
"""Simulation-based calibration of the NumPyro patient Dirichlet-multinomial two-group model."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np

sys.path.append(str(Path(__file__).resolve().parent))

import marklab_numpyro_dirichlet_multinomial_group_worker as agreement
from marklab_worker_support import dirichlet_multinomial_group as source_contract
from marklab_worker_support import numpyro_sbc
from marklab_worker_support.count_summaries import class_probabilities
from marklab_worker_support.posterior import softmax
from marklab_worker_support.protocol import run_worker, seeder
from marklab_worker_support.sbc import rank_and_coverage, rank_summary

REQUEST_FORMAT = "marklab.numpyro_dirichlet_multinomial_group_sbc_worker_request"
RESULT_FORMAT = "marklab.numpyro_dirichlet_multinomial_group_sbc_worker_result"


seed_for = seeder("marklab-dirichlet-multinomial-group-sbc-v1")


def total_cells(config: dict[str, Any]) -> int:
    """Cells simulated per replicate."""
    return int(np.asarray(config["totals"]).sum())


def column_ranks(draws: np.ndarray, truth: np.ndarray) -> tuple[list[int], list[bool]]:
    """Rank and 90%-interval coverage of each column's true value among its draws."""
    pairs = [rank_and_coverage(draws[:, index], truth[index]) for index in range(draws.shape[1])]
    return [rank for rank, _ in pairs], [covered for _, covered in pairs]


def simulate(config: dict[str, Any], rng: np.random.Generator) -> tuple[dict[str, Any], Any]:
    """Draw the logits, effects, concentration, and patient class probabilities from the prior
    and simulate the counts; return the truth and the model arguments."""
    totals = np.asarray(config["totals"], dtype=np.int64)
    indicator = np.asarray(config["indicator"], dtype=np.int64)
    classes = len(config["class_ids"])
    true_baseline = rng.normal(0.0, config["logit_sd"], classes - 1)
    true_effect = rng.normal(0.0, config["group_sd"], classes - 1)
    true_concentration = float(abs(rng.normal(0.0, config["concentration_sd"])))
    true_reference = softmax(np.concatenate((true_baseline, [0.0]))[None, :])[0]
    true_comparison = softmax(np.concatenate((true_baseline + true_effect, [0.0]))[None, :])[0]
    group_probabilities = np.stack((true_reference, true_comparison))[indicator]
    patient_probabilities = np.asarray(
        [rng.dirichlet(probability * true_concentration) for probability in group_probabilities]
    )
    observations = np.asarray(
        [
            rng.multinomial(int(total), probability)
            for total, probability in zip(totals, patient_probabilities, strict=True)
        ],
        dtype=np.int64,
    )
    truth = {
        "baseline_logits": true_baseline,
        "group_log_ratio_effects": true_effect,
        "concentration": true_concentration,
        "class_probability_differences": true_comparison - true_reference,
    }
    return truth, {
        "observed_counts": jnp.asarray(observations),
        "totals": jnp.asarray(totals),
        "total_count_max": int(totals.max()),
        "indicator": jnp.asarray(indicator),
        "classes": classes,
        "logit_sd": config["logit_sd"],
        "group_sd": config["group_sd"],
        "concentration_sd": config["concentration_sd"],
    }


VECTORS = {
    "baseline_logits": "baseline_logit",
    "group_log_ratio_effects": "group_log_ratio_effect",
    "class_probability_differences": "class_probability_difference",
}
"""The vector quantities, each with the prefix of its per-component row fields."""


def ranks(
    config: dict[str, Any], samples: Any, truth: dict[str, Any], arguments: Any, index: int
) -> dict[str, Any]:
    """Rank the true values among the posterior draws, component by component for a vector."""
    classes = len(config["class_ids"])
    baseline_draws = samples["baseline_logits"].reshape(-1, classes - 1)
    effect_draws = samples["group_log_ratio_effects"].reshape(-1, classes - 1)
    reference_draws, comparison_draws = class_probabilities(baseline_draws, effect_draws)
    draws = {
        "baseline_logits": baseline_draws,
        "group_log_ratio_effects": effect_draws,
        "class_probability_differences": comparison_draws - reference_draws,
    }
    concentration = {"concentration": samples["concentration"].reshape(-1)}
    row = numpyro_sbc.scalar_ranks(truth, concentration)
    for name, prefix in VECTORS.items():
        row[f"true_{name}"] = truth[name].tolist()
        row[f"{prefix}_ranks"], row[f"{prefix}_covered"] = column_ranks(draws[name], truth[name])
    return row


def vector_summaries(
    rows: list[dict[str, Any]], prefix: str, width: int, config: dict[str, Any]
) -> list[dict[str, Any]]:
    """Rank summaries of each component of the vector quantity ``prefix``."""
    return [
        rank_summary(
            [row[f"{prefix}_ranks"][index] for row in rows],
            [row[f"{prefix}_covered"][index] for row in rows],
            config["chains"] * config["draws"],
            config["rank_bins"],
        )
        for index in range(width)
    ]


def summarize(completed: list[dict[str, Any]], config: dict[str, Any]) -> dict[str, Any]:
    """Rank summaries of the concentration and of each vector component."""
    classes = len(config["class_ids"])
    return {
        "baseline_logits": vector_summaries(completed, "baseline_logit", classes - 1, config),
        "group_log_ratio_effects": vector_summaries(
            completed, "group_log_ratio_effect", classes - 1, config
        ),
        **numpyro_sbc.summarize(["concentration"], completed, config),
        "class_probability_differences": vector_summaries(
            completed, "class_probability_difference", classes, config
        ),
    }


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
        summarize,
        simulated_resource="maximum_simulated_cells",
        simulated_per_replicate=total_cells,
    )


if __name__ == "__main__":
    run_worker(main, "Marklab Dirichlet-multinomial group SBC worker failed")
